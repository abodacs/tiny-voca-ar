"""Arabic front end: diacritized text -> phoneme tokens with a stress feature.

The same code runs during annotation, training-set preparation and inference,
so tokens can never drift between them.

* Input is Modern Standard Arabic WITH tashkeel. Arabic spelling leaves out the
  short vowels, doubling and case endings; this module reads what is written
  and does not guess what is missing. Text without tashkeel must go through a
  diacritizer first (``needs_tashkeel`` tells).
* Pronunciation comes from rules only: no dictionary, no model, no eSpeak.
* A token is one phoneme. A doubled consonant (shadda) is its own token, the
  consonant followed by ``ː``, so it is one stretch of audio and never two
  equal neighbours for the aligner.
* Stress is a parallel feature (0 none, 1 primary), set from syllable weight.
* Punctuation, word boundaries and the utterance edges are explicit tokens that
  may last zero frames. They carry pauses when the recording has them.
* Before a pause a word is read in its pausal form: a final short vowel and
  -un/-in are dropped, -an becomes a long a, and ta marbuta is silent.
* Numbers become words first: quantities, clock times, money, and the three
  structured kinds — phone numbers (digit by digit in groups), dates and
  order ids. A form the rules cannot decide is read as plain numbers.
* Hamzat al-wasl is spoken only at the start of a breath group. Elsewhere it
  is silent and shortens a long vowel that ends the word before it.
"""

from dataclasses import dataclass
import hashlib
import json
import re
import unicodedata

FRONTEND_VERSION = 4
FRONTENDS = ("arabic",)
FRONTEND_VARIABLE = "TINY_VOCA_FRONTEND"
_frontend = "arabic"

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
# A word before one of these is read in its pausal form.
PAUSES = frozenset((",", ".", "?", "!", ";", ":", "—", "…"))
SINGLES = ("ʔ", "b", "t", "θ", "dʒ", "ħ", "x", "d", "ð", "r", "z", "s", "ʃ", "sˤ", "dˤ", "tˤ", "ðˤ",
           "ʕ", "ɣ", "f", "q", "k", "l", "m", "n", "h", "w", "j")
LONG = "ː"
GEMINATES = tuple(c + LONG for c in SINGLES)
CONSONANTS = SINGLES + GEMINATES
VOWELS = ("a", "i", "u", "aː", "iː", "uː")
PHONES = CONSONANTS + VOWELS
# Append-only: changing the order or removing a symbol invalidates checkpoints.
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(VOWELS)
_VOICELESS = ("ʔ", "t", "θ", "ħ", "x", "s", "ʃ", "sˤ", "tˤ", "f", "q", "k", "h")
VOICELESS = frozenset(_VOICELESS) | frozenset(c + LONG for c in _VOICELESS)

FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
SHADDA, SUKUN, DAGGER = "ّ", "ْ", "ٰ"
ALIF, WASLA, MADDA, MAQSURA, MARBUTA, WAW, YA, LAM = "ا", "ٱ", "آ", "ى", "ة", "و", "ي", "ل"
_SHORT = {FATHA: "a", DAMMA: "u", KASRA: "i"}
_NUNATION = {FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i"}
_VOWEL_MARKS = frozenset(_SHORT) | frozenset(_NUNATION)
MARKS = _VOWEL_MARKS | {SHADDA, SUKUN, DAGGER}
_LENGTHEN = {"a": "aː", "i": "iː", "u": "uː"}
_SHORTEN = {long: short for short, long in _LENGTHEN.items()}
LETTERS = {
    "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ", "ب": "b", "ت": "t", "ث": "θ", "ج": "dʒ", "ح": "ħ", "خ": "x",
    "د": "d", "ذ": "ð", "ر": "r", "ز": "z", "س": "s", "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ",
    "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "j",
}
_SUN = frozenset("تثدذرزسشصضطظلن")
_PROCLITICS = frozenset("وفبلك")
# Letters of other alphabets written with the Arabic script, and marks with no
# sound of their own. Sounds outside the inventory go to the nearest one.
_FOREIGN = str.maketrans({"ک": "ك", "ی": "ي", "ھ": "ه", "ہ": "ه", "ە": "ه", "پ": "ب", "ڤ": "ف", "ڨ": "ق", "گ": "ك",
                          "چ": "ش", "ژ": "ز", "ـ": None})
_MARKS_TO_ASCII = str.maketrans({"،": ",", "؛": ";", "؟": "?", "٪": "%", "٫": ".", "٬": ",", "۔": ".",
                                 "‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
                                 "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
                                 "–": "—", "―": "—", "[": "(", "{": "(", "]": ")", "}": ")"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ARABIC = "ء-يٱ"
_MARK_CLASS = "ً-ْٰ"
_TOKEN = re.compile(f"(?P<word>[{_ARABIC}][{_ARABIC}{_MARK_CLASS}]*)|(?P<mark>[,.?!;:\"'()—…])|(?P<other>[^\\W\\d_]+)")
_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")

# Words spelled without the long a they are said with. Value: the letter after
# which it is spoken. Looked up without tashkeel, with or without proclitics.
_HIDDEN_LONG_A = {"هذا": 0, "هذه": 0, "هذان": 0, "هذين": 0, "هؤلاء": 0, "هكذا": 0, "ههنا": 0, "ذلك": 0, "ذلكم": 0,
                  "ذلكما": 0, "الله": 2, "لله": 1, "اللهم": 2, "الرحمن": 4, "رحمن": 2, "إله": 1, "الإله": 3,
                  "إلهي": 1, "إلهنا": 1, "إلهك": 1, "إلهه": 1, "إلهكم": 1, "إلههم": 1, "أولئك": 2}
# Words with a written letter that is not spoken: its position.
_SILENT_LETTER = {"أولئك": 1, "أولو": 1, "أولي": 1, "أولات": 1, "عمرو": 3}


class NothingToPronounce(ValueError):
    """The text has no Arabic word or number to say: only marks, emoji, other scripts."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple
    unknown: tuple  # words that could not be read (other scripts)

    def __len__(self):
        return len(self.ids)


def frontend():
    """Name of the front end. There is one; the name is kept for checkpoints."""
    return _frontend


def set_frontend(name):
    if name not in FRONTENDS:
        raise ValueError(f"front end must be one of {FRONTENDS}, not {name!r}")


def frontend_identity():
    return {"frontend_version": FRONTEND_VERSION, "language": "ar", "phonemizer": "rules", "symbols": list(SYMBOLS),
            "pauses": sorted(PAUSES)}


def frontend_runtime():
    """What an annotation run records about the program behind its tokens."""
    return {"phonemizer": frontend_fingerprint()}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def strip_tashkeel(text):
    return "".join(char for char in text if char not in MARKS)


def needs_tashkeel(text, least=0.3):
    """True when the Arabic in ``text`` carries too few marks to be read as
    written: fewer than ``least`` marks per letter. Fully diacritized text has
    about 0.7, text with only the occasional shadda or tanwin under 0.1."""
    letters = sum(1 for char in text if "ء" <= char <= "ي")
    marks = sum(1 for char in text if char in MARKS)
    return letters > 0 and marks < least * letters


# ---------------------------------------------------------------- numbers

_ONES = ("صِفْر", "وَاحِد", "اِثْنَان", "ثَلَاثَة", "أَرْبَعَة", "خَمْسَة", "سِتَّة", "سَبْعَة", "ثَمَانِيَة", "تِسْعَة", "عَشَرَة")
_TEENS = ("أَحَدَ عَشَر", "اِثْنَا عَشَر", "ثَلَاثَةَ عَشَر", "أَرْبَعَةَ عَشَر", "خَمْسَةَ عَشَر", "سِتَّةَ عَشَر", "سَبْعَةَ عَشَر",
          "ثَمَانِيَةَ عَشَر", "تِسْعَةَ عَشَر")
_TENS = (None, None, "عِشْرُون", "ثَلَاثُون", "أَرْبَعُون", "خَمْسُون", "سِتُّون", "سَبْعُون", "ثَمَانُون", "تِسْعُون")
_HUNDREDS = (None, "مِئَة", "مِئَتَان", "ثَلَاثُمِئَة", "أَرْبَعُمِئَة", "خَمْسُمِئَة", "سِتُّمِئَة", "سَبْعُمِئَة", "ثَمَانِمِئَة", "تِسْعُمِئَة")
# (value, one, two, plural after 3..10); after 11 and above the singular again.
_SCALES = ((10 ** 9, "مِلْيَار", "مِلْيَارَان", "مِلْيَارَات"), (10 ** 6, "مِلْيُون", "مِلْيُونَان", "مَلَايِين"),
           (10 ** 3, "أَلْف", "أَلْفَان", "آلَاف"))
_AND = " وَ"


def _below_thousand(n):
    parts = []
    if n >= 100:
        parts.append(_HUNDREDS[n // 100])
        n %= 100
    if 11 <= n <= 19:
        parts.append(_TEENS[n - 11])
    elif n:
        if n % 10 or n == 10:
            parts.append(_ONES[n if n <= 10 else n % 10])
        if n >= 20:
            parts.append(_TENS[n // 10])
    return _AND.join(parts)


def number_words(n):
    """A whole number below a trillion in diacritized words, in the counting
    form (masculine counted noun, no case endings): 125 -> مِئَة وَخَمْسَة وَعِشْرُون."""
    n = int(n)
    if not 0 <= n < 10 ** 12:
        raise ValueError("number out of range")
    if n == 0:
        return _ONES[0]
    parts = []
    for value, one, two, plural in _SCALES:
        count, n = divmod(n, value)
        if count == 1:
            parts.append(one)
        elif count == 2:
            parts.append(two)
        elif 3 <= count <= 10:
            parts.append(_ONES[count] + DAMMA + " " + plural)   # construct state: the ta marbuta is spoken
        elif count:
            parts.append(_below_thousand(count) + " " + one)
    if n:
        parts.append(_below_thousand(n))
    return _AND.join(parts)


# ------------------------------------------------------ numbers inside a sentence (v4)
# ``number_words`` is the citation form: a number said alone. Inside a sentence a
# number has a case, which the word before it decides (``_case_before``), and a
# gender and construct state, which the noun after it decides. Every rule below
# that spells a number (amounts, dates, times, counts, ordinals) goes through
# ``cardinal`` or ``ordinal`` with that case, so the case is decided in one place.

def _letters_with_marks(word):
    """A regex that matches ``word`` with any tashkeel between its letters (and
    after the last one, where the case ending sits)."""
    between = f"[{_MARK_CLASS}]*"
    return between.join(re.escape(letter) for letter in word) + between


def _clitic_word(word, tail=""):
    """A regex that matches ``word`` (with any tashkeel), optionally behind
    proclitics and the article (والعام, بالرقم) and optionally followed by one
    pronoun letter of ``tail`` (رقمي, رقمه), never inside a longer word."""
    letters = _letters_with_marks(word) + (f"(?:[{tail}][{_MARK_CLASS}]*)?" if tail else "")
    proclitics = "".join(sorted(_PROCLITICS))
    return (rf"(?<![{_ARABIC}])(?:[{proclitics}][{_MARK_CLASS}]*)?(?:ا?[{_MARK_CLASS}]*ل[{_MARK_CLASS}]*)?{letters}"
            rf"(?![{_ARABIC}])")


NOM, GEN, ACC = "nom", "gen", "acc"
_CASE_MARK = {NOM: DAMMA, GEN: KASRA, ACC: FATHA}
_CASE_NUN = {NOM: DAMMATAN, GEN: KASRATAN, ACC: FATHATAN}
# 3..10: the form with ta marbuta counts a masculine noun, the form without it a feminine one.
_UNIT_M = (None, "وَاحِد", None, "ثَلَاثَة", "أَرْبَعَة", "خَمْسَة", "سِتَّة", "سَبْعَة", "ثَمَانِيَة", "تِسْعَة", "عَشَرَة")
_UNIT_F = (None, "وَاحِدَة", None, "ثَلَاث", "أَرْبَع", "خَمْس", "سِتّ", "سَبْع", "ثَمَانِي", "تِسْع", "عَشْر")
_TENS_NOM = (None, None, "عِشْرُونَ", "ثَلَاثُونَ", "أَرْبَعُونَ", "خَمْسُونَ", "سِتُّونَ", "سَبْعُونَ", "ثَمَانُونَ", "تِسْعُونَ")
_TENS_OBL = (None, None, "عِشْرِينَ", "ثَلَاثِينَ", "أَرْبَعِينَ", "خَمْسِينَ", "سِتِّينَ", "سَبْعِينَ", "ثَمَانِينَ", "تِسْعِينَ")
_HUNDRED_HEADS = (None, None, None, "ثَلَاث", "أَرْبَع", "خَمْس", "سِتّ", "سَبْع", "ثَمَانِ", "تِسْع")
# (value, singular, plural, plural is a diptote)
_SCALE_WORDS = ((10 ** 9, "مِلْيَار", "مِلْيَارَات", False), (10 ** 6, "مِلْيُون", "مَلَايِين", True),
                (10 ** 3, "أَلْف", "آلَاف", False))


def _declined(word, case, construct=False):
    """``word`` with its case ending: a plain vowel in construct (before a genitive), nunation
    otherwise; an indefinite accusative not ending in ta marbuta or alif maqsura takes its alif."""
    if construct:
        return word + _CASE_MARK[case]
    if case == ACC and not word.endswith((MARBUTA, MAQSURA, "اء")):
        return word + FATHATAN + ALIF
    return word + _CASE_NUN[case]


def _unit(d, case, fem, construct=False):
    if d == 1:
        return _declined(_UNIT_F[1] if fem else _UNIT_M[1], case)
    if d == 2:
        if fem:
            return "اِثْنَتَانِ" if case == NOM else "اِثْنَتَيْنِ"
        return "اِثْنَانِ" if case == NOM else "اِثْنَيْنِ"
    if fem and d == 8:                                       # ثَمَانٍ: a defective noun
        if construct:
            return "ثَمَانِيَ" if case == ACC else "ثَمَانِي"
        return "ثَمَانِيًا" if case == ACC else "ثَمَانٍ"
    return _declined((_UNIT_F if fem else _UNIT_M)[d], case, construct)


def _teen(n, case, fem):
    """11..19 are fixed on fatha, except the 2 of 12, which declines."""
    d = n - 10
    if d == 1:
        return "إِحْدَى عَشْرَةَ" if fem else "أَحَدَ عَشَرَ"
    if d == 2:
        if fem:
            return ("اِثْنَتَا" if case == NOM else "اِثْنَتَيْ") + " عَشْرَةَ"
        return ("اِثْنَا" if case == NOM else "اِثْنَيْ") + " عَشَرَ"
    if fem:
        return ("ثَمَانِيَ" if d == 8 else _UNIT_F[d] + FATHA) + " عَشْرَةَ"
    return _UNIT_M[d] + FATHA + " عَشَرَ"


def _below_hundred(n, case, fem, construct=False):
    if n <= 10:
        return _unit(n, case, fem, construct)
    if n < 20:
        return _teen(n, case, fem)
    tens, d = divmod(n, 10)
    ten = (_TENS_NOM if case == NOM else _TENS_OBL)[tens]
    return _unit(d, case, fem) + _AND + ten if d else ten


def _hundreds(h, case, construct):
    if h == 1:
        return _declined("مِئَة", case, construct)
    if h == 2:
        if construct:
            return "مِئَتَا" if case == NOM else "مِئَتَيْ"
        return "مِئَتَانِ" if case == NOM else "مِئَتَيْنِ"
    head = _HUNDRED_HEADS[h] + ("" if h == 8 else _CASE_MARK[case])    # ثَلَاثُمِئَةٍ, ثَمَانِمِئَةٍ
    return head + "مِئَة" + (KASRA if construct else KASRATAN)


def _below_thousand_in(n, case, fem, construct):
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(_hundreds(hundreds, case, construct and not rest))
    if rest:
        parts.append(_below_hundred(rest, case, fem, construct))
    return _AND.join(parts)


def _scale(count, word, plural, diptote, case, construct):
    """``count`` thousands (millions, billions): the scale word is counted like any noun."""
    if count == 1:
        return _declined(word, case, construct)
    if count == 2:
        if construct:
            return word + ("َا" if case == NOM else "َيْ")
        return word + ("َانِ" if case == NOM else "َيْنِ")
    tail = count % 100
    if 3 <= tail <= 10:
        noun = plural + (KASRA if construct else FATHA if diptote else KASRATAN)
        return _below_thousand_in(count, case, False, True) + " " + noun
    if tail >= 11:
        return _below_thousand_in(count, case, False, False) + " " + (word + FATHA if construct else _declined(word, ACC))
    return _below_thousand_in(count, case, False, True) + " " + _declined(word, GEN, construct)


def cardinal(n, case=NOM, fem=False, construct=False):
    """A whole number as it is said in a sentence, fully vocalized.

    ``case``: NOM, GEN or ACC, from the word before the number. ``fem``: the counted
    noun is feminine (3..10 then drop their ta marbuta). ``construct``: a genitive
    noun follows (ثَلَاثَةُ كُتُبٍ, مِئَةُ رِيَالٍ), so the last word takes no nunation."""
    n = int(n)
    if not 0 <= n < 10 ** 12:
        raise ValueError("number out of range")
    if n == 0:
        return _declined("صِفْر", case, construct)
    parts, rest = [], n
    for value, word, plural, diptote in _SCALE_WORDS:
        count, rest = divmod(rest, value)
        if count:
            parts.append(_scale(count, word, plural, diptote, case, construct and not rest))
    if rest:
        parts.append(_below_thousand_in(rest, case, fem, construct))
    return _AND.join(parts)


def _noun_case_after(n):
    """What a number does to the noun it counts: ``"plural"`` (3..10, genitive),
    ``"accusative"`` (11..99, singular), ``"genitive"`` (hundreds, thousands)."""
    tail = n % 100
    if 3 <= tail <= 10:
        return "plural"
    if tail >= 11:
        return "accusative"
    return "genitive"


@dataclass(frozen=True)
class Noun:
    """A noun the rules generate (currencies, units), with what counting needs."""
    singular: str
    plural: str
    fem: bool = False
    diptote: bool = False          # the plural takes no nunation (دَرَاهِمَ)
    invariable: bool = False       # takes no case ending at all (يُورُو, غِيغَابَايْت)
    adjective: str = ""            # a nisba adjective that agrees with it (سُعُودِيّ)

    def form(self, kind, case, construct=False):
        if kind == "dual":
            stem = self.singular[:-1] + "ت" if self.singular.endswith(MARBUTA) else self.singular
            words = [stem + ("َانِ" if case == NOM else "َيْنِ")]
            if self.adjective:
                words.append(self.adjective + ("َت" if self.fem else "") + ("َانِ" if case == NOM else "َيْنِ"))
            return " ".join(words)
        word = self.plural if kind == "plural" else self.singular
        if self.invariable:
            noun = _sukun(word)
        elif kind == "plural" and self.diptote and not construct:
            noun = word + (FATHA if case == GEN else _CASE_MARK[case])
        else:
            noun = _declined(word, case, construct)
        if not self.adjective:
            return noun
        adjective = self.adjective + FATHA + MARBUTA if kind == "plural" or self.fem else self.adjective   # non-human plural: feminine
        return noun + " " + _declined(adjective, case)


def counted(n, noun, case=NOM):
    """``n`` of a generated ``noun``: 1 and 2 follow the noun or are its dual; the
    rest agree with it and put it in the case and number the count requires."""
    if n == 1:
        return noun.form("singular", case) + " " + _unit(1, case, noun.fem)
    if n == 2 and not noun.invariable:
        return noun.form("dual", case)
    after = _noun_case_after(n)
    if after == "plural":
        return cardinal(n, case, noun.fem, construct=True) + " " + noun.form("plural", GEN)
    if after == "accusative":
        return cardinal(n, case, noun.fem) + " " + noun.form("singular", ACC)
    return cardinal(n, case, noun.fem, construct=True) + " " + noun.form("singular", GEN)


# ------------------------------------------------------ the case of a number
_WORD = re.compile(f"[{_ARABIC}][{_ARABIC}{_MARK_CLASS}]*")
# Bare skeletons. A word in one of these sets puts the number after it in that case.
_PREPOSITIONS = frozenset((
    "في", "من", "إلى", "الى", "على", "عن", "حتى", "منذ", "مذ", "عند", "بين", "بعد", "قبل", "خلال", "نحو", "حوالي",
    "حول", "مع", "لدى", "دون", "بدون", "سوى", "غير", "فوق", "تحت", "طوال", "قرابة", "زهاء", "ضمن", "رغم"))
# Nouns that stand in construct before a number: the number is their مضاف إليه.
_CONSTRUCT_HEADS = frozenset((
    "أصل", "قيمة", "مبلغ", "سعر", "خصم", "رسوم", "رسم", "مدة", "تاريخ", "يوم", "شهر", "نسبة", "مجموع", "عدد",
    "زائد", "ناقص", "ضعف", "حد", "مسافة", "ارتفاع", "عمق", "وزن", "طول", "عرض", "سحب", "إيداع", "تحويل", "دفع",
    "رقم", "صندوق", "بريد", "ناتج", "حاصل", "صباح", "مساء", "ليلة", "فجر", "ظهر", "عصر", "نهاية", "بداية",
    "منتصف", "مطلع", "أواخر", "أوائل", "غرة", "كل", "أول", "آخر", "شراء", "بيع", "استلام", "إرسال", "حجز",
    "تسليم"))
# Verbs that take a number as their object.
_NUMBER_VERBS = frozenset((
    "يساوي", "تساوي", "ساوى", "يعادل", "تعادل", "عادل", "يبلغ", "تبلغ", "بلغ", "بلغت", "يستغرق", "تستغرق", "استغرق",
    "استغرقت", "يكلف", "تكلف", "كلف", "كلفت", "يتجاوز", "تتجاوز", "تجاوز", "يضم", "تضم", "يتسع", "يحمل",
    "دفعت", "دفعنا", "ادفع", "حولت", "حولنا", "حول", "سددت", "سددنا", "سدد", "أنفقت", "صرفت", "ربحت", "خسرت",
    "وفرت", "اشتريت", "اشترينا", "انتظرت", "انتظرنا", "انتظر", "أرسل", "أرسلت", "أرسلنا", "استرجع", "اطلب",
    "يدفع", "تدفع", "ندفع", "يمنح", "تمنح", "منح", "منحت", "يقدم", "تقدم", "قدم", "قدمت", "يوفر", "توفر", "وفر",
    "يتيح", "تتيح", "أتاح", "يعطي", "تعطي", "أعطى", "يبعد", "تبعد", "يزن", "تزن", "يقطع", "تقطع", "قطع", "يشرب",
    "تشرب", "يستهلك", "تستهلك", "اشتر", "يشتري", "تشتري", "اشترى", "اشترت", "يكسب", "تكسب", "يربح",
    "تربح", "يسجل", "تسجل", "سجل", "سجلت", "يخسر", "تخسر", "يرسل", "ترسل", "يوافق", "توافق", "وافق",
    "يشمل", "شمل", "يستوعب", "استوعب", "يبيع", "باع", "باعت", "بعنا", "بعت", "يسير", "سير", "يستقبل", "استقبل",
    "يخدم", "خدم", "ينتج", "أنتج", "يصدر", "أصدر", "يستورد", "يصدر", "ينقل", "نقل", "يملك", "ملك", "يحمل"))
_NUMBER_VERBS = _NUMBER_VERBS | frozenset("ت" + v[1:] for v in _NUMBER_VERBS if v[0] == "ي") \
    | frozenset("ي" + v[1:] for v in _NUMBER_VERBS if v[0] == "ت" and len(v) > 3)
# Intransitive verbs a duration follows (تَأَخَّرَ ... 20 دَقِيقَةً): only further back in the clause, since
# right after them the number is their subject (تَأَخَّرَتْ 3% مِنَ الرِّحْلَاتِ).
_DURATION_VERBS = frozenset(("تأخر", "تأخرت", "يتأخر", "تتأخر", "استمر", "استمرت", "يستمر", "تستمر", "انتظر",
                             "بقي", "مكث", "يمكث", "عاش", "دفع", "جمع", "جمعت", "يجمع", "تجمع", "أعاد", "يعيد",
                             "تعيد", "أعطى", "أعطيت", "يتقاضى", "تتقاضى", "تقاضى", "سجل", "حقق", "حققت", "يحقق"))
# إنّ and its sisters put the number after them in the accusative.
_INNA = frozenset(("إن", "أن", "فإن", "لأن", "وإن", "وأن", "لكن", "ولكن", "كأن", "ليت", "لعل"))
# A preposition with its pronoun ends like a verb with its subject (لَدَيْنَا / رَاجَعْنَا) but takes no object.
_PREPOSITION_PRONOUNS = frozenset(p + q for p in ("لدي", "علي", "إلي", "الي") for q in ("", "نا", "ك", "كم", "ه", "ها", "هم"))
# Verbs whose predicate a number can be (كَانَ and its sisters): it is accusative.
_KANA = frozenset(("كان", "كانت", "كانت", "يكون", "تكون", "أصبح", "أصبحت", "يصبح", "تصبح", "صار", "صارت", "ظل", "ظلت",
                   "يبقى", "تبقى", "بقي", "بقيت", "يظل", "تظل",
                   "بات", "باتت", "ليس", "ليست", "مازال", "ما زال", "لايزال"))
# Nouns a number stands in apposition to (الْعَدَدُ ثَلَاثَةٌ): it copies their case.
_LABEL_NOUNS = frozenset(("العدد", "الرقم", "الكسر", "الصفحة", "الغرفة", "المقعد", "البوابة", "الحافلة",
                          "المنصة", "الخط", "القناة", "الرحلة", "الشباك"))
_WEEKDAYS = frozenset(("الأحد", "الاثنين", "الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت"))
_CLAUSE_END = re.compile(r"[.?!؟:;]\s*$")
_PROCLITIC_GLUED = re.compile(rf"(?<![{_ARABIC}{_MARK_CLASS}])([{''.join(sorted(_PROCLITICS))}])[{_MARK_CLASS}]*$")
_STATE = {"case": None, "arabic": True}         # the case of the number spelled last, for one joined to it by وَ


def _skeletons(word, pronouns=True):
    """The bare word, and the word without one proclitic, without the article and
    (``pronouns``) without an object pronoun (تَمْنَحُكَ -> تمنح)."""
    bare = strip_tashkeel(word)
    out = [bare]
    if len(bare) > 2 and bare[0] in _PROCLITICS:
        out.append(bare[1:])
    for form in list(out):
        if form.startswith("ال") and len(form) > 3:
            out.append(form[2:])
        for pronoun in ("كم", "هم", "ها", "نا", "ني", "ك", "ه") if pronouns else ():
            if form.endswith(pronoun) and len(form) - len(pronoun) >= 3:
                out.append(form[:-len(pronoun)])
    return out


# A verb with its subject in it: a past verb with تَ/تُ/تِ/نَا after a sukun (دَفَعْتَ, رَاجَعْنَا),
# a present verb with the plural ونَ (تَقْبَلُونَ). Its object can follow.
_VERB_WITH_SUBJECT_MARKS = re.compile(f"{SUKUN}(?:ت[{FATHA}{DAMMA}{KASRA}]|نَا)$|^[يت][{FATHA}{DAMMA}].*{DAMMA}ونَ$")


def _verb_with_subject(word):
    """دَفَعْتَ, رَاجَعْنَا, تَقْبَلُونَ. A three-letter word in تْ is a noun (وَقْتُ, بَيْتُ, بِنْتُ)."""
    return bool(_VERB_WITH_SUBJECT_MARKS.search(word)) and len(strip_tashkeel(word)) > 3
# A nominative noun with a pronoun (قَدْرُهُ, رَصِيدُكَ): the number after it is its predicate.
_PRONOUN_SUBJECT = re.compile(f"{DAMMA}(?:ه[{DAMMA}{KASRA}]?|هَا|هُمْ|كَ|كِ|كُمْ|نَا|ي)$")


# Prepositions and heads that share their letters with a verb or another word; the marks decide:
# حَوْلَ (around) / حَوِّلْ (transfer), قَبْلَ / قَبِلَ (accepted), آخِرِ (last) / آخَرَ (another).
_SIGNATURE = {"حول": "وْ", "بين": "يْ", "قبل": "بْ", "بعد": "عْ", "عند": "نْ", "آخر": "خِ"}


def _is_reading(word, forms):
    """False when a vowelled word shows it is not the preposition or head its letters spell."""
    for form in forms:
        if form in _SIGNATURE and any(c in MARKS for c in word):
            return _SIGNATURE[form] in word
    return True


def _passive(word):
    """A present passive verb (تُدْفَعُ, يُخْصَمُ): damma on the prefix, fatha on the letter
    before the last. Its subject, not an object, follows. Form II-IV actives (يُقَدِّمُ) have a kasra there."""
    letters = [i for i, c in enumerate(word) if c not in MARKS]
    if len(letters) < 3 or word[letters[0]] not in "يتنأ":
        return False
    def marks(k):
        end = letters[k + 1] if k + 1 < len(letters) else len(word)
        return word[letters[k] + 1:end]
    return DAMMA in marks(0) and FATHA in marks(len(letters) - 2)


def _last_mark(word):
    marks = [c for c in word if c in MARKS and c != SHADDA]
    return marks[-1] if marks and word[-1] in MARKS else ""


def _case_of_mark(mark):
    return {DAMMA: NOM, DAMMATAN: NOM, KASRA: GEN, KASRATAN: GEN, FATHA: ACC, FATHATAN: ACC}.get(mark)


def _case_before(text, start, default=NOM):
    """The case of a number that starts at ``text[start]``, from the word before it.

    A preposition or a construct noun before it: genitive. A glued بِـ لِـ كَـ:
    genitive. A verb that takes it as object (a known verb, an imperative, a past
    verb with its subject suffix): accusative. وَ: the case of the number before.
    Anything else: ``default`` (nominative, as subject or predicate)."""
    before = text[:start]
    glued = _PROCLITIC_GLUED.search(before)
    if glued:
        if glued[1] in "بلك":
            return GEN
        if glued[1] in "وف":
            head = before[:glued.start()].rstrip()
            previous = re.search(r"(\d[\d,.:]*)\s*%?(?:\s+\S+)?$", head)
            if previous:
                return _case_before(head, previous.start(1), default)
            before_and = _WORD.findall(head[-30:])
            if before_and and head.endswith(before_and[-1]):
                last = strip_tashkeel(before_and[-1])
                if last.endswith(("ين", "تين")) and len(last) > 3:
                    return GEN                             # بَعْدَ سَاعَتَيْنِ وَ20 دَقِيقَةً: the dual's oblique case
                if last.endswith(("ان", "تان", "ون")) and len(last) > 3:
                    return NOM
            return _STATE["case"] or default
    if _CLAUSE_END.search(before):
        return default
    words = _WORD.findall(before[-80:])
    if not words or not re.search(rf"{re.escape(words[-1])}[\s,]*$", before):
        return default
    word = words[-1]
    forms = _skeletons(word)
    if any(form in _PREPOSITIONS for form in forms) and _is_reading(word, forms):
        return GEN
    if forms[0] in _INNA or (any(form in _NUMBER_VERBS for form in forms) and not _passive(word)):
        return ACC
    if any(form in _KANA for form in forms) and SHADDA not in word:
        return default                                     # كَانَتْ 3 ...: كان is followed by its subject
    following = re.match(rf"[\d,.:/%]+\s*({_WORD.pattern})?", text[start:])
    counts = bool(following and following[1] and _is_counted_noun(following[1]))
    if any(form in _WEEKDAYS for form in forms) or (forms[0] in _LABEL_NOUNS and not counts):   # apposition
        return _case_of_mark(_last_mark(word)) or default
    if forms[0] in _PREPOSITION_PRONOUNS:
        return default                                     # لَدَيْنَا 3 فُرُوعٍ: the number is the subject
    if word.endswith(f"{FATHA}ت{SUKUN}"):
        return default                                     # تَأَخَّرَتْ 3%: the feminine ت, its subject follows
    definite = any(form.startswith(("ال", "لل")) for form in forms)                 # لِلْجِسْمِ, وَلِلْحَشَرَةِ
    if not definite and (word.endswith(SUKUN) or _verb_with_subject(word)):
        return ACC                                         # اُطْلُبْ, دَفَعْتَ, تَقْبَلُونَ: a verb before its object
    construct = not definite and _last_mark(word) in (FATHA, DAMMA, KASRA)
    # A noun in construct: one of the usual heads, any word in ta marbuta with a short vowel (a verb never ends
    # in ة: مُدَّةِ 5), or a noun behind a glued preposition (بِسُرْعَةِ 80, a verb never takes بِـ).
    if construct and ((any(f in _CONSTRUCT_HEADS for f in _skeletons(word, pronouns=False)) and _is_reading(word, forms)) or (strip_tashkeel(word).endswith(MARBUTA) and _last_mark(word) != FATHA)
                      or (word[0] in "بلك" and word[1:2] == KASRA)):
        return GEN
    # A verb earlier in the clause whose object or predicate the number is: بَلَغَتْ أَرْبَاحُ الشَّرِكَةِ 3 ...
    clause = re.split(r"[.?!؟:;,،]", before)[-1]
    if word[-1] in (DAMMATAN, KASRATAN, FATHATAN) or word.endswith(FATHATAN + ALIF):
        return default                                     # صُنْدُوقُ بَرِيدٍ 1250: the number names the noun before it
    if _PRONOUN_SUBJECT.search(word):
        two_back = _WORD.findall(before[-80:])[-2:-1]
        if two_back and any(f in _KANA for f in _skeletons(two_back[0])) and SHADDA not in two_back[0]:
            return ACC                                     # أَصْبَحَ رَصِيدُكَ 0: the predicate of أصبح
        return default                                     # قَدْرُهُ 3.75%, وَزْنُهَا 7 كغ: a predicate
    for earlier in reversed(_WORD.findall(clause)[-8:-1]):                      # not the word right before
        if earlier.endswith((FATHATAN, FATHATAN + ALIF)):
            break                                          # يُقَدِّمُ ... تَمْوِيلًا ...: the verb has its object
        if _verb_with_subject(earlier) and not strip_tashkeel(earlier).startswith("ال"):
            return ACC                                     # أَعْطَيْتُ الْبَائِعَ 50 رِيَالًا
        forms = _skeletons(earlier)
        if any(form in _DURATION_VERBS for form in forms) and not _passive(earlier):
            return ACC
        if (any(form in _NUMBER_VERBS for form in forms) and not _passive(earlier)) or \
                (any(form in _KANA for form in forms) and SHADDA not in earlier):
            return ACC
    return default


def _say(match, words, case=None):
    """``words`` in place of ``match``: glued to a proclitic written right before it (لِـ180),
    spaced otherwise. Records the case for a number joined to this one by وَ."""
    if case:
        _STATE["case"] = case
    before = match.string[:match.start()]
    return ("" if _PROCLITIC_GLUED.search(before) else " ") + words + " "


def _spell_number(match):
    whole, _, fraction = match[0].replace(",", "").partition(".")
    if len(whole) > 12 or (len(whole) >= 9 and "," not in match[0]):    # a unified or account number: digit by digit
        return _say(match, " ".join(_ONES[int(d)] for d in whole + fraction))
    case = _case_before(match.string, match.start())
    return _say(match, cardinal(whole, case) + _decimal_part(fraction, case), case)


def _decimal_part(fraction, case):
    """3.5 -> ثَلَاثَةٌ فَاصِلَةُ خَمْسَةٍ: فَاصِلَة takes the number's case, the decimals are its
    genitive; decimals with a leading zero or more than three digits are read one by one."""
    if not fraction:
        return ""
    if len(fraction) <= 3 and fraction[0] != "0":
        return " فَاصِلَة" + _CASE_MARK[case] + " " + cardinal(fraction, GEN)
    return " فَاصِلَة" + _CASE_MARK[case] + " " + " ".join(_ONES[int(d)] for d in fraction)


# ------------------------------------------------------ counted nouns
_SCORING = str.maketrans({"آ": "ا", "أ": "ا", "إ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
# A singular ending in ta marbuta is feminine; a plural's gender is its singular's, so
# feminine plurals are listed (a sound plural in ات can be masculine: مَطَارَات).
# Skeleton keys, ة folded to ه. A noun not decided here counts as masculine.
_FEMININE_COUNTED = frozenset(skeleton.translate(_SCORING) for skeleton in (
    "ساعات", "دقائق", "ثوان", "ثواني", "سنوات", "سنين", "صفحات", "مرات", "غرف", "معاملات", "نسخ", "كلمات", "رسائل",
    "ملاحظات", "مهام", "حصص", "قطع", "بطاقات", "شركات", "تذاكر", "طلبيات", "صور", "جلسات", "درجات", "طالبات",
    "سيارات", "دول", "مدن", "لغات", "نقاط", "مراحل", "حقائب", "رحلات", "فرص", "ليال", "ليالي", "مدارس",
    "حجرات", "ركعات", "فقرات", "وحدات", "حالات", "عمليات", "زيارات", "مكالمات", "خدمات", "رسالات", "قطع",
    "شمس", "أرض", "دار", "نفس", "عين", "يد", "حرب", "بئر", "ريح"))
_MASCULINE_IN_TA = frozenset(("خليفه", "حمزه", "طلحه", "اسامه", "معاويه"))
# Words a number can stand before that are not its counted noun.
_NOT_COUNTED = _PREPOSITIONS | frozenset((
    "و", "أو", "او", "ثم", "أم", "بل", "لكن", "إذا", "اذا", "إن", "أن", "ان", "لا", "لم", "لن", "قد", "هل", "ما",
    "كل", "فقط", "تقريبا", "أيضا", "ايضا", "هذا", "هذه", "ذلك", "تلك", "الذي", "التي", "حيث", "كما", "مثل",
    "يوميا", "شهريا", "سنويا", "أسبوعيا", "صباحا", "مساء", "ظهرا", "عصرا", "فجرا", "ليلا", "بالضبط",
    "زائد", "ناقص", "يساوي", "ضرب", "أي", "اي", "مجانا", "فورا", "حالا", "دائما", "معا", "جدا", "سويا",
    "هو", "هي", "هم", "نحن", "أنا", "انا", "أنت", "انت", "يا"))


def _is_feminine(word):
    bare = strip_tashkeel(word)
    if bare.endswith("ا") and len(bare) > 3:               # an accusative alif: طَالِبًا
        bare = bare[:-1]
    key = bare.translate(_SCORING)
    if key in _FEMININE_COUNTED:
        return True
    return key.endswith("ه") and key not in _MASCULINE_IN_TA


_COMPOUND_PREPOSITIONS = frozenset(("بجانب", "بسبب", "بفضل", "بدلا", "بحسب", "حسب", "لأجل", "كذلك", "بعدها",
                                    "قبلها", "بينما", "لكي", "حتى", "بدون", "بلا", "مقابل"))
_OWNED = re.compile(f"[{DAMMA}{KASRA}{FATHA}](?:ه[{DAMMA}{KASRA}]?|هَا|هُمْ|هِمْ|كَ|كِ|كُمْ|نَا|ي)$")


def _is_counted_noun(word):
    """A counted noun is indefinite: no article, no possessive pronoun (جَائِزَتَهُ), not a
    particle or a compound preposition (بِجَانِبِ), not a month."""
    bare = strip_tashkeel(word)
    return not (bare in _NOT_COUNTED or bare in _COMPOUND_PREPOSITIONS or bare.startswith("ال") or len(bare) < 2
                or _month_index(word)[0] or (bare[0] in _PROCLITICS and bare[1:] in _NOT_COUNTED) or _OWNED.search(word))


def _fits_count(number, noun):
    """The noun's written case agrees with what the count needs: 3..10 and hundreds a genitive,
    11..99 an accusative. A nominative noun (الْعَدَدُ 7 عَدَدٌ) is the predicate, not the counted noun."""
    mark = _last_mark(noun)
    mark = "" if mark == SUKUN else mark
    if mark in (DAMMA, DAMMATAN):
        return False
    after = _noun_case_after(number)
    if after == "accusative":
        return mark in ("", FATHATAN, FATHA) or noun.endswith(FATHATAN + ALIF)
    return mark in ("", KASRA, KASRATAN, FATHA)                # a diptote genitive has fatha (رَسَائِلَ)


def _dual(word, case):
    """The dual of a written singular noun: رِيَالٍ -> رِيَالَانِ, رِسَالَةً -> رِسَالَتَيْنِ."""
    stem = word
    while stem and (stem[-1] in MARKS or (stem[-1] == ALIF and len(strip_tashkeel(stem)) > 3 and FATHATAN in stem[-3:])):
        stem = stem[:-1]
    if stem.endswith(MARBUTA):
        stem = stem[:-1] + "ت"
    return stem + ("َانِ" if case == NOM else "َيْنِ")


def _with_case(word, case):
    """A written singular noun put in ``case`` with nunation: رِيَالٌ -> رِيَالٌ / رِيَالًا.
    A word ending in a long vowel (كِيلُو, رَادْيُو) is indeclinable and stays as written."""
    stem = word.rstrip("".join(MARKS))
    if stem[-1:] in (WAW, YA) and not word.endswith((SHADDA, DAMMATAN, KASRATAN)):
        return word
    if stem.endswith(ALIF) and len(strip_tashkeel(stem)) > 3 and FATHATAN in word:
        stem = stem[:-1].rstrip("".join(MARKS))              # كِتَابًا: the alif and its nunation go together
    return _declined(stem, case)


_COUNTED_NOUN = re.compile(rf"(?<![\d.,/:])(\d+(?:,\d{{3}})*)(?!\d|[.,]\d|[/:])\s+({_WORD.pattern})")


def _spell_counted(match):
    """A number before the noun it counts: it agrees with the noun's gender and,
    from 3 to 10 and from 100 up, stands in construct with it. 1 follows its noun
    (رِسَالَةٌ وَاحِدَةٌ); 2 is the noun's dual."""
    number, noun = int(match[1].replace(",", "")), match[2]
    if not _is_counted_noun(noun) or number >= 10 ** 12 or (number > 2 and not _fits_count(number, noun)):
        return match[0]
    case = _case_before(match.string, match.start())
    fem = _is_feminine(noun)
    if number == 1:
        return _say(match, _with_case(noun, case) + " " + _unit(1, case, fem), case)
    if number == 2:
        bare = strip_tashkeel(noun)
        return _say(match, noun if bare.endswith(("ين", "ان")) and len(bare) > 4 else _dual(noun, case), case)
    construct = _noun_case_after(number) != "accusative"
    return _say(match, cardinal(number, case, fem, construct) + " " + noun, case)


# ------------------------------------------------------ ordinals
_ORD_M = (None, "الْأَوَّل", "الثَّانِي", "الثَّالِث", "الرَّابِع", "الْخَامِس", "السَّادِس", "السَّابِع", "الثَّامِن",
          "التَّاسِع", "الْعَاشِر")
_ORD_F = (None, "الْأُولَى", "الثَّانِيَة", "الثَّالِثَة", "الرَّابِعَة", "الْخَامِسَة", "السَّادِسَة", "السَّابِعَة",
          "الثَّامِنَة", "التَّاسِعَة", "الْعَاشِرَة")
_ORD_TENS_NOM = (None, None, "الْعِشْرُونَ", "الثَّلَاثُونَ", "الْأَرْبَعُونَ", "الْخَمْسُونَ", "السِّتُّونَ", "السَّبْعُونَ",
                 "الثَّمَانُونَ", "التِّسْعُونَ")
_ORD_TENS_OBL = (None, None, "الْعِشْرِينَ", "الثَّلَاثِينَ", "الْأَرْبَعِينَ", "الْخَمْسِينَ", "السِّتِّينَ", "السَّبْعِينَ",
                 "الثَّمَانِينَ", "التِّسْعِينَ")


def _ordinal_unit(d, case, fem):
    if d == 1 and not fem:
        return "الْأَوَّل" + _CASE_MARK[case]
    word = (_ORD_F if fem else _ORD_M)[d]
    if word.endswith(MAQSURA):
        return word
    if word.endswith("ي"):                                   # الثَّانِي: no vowel shows in nom and gen
        return word + (FATHA if case == ACC else "")
    return word + _CASE_MARK[case]


def ordinal(n, case=NOM, fem=False):
    """1..99 as a definite ordinal: الْخَامِسَ عَشَرَ (11..19 fixed on fatha), الْحَادِي وَالْعِشْرُونَ."""
    if not 1 <= n <= 99:
        raise ValueError("ordinal out of range")
    if n <= 10:
        return _ordinal_unit(n, case, fem)
    if n < 20:
        d = n - 10
        head = {1: "الْحَادِيَةَ" if fem else "الْحَادِيَ", 2: "الثَّانِيَةَ" if fem else "الثَّانِيَ"}.get(d)
        head = head or (_ORD_F if fem else _ORD_M)[d] + FATHA
        return head + (" عَشْرَةَ" if fem else " عَشَرَ")
    tens, d = divmod(n, 10)
    ten = (_ORD_TENS_NOM if case == NOM else _ORD_TENS_OBL)[tens]
    if not d:
        return ten
    unit = ("الْحَادِيَة" + _CASE_MARK[case] if fem else "الْحَادِي" + (FATHA if case == ACC else "")) if d == 1 \
        else _ordinal_unit(d, case, fem)
    return unit + _AND + ten


def _day_ordinal(day, case=GEN):
    """The day of a month (اليوم, masculine): الْأَوَّلِ, الْخَامِسَ عَشَرَ, الْحَادِي وَالثَّلَاثِينَ."""
    return ordinal(day, case)


# ------------------------------------------------------ clock times
_HOUR_ONE = "الْوَاحِدَة"


def _hour(h, case):
    return _HOUR_ONE + _CASE_MARK[case] if h == 1 else ordinal(h, case, fem=True)


_MINUTE = Noun("دَقِيقَة", "دَقَائِق", fem=True, diptote=True)


def _part_of_day(hour24):
    """Said after a time written on the 24-hour dial, where the 12-hour reading alone is ambiguous."""
    if hour24 < 4:
        return "لَيْلًا"
    if hour24 < 12:
        return "صَبَاحًا"
    if hour24 < 15:
        return "ظُهْرًا"
    if hour24 < 18:
        return "عَصْرًا"
    return "مَسَاءً"


def _clock_words(hour24, minute, case=ACC, part=None):
    """A clock time read on the twelve-hour dial, in ``case`` (accusative: an adverb of time).
    3:45 -> الثَّالِثَةَ وَخَمْسًا وَأَرْبَعِينَ دَقِيقَةً; 19:00 -> السَّابِعَةَ مَسَاءً.
    ``part``: the part of day the writer gave (AM, ص); else a 24-hour time says its own."""
    hour = hour24 % 12 or 12
    words = _hour(hour, case)
    if minute == 15:
        words += _AND + "الرُّبْع" + _CASE_MARK[case]
    elif minute == 30:
        words += _AND + "النِّصْف" + _CASE_MARK[case]
    elif minute:
        words += _AND + counted(minute, _MINUTE, case)
    if part:
        words += " " + part
    elif part is None and (hour24 >= 13 or hour24 == 0):
        words += " " + _part_of_day(hour24)
    return words


_PART_WORDS = ("صباحا", "صباح", "مساء", "مساء", "ظهرا", "عصرا", "فجرا", "ليلا")
_PART_ALT = "|".join(_letters_with_marks(word) for word in sorted(set(_PART_WORDS), key=len, reverse=True))
_TIME = re.compile(rf"(?<![\d.,:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])(?:\s*(AM|PM|am|pm|ص|م)(?![{_ARABIC}{_MARK_CLASS}A-Za-z]))?")
_TIME_RANGE = re.compile(rf"(?:{_letters_with_marks('من')}\s+)?(?<![\d.,:])([01]?\d|2[0-3]):([0-5]\d)\s*[-—]\s*"
                         r"([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
# A bare hour the writer marks as one: 9 ص, 11 م, or من 8 إلى 4 عصرا.
_BARE_HOUR = re.compile(rf"(?<![\d.,:/])(1[0-2]|0?[1-9])\s*(ص|م)(?![{_ARABIC}{_MARK_CLASS}])")
_HOUR_RANGE = re.compile(rf"({_letters_with_marks('من')})\s+(1[0-2]|0?[1-9])\s+({_letters_with_marks('إلى')}|"
                         rf"{_letters_with_marks('حتى')})\s+(1[0-2]|0?[1-9])(?=\s+(?:{_PART_ALT}))")


def _named_part(mark, hour):
    if mark in ("AM", "am", "ص"):
        return "صَبَاحًا" if hour != 12 else "ظُهْرًا"
    if mark in ("PM", "pm"):
        return _part_of_day(hour % 12 + 12)
    return "مَسَاءً" if mark == "م" else None


def _time_case(text, start):
    """A time takes the case of السَّاعَة written before it, the genitive after a
    preposition, and is otherwise an adverb of time (accusative)."""
    words = _WORD.findall(text[:start][-40:])
    if words and strip_tashkeel(words[-1]).endswith("ساعة") and text[:start].rstrip().endswith(words[-1]):
        return _case_of_mark(_last_mark(words[-1])) or ACC
    return _case_before(text, start, default=ACC)


_PART_AFTER = re.compile(rf"\s*(?:{_PART_ALT}|{_letters_with_marks('بعد')}\s+ال|{_letters_with_marks('قبل')}\s+ال|"
                         rf"{_letters_with_marks('منتصف')})")


def _spell_time(match):
    hour = int(match[1])
    part = _named_part(match[3], hour) if match[3] else None
    if not part and _PART_AFTER.match(match.string, match.end()):
        part = ""                                          # 13:20 ظُهْرًا: the writer says the part of day
    return _say(match, _clock_words(hour, int(match[2]), _time_case(match.string, match.start()), part))


def _spell_time_range(match):
    first, second = (int(match[1]), int(match[2])), (int(match[3]), int(match[4]))
    part = _part_of_day(first[0]) if second[0] >= 13 and first[0] < 12 else None
    return _say(match, "مِنَ " + _clock_words(*first, GEN, part) + " إِلَى " + _clock_words(*second, GEN))


def _spell_bare_hour(match):
    hour = int(match[1])
    return _say(match, _hour(hour, _time_case(match.string, match.start())) + " " + _named_part(match[2], hour))


def _spell_hour_range(match):
    to = "حَتَّى" if "ح" in match[3] else "إِلَى"
    return f" مِنَ {_hour(int(match[2]), GEN)} {to} {_hour(int(match[4]), GEN)} "


# ------------------------------------------------------ money
_DOLLAR = Noun("دُولَار", "دُولَارَات")
_CENT = Noun("سِنْت", "سِنْتَات")
_EURO = Noun("يُورُو", "يُورُو", invariable=True)
_STERLING = Noun("جُنَيْه", "جُنَيْهَات", adjective="إِسْتِرْلِينِيّ")
_PENNY = Noun("بِنْس", "بِنْسَات")
_POUND = Noun("جُنَيْه", "جُنَيْهَات")
_PIASTRE = Noun("قِرْش", "قُرُوش")
_RIYAL = Noun("رِيَال", "رِيَالَات")
_HALALA = Noun("هَلَلَة", "هَلَلَات", fem=True)
_DIRHAM = Noun("دِرْهَم", "دَرَاهِم", diptote=True)
_FILS = Noun("فِلْس", "فُلُوس")
_DINAR = Noun("دِينَار", "دَنَانِير", diptote=True)
# £ alone is the pound sterling; the Egyptian pound is written ج.م or جنيه.
_SIGNS = {"$": (_DOLLAR, _CENT), "€": (_EURO, _CENT), "£": (_STERLING, _PENNY)}
_CODES = {
    "SAR": (Noun("رِيَال", "رِيَالَات", adjective="سُعُودِيّ"), _HALALA),
    "USD": (Noun("دُولَار", "دُولَارَات", adjective="أَمْرِيكِيّ"), _CENT),
    "EUR": (_EURO, _CENT), "GBP": (_STERLING, _PENNY),
    "EGP": (Noun("جُنَيْه", "جُنَيْهَات", adjective="مِصْرِيّ"), _PIASTRE),
    "AED": (Noun("دِرْهَم", "دَرَاهِم", diptote=True, adjective="إِمَارَاتِيّ"), _FILS),
    "KWD": (Noun("دِينَار", "دَنَانِير", diptote=True, adjective="كُوَيْتِيّ"), _FILS),
}
_ABBREVIATED = {"ر.س": "SAR", "ج.م": "EGP", "د.إ": "AED", "د.ك": "KWD"}
# A currency WORD after the amount: the bare written forms it takes, and its coins.
_CURRENCY_WORDS = {
    "ريال": (_RIYAL, _HALALA), "دولار": (_DOLLAR, _CENT), "يورو": (_EURO, _CENT), "درهم": (_DIRHAM, _FILS),
    "دينار": (_DINAR, _FILS), "جنيه": (_POUND, _PIASTRE),
}
_CURRENCY_FORMS = {"ريال": "ريال", "ريالا": "ريال", "ريالات": "ريال", "دولار": "دولار", "دولارا": "دولار",
                   "دولارات": "دولار", "يورو": "يورو", "درهم": "درهم", "درهما": "درهم", "دراهم": "درهم",
                   "دينار": "دينار", "دينارا": "دينار", "دنانير": "دينار", "جنيه": "جنيه", "جنيها": "جنيه",
                   "جنيهات": "جنيه"}
_AMOUNT = r"(\d+(?:,\d{3})*)(?:\.(\d{1,3}))?"
_MONEY = re.compile(rf"([$€£])\s?{_AMOUNT}(?!\d|\.\d)|(?<![\d.,]){_AMOUNT}\s?([$€£])")
_MONEY_CODE = re.compile(rf"(?<![\d.,]){_AMOUNT}\s?(SAR|USD|EUR|GBP|EGP|AED|KWD|"
                         + "|".join(re.escape(k) for k in _ABBREVIATED) + rf")(?![A-Za-z{_ARABIC}{_MARK_CLASS}])")
# The currency word is matched with any tashkeel on it (رِيَالًا), as writers vocalize it.
_MONEY_WORD = re.compile(rf"(?<![\d.,]){_AMOUNT}\s?((?:" + "|".join(
    _letters_with_marks(form) for form in sorted(_CURRENCY_FORMS, key=len, reverse=True)) + rf"))(?![{_ARABIC}])")
_DOT_THOUSANDS = re.compile(r"(?<![\d.,])(\d{1,3}(?:\.\d{3}){2,})(?!\d|\.\d)")


def _subunits(fraction, unit):
    """The digits after the point as a count of subunits: a dinar has 1000 fils (1.5 = 500), others 100."""
    places = 3 if unit.singular == "دِينَار" else 2
    return int((fraction or "0").ljust(places, "0"))


def _amount_words(whole, fraction, units, case):
    unit, part = units
    if fraction and len(fraction) > (3 if unit.singular == "دِينَار" else 2):
        return cardinal(whole, case) + _decimal_part(fraction, case) + " " + unit.form("singular", GEN)   # $3.999
    hundredths = _subunits(fraction, unit)
    words = counted(whole, unit, case) if whole or not hundredths else ""
    if hundredths:
        words += (_AND if words else "") + counted(hundredths, part, case)
    return words


def _spell_money(match):
    """$1,280.50 or 45$ -> ... دُولَارًا وَخَمْسُونَ سِنْتًا, in the case its place in the sentence gives."""
    sign = match[1] or match[6]
    whole, cents = (match[2], match[3]) if match[1] else (match[4], match[5])
    case = _case_before(match.string, match.start())
    return _say(match, _amount_words(int(whole.replace(",", "")), cents, _SIGNS[sign], case), case)


def _spell_money_code(match):
    code = _ABBREVIATED.get(match[3], match[3])
    case = _case_before(match.string, match.start())
    return _say(match, _amount_words(int(match[1].replace(",", "")), match[2], _CODES[code], case),
                case)


def _spell_money_word(match):
    """12.50 ريال -> اِثْنَا عَشَرَ رِيَالًا وَخَمْسُونَ هَلَلَةً (the halala is feminine)."""
    units = _CURRENCY_WORDS[_CURRENCY_FORMS[strip_tashkeel(match[3])]]
    case = _case_before(match.string, match.start())
    return _say(match, _amount_words(int(match[1].replace(",", "")), match[2], units, case), case)


# ------------------------------------------------------ percent, units, degrees, fractions, operators
_PERCENT = re.compile(r"(?<![\d.,])(\d+(?:,\d{3})*)(?:\.(\d+))?\s?%")


def _spell_percent(match):
    case = _case_before(match.string, match.start())
    try:
        words = cardinal(match[1].replace(",", ""), case) + _decimal_part(match[2], case)
    except ValueError:
        return match.group(0)   # a Whisper transcript can hold a number past the cardinal range
    return _say(match, words + " بِالْمِئَةِ", case)


_UNITS = {
    "كم": Noun("كِيلُومِتْر", "كِيلُومِتْرَات"), "km": Noun("كِيلُومِتْر", "كِيلُومِتْرَات"),
    "كغ": Noun("كِيلُوغْرَام", "كِيلُوغْرَامَات"), "كجم": Noun("كِيلُوغْرَام", "كِيلُوغْرَامَات"),
    "kg": Noun("كِيلُوغْرَام", "كِيلُوغْرَامَات"), "سم": Noun("سَنْتِيمِتْر", "سَنْتِيمِتْرَات"),
    "cm": Noun("سَنْتِيمِتْر", "سَنْتِيمِتْرَات"), "مم": Noun("مِلِّيمِتْر", "مِلِّيمِتْرَات"),
    "mm": Noun("مِلِّيمِتْر", "مِلِّيمِتْرَات"), "مل": Noun("مِلِّيلِتْر", "مِلِّيلِتْرَات"),
    "ml": Noun("مِلِّيلِتْر", "مِلِّيلِتْرَات"),
    "GB": Noun("غِيغَابَايْت", "غِيغَابَايْت", invariable=True), "MB": Noun("مِيغَابَايْت", "مِيغَابَايْت", invariable=True),
    "م": Noun("مِتْر", "أَمْتَار"),
    "TB": Noun("تِيرَابَايْت", "تِيرَابَايْت", invariable=True), "KB": Noun("كِيلُوبَايْت", "كِيلُوبَايْت", invariable=True),
}
_UNIT_RE = re.compile(rf"(?<![\d.,])(\d+(?:,\d{{3}})*)\s?({'|'.join(sorted(_UNITS, key=len, reverse=True))})"
                      rf"(?![{_ARABIC}{_MARK_CLASS}A-Za-z])")
# "per": a time unit after the slash is فِي, a quantity unit is لِـ.
_PER = {"س": " فِي السَّاعَةِ", "ساعة": " فِي السَّاعَةِ", "ث": " فِي الثَّانِيَةِ", "يوم": " فِي الْيَوْمِ",
        "شهر": " فِي الشَّهْرِ", "سنة": " فِي السَّنَةِ", "كغ": " لِلْكِيلُوغْرَامِ", "كجم": " لِلْكِيلُوغْرَامِ",
        "كيلو": " لِلْكِيلُو", "لتر": " لِلِّتْرِ", "قطعة": " لِلْقِطْعَةِ", "h": " فِي السَّاعَةِ", "kg": " لِلْكِيلُوغْرَامِ"}
_PER_RE = re.compile(rf"(?<=[{_ARABIC}{_MARK_CLASS}A-Za-z])\s*/\s*({'|'.join(sorted(_PER, key=len, reverse=True))})"
                     rf"(?![{_ARABIC}{_MARK_CLASS}A-Za-z])")


def _spell_unit(match):
    if match[2] == "م":                  # م is also the era (1957م) and مساء (11 م): metres only for a spaced amount over 12
        number = int(match[1].replace(",", ""))
        year = re.search(rf"(?:{_clitic_word('عام')}|{_clitic_word('سنة')})\s*$", match.string[:match.start()])
        if number <= 12 or year or not re.search(r"\s", match[0]):
            return match[0]
    case = _case_before(match.string, match.start())
    return _say(match, counted(int(match[1].replace(",", "")), _UNITS[match[2]], case), case)


_DEGREE = Noun("دَرَجَة", "دَرَجَات", fem=True)
_CELSIUS = Noun("دَرَجَة", "دَرَجَات", fem=True, adjective="مِئَوِيّ")
_DEGREES = re.compile(r"(?<![\d.,])([-−])?(\d+)\s?°\s?(C|F)?")


def _spell_degrees(match):
    case = _case_before(match.string, match.start())
    words = counted(int(match[2]), _CELSIUS if match[3] == "C" else _DEGREE, case)
    return _say(match, words + (" تَحْتَ الصِّفْرِ" if match[1] else ""), case)


# A slash between two small numbers that is not a date: a fraction (1/2, 3/4).
_FRACTIONS = {2: ("نِصْف", None), 3: ("ثُلُث", "أَثْلَاث"), 4: ("رُبْع", "أَرْبَاع"), 5: ("خُمُس", "أَخْمَاس"),
              6: ("سُدُس", "أَسْدَاس"), 7: ("سُبُع", "أَسْبَاع"), 8: ("ثُمُن", "أَثْمَان"), 9: ("تُسُع", "أَتْسَاع"),
              10: ("عُشْر", "أَعْشَار")}
_FRACTION = re.compile(r"(?<![\d/.])(\d{1,2})\s*/\s*(\d{1,2})(?![\d/])")


def _spell_fraction(match):
    top, bottom = int(match[1]), int(match[2])
    if not (1 <= top < bottom and bottom in _FRACTIONS):
        return match[0]
    one, many = _FRACTIONS[bottom]
    following = _WORD.match(match.string[match.end():].lstrip())
    construct = bool(following) and strip_tashkeel(following[0]) not in _NOT_COUNTED \
        and not any(f in _NUMBER_VERBS for f in _skeletons(following[0]))       # ثَلَاثَةُ أَرْبَاعِ كُوبِ
    case = _case_before(match.string, match.start())
    if top == 1:
        words = _declined(one, case, construct)
    elif top == 2:
        words = one + (("َا" if case == NOM else "َيْ") if construct else ("َانِ" if case == NOM else "َيْنِ"))
    else:
        words = _unit(top, case, False, True) + " " + many + (KASRA if construct else KASRATAN)
    return _say(match, words, case)


_OPERATORS = {"+": " زَائِدُ ", "×": " فِي ", "÷": " عَلَى ", "=": " يُسَاوِي "}
_OPERATOR = re.compile(rf"(?<=\d)\s*([+×÷=])\s*(?=\d)|(?<=[\d{_ARABIC}{_MARK_CLASS}])\s+([×÷=])\s+(?=[\d{_ARABIC}])")
_MINUS = re.compile(r"(?<=\d)\s+[-−]\s+(?=\d+\s*=)")
_PLUS_CODE = re.compile(r"(?<![\w+])\+(\d{1,4})(?!\d)")         # +20: a country code said بِلَس and its digits


# ------------------------------------------------------ dates
# Months, Gregorian transliterated (يناير family). A month in a date follows مِنْ
# (genitive; these names are diptotes, so the genitive is a fatha). Which month
# names to use is a regional choice; this set matches the eval set's مَارِس.
_MONTHS = ("يَنَايِرَ", "فِبْرَايِرَ", "مَارِسَ", "أَبْرِيلَ", "مَايُو", "يُونْيُو", "يُولْيُو", "أُغُسْطُسَ",
           "سِبْتَمْبِرَ", "أُكْتُوبَرَ", "نُوفَمْبِرَ", "دِيسَمْبِرَ")
_MONTH_BY_SKELETON = {strip_tashkeel(month): index + 1 for index, month in enumerate(_MONTHS)}
_MONTH_ALT = "|".join(_letters_with_marks(strip_tashkeel(month)) for month in _MONTHS)
# Hijri month names are not a regional choice (they are the same across Arabic); the
# Gregorian names are. ذو declines, so the pattern accepts ذو and the genitive ذي.
_HIJRI_MONTHS = ("مُحَرَّمَ", "صَفَرَ", "رَبِيعِ الْأَوَّلِ", "رَبِيعِ الثَّانِي", "جُمَادَى الْأُولَى", "جُمَادَى الْآخِرَةِ",
                 "رَجَبَ", "شَعْبَانَ", "رَمَضَانَ", "شَوَّالَ", "ذِي الْقَعْدَةِ", "ذِي الْحِجَّةِ")
_HIJRI_BASE = ("مُحَرَّم", "صَفَر", "رَبِيع الْأَوَّل", "رَبِيع الثَّانِي", "جُمَادَى الْأُولَى", "جُمَادَى الْآخِرَة",
               "رَجَب", "شَعْبَان", "رَمَضَان", "شَوَّال", "ذو الْقَعْدَة", "ذو الْحِجَّة")


def _hijri_pattern(base):
    letters = _letters_with_marks(strip_tashkeel(base))
    if base.startswith("ذو"):
        letters = "(?:" + letters + "|" + _letters_with_marks(strip_tashkeel(base).replace("ذو", "ذي")) + ")"
    return letters


_HIJRI_ALT = "|".join(_hijri_pattern(base) for base in _HIJRI_BASE)
_HIJRI_BY_SKELETON = {strip_tashkeel(base): index + 1 for index, base in enumerate(_HIJRI_BASE)}
_ALL_MONTH_ALT = _MONTH_ALT + "|" + _HIJRI_ALT


def _month_index(text):
    """``(index, hijri)`` of a matched month name, or ``(None, False)`` if it is not one."""
    skeleton = strip_tashkeel(text)
    if skeleton in _MONTH_BY_SKELETON:
        return _MONTH_BY_SKELETON[skeleton], False
    return _HIJRI_BY_SKELETON.get(skeleton.replace("ذي", "ذو"), None), skeleton.replace("ذي", "ذو") in _HIJRI_BY_SKELETON


def _year_words(year, fem=False):
    """A year in the genitive (after عَامِ, or counted after سَنَةِ, then feminine): 2026 -> أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ."""
    return cardinal(year, GEN, fem)


def _days_in_month(month, year):
    if month == 2:
        return 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28
    return (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[month - 1]


def _valid_date(day, month, year):
    return 1 <= month <= 12 and 1 <= day <= _days_in_month(month, year) and 1000 <= year <= 3000


def _valid_day(day, month, year, hijri):
    """A Hijri month is 29 or 30 days; the exact month length per year needs the
    astronomical calendar, so 30 is accepted and only 31 is read as plain digits."""
    if hijri:
        return 1 <= month <= 12 and 1 <= day <= 30 and 1 <= year <= 3000
    return _valid_date(day, month, year)


# The era after a year: هـ (the tatweel is gone by now) or م, standing alone.
_ERA = rf"(ه|م)?(?![{_ARABIC}{_MARK_CLASS}])"
_ERA_WORD = {"ه": " هِجْرِيًّا", "م": " مِيلَادِيًّا"}


def _date_words(day, month, year=None, hijri=False, era=None, case=GEN):
    """الْخَامِسَ عَشَرَ مِنْ دِيسَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ (عَامَ: an adverb of time)."""
    months = _HIJRI_MONTHS if hijri else _MONTHS
    words = _day_ordinal(day, case) + " مِنْ " + months[month - 1]
    if year:
        words += " عَامَ " + _year_words(year) + _ERA_WORD.get(era, "")
    return words


def _date_case(text, start):
    return _case_before(text, start, default=NOM)


_YEAR_RE = re.compile(rf"({_clitic_word('عام')}|{_clitic_word('سنة')})\s+(\d{{3,4}}(?:{_ERA})|\d{{1,2}}(?:(ه)(?![{_ARABIC}{_MARK_CLASS}])))")
_YEAR_RANGE = re.compile(rf"({_clitic_word('عام')}|{_clitic_word('سنة')}|{_clitic_word('أعوام')}|{_clitic_word('سنوات')})"
                         rf"\s+(\d{{3,4}})\s*[-—]\s*(\d{{3,4}})(?!\d)")
_DAY_RANGE = re.compile(rf"""
    (?:({_letters_with_marks('من')}|{_letters_with_marks('بين')})\s+)? (?<![\d.]) (\d{{1,2}})
    \s*(?:[-—]|{_letters_with_marks('إلى')}|(?<=\s)و[{_MARK_CLASS}]*|\s+و[{_MARK_CLASS}]*)\s* (\d{{1,2}}) \s+
    ({_ALL_MONTH_ALT}) (?:\s+(\d{{4}}){_ERA})?
""", re.X)
_DAY_MONTH = re.compile(rf"(?<![\d.])(\d{{1,2}})\s+({_ALL_MONTH_ALT})(?:\s+(\d{{3,4}}){_ERA})?(?!\d)")
_MONTH_YEAR = re.compile(rf"(?<![{_ARABIC}{_MARK_CLASS}])({_ALL_MONTH_ALT})\s+(\d{{4}}){_ERA}")
_MONTH_YEAR_DIGITS = re.compile(r"(?<![\d/.])(\d{1,2})\s*/\s*(\d{4})(?![\d/])")
_DMY = re.compile(rf"(?<![\d/.])(\d{{1,2}})\s*/\s*(\d{{1,2}})\s*/\s*(\d{{4}}){_ERA}")
# A day-month without a year: a date when the first number cannot be a month (17/11), or after تاريخ / يوم.
_DM = re.compile(r"(?<![\d/.])(\d{1,2})\s*/\s*(\d{1,2})(?![\d/])")
_DATE_CUE = re.compile(rf"(?:{_clitic_word('تاريخ')}|{_clitic_word('يوم')})\s*$")
# A card expiry, MM/YY after صلاحية or انتهاء.
_EXPIRY = re.compile(rf"((?:{_clitic_word('صلاحية')}|{_clitic_word('انتهاء')})(?:\s+[{_ARABIC}][{_ARABIC}{_MARK_CLASS}]*)?)"
                     rf"\s+(0[1-9]|1[0-2])\s*/\s*(\d{{2}})(?![\d/])")
_ISO = re.compile(r"(?<![\d/.])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d/-])")
_ISO_TIME = re.compile(r"(?<![\d/.])(\d{4})-(\d{1,2})-(\d{1,2})[ T]([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
_MIN_ILA_YEARS = re.compile(rf"(?<![ء-ي]){_letters_with_marks('من')}\s+(\d{{3,4}})\s+"
                            rf"({_letters_with_marks('إلى')}|{_letters_with_marks('حتى')})\s+(\d{{3,4}})(?!\d){_ERA}")


def _spell_iso_time(match):
    year, month, day = int(match[1]), int(match[2]), int(match[3])
    if not _valid_date(day, month, year):
        return match[0]
    case = _date_case(match.string, match.start())
    return _say(match, _date_words(day, month, year, case=case) + ", السَّاعَةَ " + _clock_words(int(match[4]), int(match[5])))


def _spell_min_ila_years(match):
    """من 2024 إلى 2026 -> مِنْ عَامِ أَلْفَيْنِ وَأَرْبَعَةٍ وَعِشْرِينَ إِلَى عَامِ ... (years in the genitive).
    Three-digit years (750 to 1258) are read without عَام, as numbers after the prepositions."""
    first, second = int(match[1]), int(match[3])
    if not 100 <= first < second <= 2999:
        return match[0]
    to = "حَتَّى" if "ح" in match[2] else "إِلَى"
    era = _ERA_WORD.get(match[4], "")
    if first < 1000:
        return f" مِنْ {cardinal(first, GEN)} {to} {cardinal(second, GEN)}{era} "
    return f" مِنْ عَامِ {_year_words(first)} {to} عَامِ {_year_words(second)}{era} "


def _spell_iso(match):
    year, month, day = int(match[1]), int(match[2]), int(match[3])
    if not _valid_date(day, month, year):
        return match[0]
    return _say(match, _date_words(day, month, year, case=_date_case(match.string, match.start())))


def _spell_dmy(match):
    day, month, year, era = int(match[1]), int(match[2]), int(match[3]), match[4]
    hijri = era == "ه"
    if not _valid_day(day, month, year, hijri):
        return match[0]
    return _say(match, _date_words(day, month, year, hijri, era, _date_case(match.string, match.start())))


def _spell_dm(match):
    day, month = int(match[1]), int(match[2])
    cue = _DATE_CUE.search(match.string[:match.start()])
    if not 1 <= month <= 12 or day > _days_in_month(month, 2024) or (day <= 12 and not cue):
        return match[0]
    return _say(match, _date_words(day, month, case=_date_case(match.string, match.start())))


def _spell_expiry(match):
    month, year = int(match[2]), 2000 + int(match[3])
    return f"{match[1]} فِي {_MONTHS[month - 1]} عَامَ {_year_words(year)} "


def _spell_day_month(match):
    day = int(match[1])
    month, hijri = _month_index(match[2])
    year = int(match[3] or 0)
    if month is None or not _valid_day(day, month, year or 2024, hijri):
        return match[0]
    return _say(match, _date_words(day, month, year or None, hijri, match[4], _date_case(match.string, match.start())))


def _spell_month_year(match):
    month, hijri = _month_index(match[1])
    year = int(match[2])
    if month is None or not 1000 <= year <= 3000:
        return match[0]
    months = _HIJRI_MONTHS if hijri else _MONTHS
    return f" {months[month - 1]} عَامَ {_year_words(year)}{_ERA_WORD.get(match[3], '')} "


def _spell_month_year_digits(match):
    month, year = int(match[1]), int(match[2])
    if not (1 <= month <= 12 and 1000 <= year <= 3000):
        return match[0]
    return f" {_MONTHS[month - 1]} عَامَ {_year_words(year)} "


def _spell_year(match):
    """عام 2026 -> عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ; after سَنَة the year counts a feminine
    noun (سَنَةَ أَلْفٍ وَتِسْعِمِئَةٍ وَخَمْسٍ وَأَرْبَعِينَ). The sentence's own عام/سنة keeps its marks.
    An early Hijri year (92هـ, 1هـ) is a year only with its era."""
    digits = re.match(r"\d+", match[2])[0]
    era = match[3] or match[4]
    year = int(digits)
    if not 1 <= year <= 3000 or (year < 100 and era != "ه"):
        return match[0]
    fem = "سن" in strip_tashkeel(match[1])
    return f" {match[1]} {_year_words(year, fem)}{_ERA_WORD.get(era, '')} "


def _spell_year_range(match):
    first, second = int(match[2]), int(match[3])
    if not 100 <= first < second <= 3000:
        return match[0]
    fem = "سن" in strip_tashkeel(match[1])
    return f" {match[1]} مِنْ {_year_words(first, fem)} إِلَى {_year_words(second, fem)} "


def _spell_day_range(match):
    first, second = int(match[2]), int(match[3])
    month, hijri = _month_index(match[4])
    year = int(match[5] or 0)
    if month is None:
        return match[0]
    limit = _days_in_month(month, year or 2024) if not hijri else 30
    if not first < second <= limit:
        return match[0]
    months = _HIJRI_MONTHS if hijri else _MONTHS
    between = match[1] and "ب" in strip_tashkeel(match[1])[:1]
    head = f" بَيْنَ {_day_ordinal(first)} وَ" if between else f" مِنَ {_day_ordinal(first)} إِلَى "
    words = head + f"{_day_ordinal(second)} مِنْ {months[month - 1]}"
    if year:
        words += f" عَامَ {_year_words(year)}" + _ERA_WORD.get(match[6], "")
    return words + " "


# ------------------------------------------------------ ordinals after numbered nouns
# A number after one of these nouns is its rank (الْفَصْلُ الرَّابِعُ), in the noun's gender and case;
# so is a number after the article (الـ21, الـ3), which describes the noun before it.
_NUMBERED_NOUNS = {"فصل": False, "طابق": False, "صف": False, "درس": False, "جزء": False, "باب": False, "مستوى": False,
                   "قرن": False, "شوط": False, "مرتبة": True, "وحدة": True, "مرحلة": True, "حلقة": True, "دورة": True}
_NUMBERED = re.compile(rf"(?<![{_ARABIC}])((?:[{''.join(sorted(_PROCLITICS))}][{_MARK_CLASS}]*)?ا[{_MARK_CLASS}]*ل[{_MARK_CLASS}]*"
                       rf"(?:{'|'.join(_letters_with_marks(n) for n in sorted(_NUMBERED_NOUNS, key=len, reverse=True))}))"
                       rf"\s+(?:ال\s*)?(\d{{1,2}})(?![\d/,:%]|\.\d)")
_ARTICLE_NUMBER = re.compile(rf"({_WORD.pattern})\s+ال\s*(\d{{1,2}})(?![\d/,:%]|\.\d)")


def _noun_ordinal(noun, number):
    bare = strip_tashkeel(noun)
    stem = next((n for n in sorted(_NUMBERED_NOUNS, key=len, reverse=True) if bare.endswith(n)), None)
    fem = _NUMBERED_NOUNS[stem] if stem else _is_feminine(noun)
    case = _case_of_mark(_last_mark(noun)) or NOM
    return ordinal(number, case, fem)


def _spell_numbered(match):
    following = _WORD.match(match.string[match.end():].lstrip())
    if not 1 <= int(match[2]) <= 99 or (following and _is_counted_noun(following[0])):
        return match[0]                                       # فِي الصَّفِّ 25 طَالِبَةً: a count
    return f"{match[1]} {_noun_ordinal(match[1], int(match[2]))} "


def _spell_article_number(match):
    if not 1 <= int(match[2]) <= 99:
        return match[0]
    return f"{match[1]} {_noun_ordinal(match[1], int(match[2]))} "


# Phone numbers: digit by digit, never a quantity. Groups as written when there
# are separators, else 3-3-4 for a ten-digit local number and country code
# first for the rest. The comma between groups is a pause, part of the reading.
_PHONE = re.compile(rf"""
    (?<![\d.])
    (?: (?: \+ ? \d{{1,3}} | \( ? 0 \d{{1,3}} \)? | 0 \d{{1,3}} )
        (?: [ ()\-] \d{{2,7}} ) {{1,5}}
        | 00 \d{{9,13}} | \+ \d{{10,14}} | 0 \d{{9,10}}
    )
    (?!\d)
""", re.X)
# Emergency and service numbers, always digit by digit (911, 997 ambulance, 998 civil defence, 999 police, 112).
_SHORT_CODE = re.compile(r"(?<![\d.,])(911|997|998|999|112|993|937|940)(?!\d|[.,]\d)")


_PHONE_CUE = re.compile(rf"(?:رقم|اتصل|طوارئ|هاتف|إسعاف|شرطة|الدفاع)")


def _spell_short_code(match):
    """911 always; 997, 998, 999, 112 ... only where the sentence talks of calling (رَقْمُ الطَّوَارِئِ 997),
    never in arithmetic (الْعَدَدُ 999)."""
    around = strip_tashkeel(match.string[max(0, match.start() - 40):match.start()]) + \
        strip_tashkeel(match.string[match.end():match.end() + 20])
    if match[1] != "911" and not _PHONE_CUE.search(around):
        return match[0]
    return _say(match, " ".join(_ONES[int(d)] for d in match[1]))


def _phone_groups(digits):
    if len(digits) == 10:
        return [digits[:3], digits[3:6], digits[6:]]
    if len(digits) == 11:
        return [digits[:4], digits[4:7], digits[7:]]
    head = 2 if digits.startswith("00") else 3             # 00 international prefix, else a country code
    groups, rest = [digits[:head]], digits[head:]
    while len(rest) > 4:
        groups.append(rest[:3])
        rest = rest[3:]
    if rest:
        groups.append(rest)
    return groups


def _spell_phone(match):
    groups = re.findall(r"\d+", match[0].replace("+", " "))
    digits = "".join(groups)
    if len(digits) < 7:                                     # written like a phone but too short: not one
        return match[0]
    if len(groups) == 1:
        groups = _phone_groups(digits)
    words = ["بِلَس"] if match[0].startswith("+") else []   # Arabic speakers say the plus sign بلس
    words += [" ".join(_ONES[int(digit)] for digit in group) for group in groups]
    return " " + ", ".join(words) + " "


# Order and reference ids: no character is skipped. Letters are named the way
# Arabic speakers name Latin letters (English names in Arabic sounds); digits
# are read one by one; a pause between hyphen groups. # and "No." are said رَقْم.
_LETTER_NAMES = {"A": "أَيْ", "B": "بِي", "C": "سِي", "D": "دِي", "E": "إِي", "F": "إِف", "G": "جِي", "H": "إِيتْش",
                 "I": "آي", "J": "جِيه", "K": "كِيه", "L": "إِل", "M": "إِمْ", "N": "إِنْ", "O": "أُو", "P": "بِي",
                 "Q": "كِيُو", "R": "أَرْ", "S": "إِس", "T": "تِي", "U": "يُو", "V": "فِي", "W": "دَبْلْيُو",
                 "X": "إِكْس", "Y": "وَايْ", "Z": "زِد"}
_ORDER_ID = re.compile(r"""
    (?<![A-Za-z0-9])
    (?: No\.? \s+ | [#] \s* ) [A-Z0-9]{1,8} (?: - [A-Z0-9]{1,8} )*
    | [A-Z]{1,6} - \d{3,6} (?: - [A-Z0-9]{1,8} )*
    | \d{3,6} - [A-Z]{1,6} (?: - [A-Z0-9]{1,8} )*
    (?![A-Za-z0-9])
""", re.X)                                                # three or more digits: COVID-19 is not an order id
# A bare number is only an id in a context that says so: رقم (with proclitics,
# the article and a pronoun: رقمي, رقمه, رقمك), then at most two words, then four or more digits.
_ORDER_CONTEXT = re.compile(rf"({_clitic_word('رقم', 'يهك')})([\s:,]+(?:[{_ARABIC}{_MARK_CLASS}]+[\s:,]+){{0,2}})(\d{{4,}})(?!\d)")


def _spell_order_id(match):
    body, said = match[0], []
    prefix = ""
    if body.startswith("#") or body[:2] == "No":
        prefix = "رَقْم "
        body = body[1:].lstrip() if body.startswith("#") else body[2:].lstrip(". ")
    for part in body.split("-"):
        words = [_ONES[int(char)] if char.isdigit() else _LETTER_NAMES.get(char, "") for char in part]
        if "" in words or not words:
            return match[0]                                # a character the rules do not know: not an id
        said.append(" ".join(words))
    return " " + prefix + ", ".join(said) + " "


# People counted in a sequence: الزَّبُونُ رَقْمُ 1000 is the thousandth customer, not an id
# (الطَّلَبُ رَقْمُ 538210 is an id: a thing's number is read digit by digit).
_RANKED = frozenset(("الزبون", "العميل", "المتسابق", "اللاعب", "الفائز", "الزائر", "المشترك", "الطالب", "المسافر",
                     "الضيف", "المريض", "المتقدم", "الحاج"))


def _spell_order_digits(match):
    before = _WORD.findall(match.string[:match.start()][-40:])
    label = (not match[2].strip() and strip_tashkeel(match[1]) == "رقم" and before
             and strip_tashkeel(before[-1]) in _RANKED and match.string[:match.start()].rstrip().endswith(before[-1]))
    if label:                                               # الزَّبُونُ رَقْمُ 1000: the thousandth, a number
        return f"{match[1]}{match[2]}{cardinal(match[3], GEN)} "
    return f" {match[1]}{match[2]}" + " ".join(_ONES[int(digit)] for digit in match[3]) + " "


# ------------------------------------------------------ hijri dates, ibans, counted nouns
# IBANs: two country letters, two check digits, then the account. The letters are
# named, the digits read in groups of four as written (or from the left when the
# IBAN is one run). Only 15 to 34 alphanumeric characters count as an IBAN.
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{1,4}){4,8}(?![A-Za-z0-9])")


def _spell_iban(match):
    digits = re.sub(r"\s", "", match[0])[2:]
    if not 15 <= len(digits) + 2 <= 34:
        return match[0]
    groups = [digits[:2]] + [digits[index:index + 4] for index in range(2, len(digits), 4)]
    words = [" ".join(_LETTER_NAMES[letter] for letter in match[0][:2])]
    words += [" ".join(_ONES[int(digit)] for digit in group) for group in groups if group]
    return " " + ", ".join(words) + " "


# ------------------------------------------------------ Latin letters, symbols, abbreviations
# Words in Latin letters that Arabic speakers say inside Arabic sentences, as they say them. The model has only
# Arabic sounds: p becomes b, v becomes f, a hard g becomes gh. An acronym in capitals that is not here is spelled
# with ``_LETTER_NAMES``; any other word that is not here is skipped and reported (``Phonemized.unknown``). Add a
# client's product and brand names with ``LEXICON.update({...})``, keys in lower case.
LEXICON = {
    "whatsapp": "وَاتْسَاب", "google": "غُوغِل", "facebook": "فِيسْبُوك", "youtube": "يُوتْيُوب", "twitter": "تُوِيتَر",
    "instagram": "إِنْسْتَغْرَام", "email": "إِيمِيل", "internet": "إِنْتَرْنِت", "online": "أُونْلَايْن", "wifi": "وَايْ فَايْ",
    "ok": "أُوكِي", "laptop": "لَابْتُوب", "mobile": "مُوبَايِل", "iphone": "آيْفُون", "android": "أَنْدْرُويْد",
    "microsoft": "مَايْكْرُوسُوفْت", "zoom": "زُوم", "link": "لِينْك", "bluetooth": "بُلُوتُوث", "id": "آيْ دِيْ",
    # Acronyms said as words, not letter by letter.
    "pin": "بِنْ", "iban": "آيْبَان", "vat": "فَات", "nasa": "نَاسَا", "covid": "كُوفِيد",
    "support": "سَابُورْت", "shop": "شُوب", "com": "كُوم", "net": "نِت", "org": "أُورْغ", "www": "دَبْلْيُو دَبْلْيُو دَبْلْيُو",
    "info": "إِنْفُو", "contactless": "كُونْتَاكْتْ لِسْ", "cart": "كَارْت", "data": "دَاتَا", "full": "فُول",
    "system": "سِيسْتِم", "screenshot": "إِسْكْرِين شُوت", "upgrade": "أَبْغْرِيد", "password": "بَاسْوُورْد",
    "app": "آبْ", "apps": "آبْس", "store": "سْتُور", "play": "بْلَايْ", "router": "رَاوْتَر", "bus": "بَاص",
    "visa": "فِيزَا", "mastercard": "مَاسْتَرْكَارْد", "protein": "بْرُوتِين", "update": "أَبْدِيت", "login": "لُوغ إِنْ",
    "account": "أَكَاوْنْت", "ram": "رَام", "bank": "بَانْك", "help": "هِلْب", "care": "كِير", "jobs": "جُوبْز",
    "company": "كُومْبَانِي", "service": "سِيرْفِس", "telecom": "تِيلِيكُوم", "news": "نْيُوز", "mail": "مِيل",
    "esim": "إِي سِيم", "ios": "آيْ أُو إِس", "ph": "بِي إِيتْش", "apple": "آبِل", "pay": "بَايْ", "inverter": "إِنْفِرْتَر",
    "secure": "سِيكْيُور", "kafd": "كَافْد",
    "checkout": "تْشِيك آوْت", "share": "شِير", "mesh": "مِيش", "face": "فِيس", "roaming": "رُومِينْغ",
    "python": "بَايْثُون", "check": "تْشِيك", "in": "إِن", "vegetarian": "فِيجِيتِيرْيَان", "notification": "نُوتِيفِيكِيشِن",
    "post": "بُوسْت", "receipt": "رِسِيت", "newsletter": "نْيُوزْلِيتَر", "black": "بْلَاك", "friday": "فْرَايْدَاي",
    "settings": "سِيتِنْغْز", "username": "يُوزَرْنِيم", "auto": "أُوتُو", "renew": "رِينْيُو", "feedback": "فِيدْبَاك",
    "cashback": "كَاش بَاك", "delivery": "دِلِيفَرِي", "platform": "بْلَاتْفُورْم", "fiber": "فَايْبَر", "barcode": "بَارْكُود",
    "flight": "فْلَايْت", "mode": "مُود", "call": "كُول", "center": "سِنْتَر", "form": "فُورْم", "tracking": "تْرَاكِينْغ",
    "number": "نَمْبَر", "quiz": "كْوِيز", "firewall": "فَايَرْوُول", "coupon": "كُوبُون", "chat": "تْشَات", "website": "وِيبْسَايْت", "app store": "آبْ سْتُور",
}
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_EMOTICONS = frozenset(("XD", "XP"))                       # faces, not acronyms; :D is caught by its colon
_ENGLISH_DIGITS = ("زِيرُو", "وَانْ", "تُو", "ثْرِي", "فُور", "فَايْف", "سِكْس", "سِفِنْ", "إِيتْ", "نَايْن")


def _sukun(words):
    """Fixed foreign and code words in their pause form, written out: a final consonant takes
    its sukun (كَارْتْ), so no reader has to guess an ending. Never on ta marbuta (ةْ reads t)
    or a long vowel."""
    out = []
    for word in words.split():
        last = word.rstrip(SHADDA)
        if last and "\u0621" <= last[-1] <= "\u064A" and last[-1] not in (MARBUTA, ALIF, MAQSURA, YA, WAW):
            word += SUKUN
        out.append(word)
    return " ".join(out)


def _letters(word):
    return " ".join(_LETTER_NAMES[c] for c in word.upper())


def _latin(word):
    """How a Latin-letter word is said, or None: the LEXICON, else an acronym in capitals
    (or one capital letter) spelled with the letter names."""
    said = LEXICON.get(word.lower())
    if said:
        return _sukun(said)
    if word.isupper() and len(word) <= 6 and _STATE["arabic"] and word not in _EMOTICONS:
        return _sukun(_letters(word))           # an acronym inside an Arabic sentence, never a lone "XD"
    return None


def _spell_latin(match):
    if match.start() and match.string[match.start() - 1] in ":;=":
        return match[0]                                      # :D, ;P: a face
    said = _latin(match[0])
    return said if said else match[0]


# The article written before a Latin word (الـ cart): the word takes the article, a sun letter doubled.
_ARTICLE_LATIN = re.compile(rf"(?<![{_ARABIC}{_MARK_CLASS}])([{''.join(sorted(_PROCLITICS))}][{_MARK_CLASS}]*)?"
                            rf"ا[{_MARK_CLASS}]*ل[{_MARK_CLASS}]*\s*([A-Za-z]+)")


def _spell_article_latin(match):
    said = _latin(match[2])
    if not said:
        return match[0]
    head = said[0]
    joined = "ال" + head + SHADDA + said[1:] if head in _SUN else "الْ" + said
    return (match[1] or "") + joined


_EMAIL = re.compile(r"(?<![\w.])([A-Za-z0-9._-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![\w])")


def _spell_email(match):
    def part(text):
        words = []
        for piece in re.findall(r"[A-Za-z]+|\d|[._-]", text):
            if piece == ".":
                words.append("دُوت")
            elif piece in "_-":
                words.append("دَاش" if piece == "-" else "أَنْدَرْسْكُور")
            elif piece.isdigit():
                words.append(_ONES[int(piece)])
            else:
                words.append(_latin(piece) or _letters(piece))
        return _sukun(" ".join(words))
    return f" {part(match[1])} آتْ {part(match[2])} "


# A service code to dial (*100#): the star and the square are named, the digits read as a number.
_USSD = re.compile(r"(?<![\w*#])([*#][\d*#]*\d[\d*#]*[*#])|(?<![\w*#])([*#])(?![\w*#])")


def _spell_ussd(match):
    words = []
    for piece in re.findall(r"\d+|[*#]", match[1] or match[2]):
        if piece == "*":
            words.append("نَجْمَة")
        elif piece == "#":
            words.append("مُرَبَّعْ")
        else:
            words.append(cardinal(piece) if len(piece) <= 3 else " ".join(_ONES[int(d)] for d in piece))
    tail = "," if words[-1].endswith(MARBUTA) else ""          # نَجْمَة, ثُمَّ: a pause, not a guessed ending
    return " " + ", ".join(words) + tail + " "


# Latin letters with digits. A chemical formula (H2O, CO2): letters and English digits. A network generation (5G):
# the English digit. A code (flight SV1024, gate B7): letters named, digits one by one in Arabic.
_FORMULA = re.compile(r"(?<![A-Za-z0-9])((?:[A-Z][a-z]?\d*){2,})(?![A-Za-z0-9])")
_GENERATION = re.compile(r"(?<![A-Za-z0-9])(\d)([A-Z])(?![A-Za-z0-9])")
_CODE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]{1,3})(\d{1,5})(?![A-Za-z0-9-])")


def _spell_formula(match):
    formula = match[1]
    digits = re.findall(r"\d+", formula)
    lower = re.search("[a-z]", formula)
    if (not digits and not lower) or len(re.findall("[A-Z]", formula)) < 2 or any(len(d) > 2 for d in digits) \
            or formula.lower() in LEXICON:
        return match[0]                                     # SV1024: a code (long digit runs), not a formula; NaCl: one
    words = [_ENGLISH_DIGITS[int(c)] if c.isdigit() else _LETTER_NAMES[c.upper()] for c in formula if c.isalnum()]
    return " " + _sukun(" ".join(words)) + " "


def _spell_code(match):
    return " " + _sukun(_letters(match[1])) + " " + " ".join(_ONES[int(d)] for d in match[2]) + " "


# Arabic abbreviations. A title before a name takes the case its place gives it.
_TITLES = {"د": "الدُّكْتُور", "أ": "الْأُسْتَاذ", "م": "الْمُهَنْدِس"}
# Women's names without ta marbuta; a name in ة (سَارَة) is a woman's name already.
_WOMEN = frozenset(("مريم", "زينب", "هند", "سعاد", "نور", "رنا", "هدى", "منى", "سلمى", "ليلى", "نجلاء", "أسماء",
                    "شيماء", "دعاء", "إيمان", "مرام", "ريم", "جنى", "لمى", "رهف", "غدير", "وعد", "عبير", "ندى"))
_TITLE = re.compile(rf"(?<![{_ARABIC}{_MARK_CLASS}.])([دأم])\.\s*(?=[{_ARABIC}][{_MARK_CLASS}]*[{_ARABIC}])")
_PO_BOX = re.compile(rf"(?<![{_ARABIC}])ص\s?\.\s?ب\.?(?![{_ARABIC}{_MARK_CLASS}])")
_ETC = re.compile(rf"(?<![{_ARABIC}{_MARK_CLASS}])[إا]لخ\.?(?![{_ARABIC}{_MARK_CLASS}])")
_BC = re.compile(rf"(?<=\d)\s*ق\s?\.\s?م\.?(?![{_ARABIC}{_MARK_CLASS}])")
_VAT = re.compile(rf"({_letters_with_marks('ضريبة')})\s+VAT\b")
_FIXED = {"24/7": " عَلَى مَدَارِ السَّاعَةِ "}
_FIXED_RE = re.compile(r"(?<![\d/])(" + "|".join(re.escape(k) for k in _FIXED) + r")(?![\d/])")


def _spell_title(match):
    case = _case_before(match.string, match.start())
    name = strip_tashkeel(_WORD.match(match.string[match.end():])[0])
    woman = (name.endswith(MARBUTA) and name not in _MASCULINE_IN_TA) or name in _WOMEN
    return _say(match, _TITLES[match[1]] + (FATHA + MARBUTA if woman else "") + _CASE_MARK[case])


def _spell_po_box(match):
    case = _case_before(match.string, match.start())
    return _say(match, "صُنْدُوق" + _CASE_MARK[case] + " بَرِيدٍ")


_GLUE_PROCLITIC = re.compile(rf"(?<![{_ARABIC}{_MARK_CLASS}])([{''.join(sorted(_PROCLITICS))}][{_MARK_CLASS}]*)\s+(?=[\d$€£])")
_GLUE_AND = re.compile(r"\s*&\s*(?=\S)")


def normalize_text(text):
    """``text`` with every digit, symbol, Latin word and abbreviation written out as
    the fully vocalized Arabic words a speaker says, numbers in the case and gender
    their sentence gives them. Order matters: each rule takes what it can be sure of
    before a more general one sees it."""
    _STATE["case"] = None
    _STATE["arabic"] = re.search(f"[{_ARABIC}]", text) is not None
    text = unicodedata.normalize("NFKC", text).translate(_MARKS_TO_ASCII).translate(_FOREIGN).translate(_DIGITS)
    text = _GLUE_PROCLITIC.sub(r"\1", text)                # وَ 28 -> وَ28: the conjunction joins its number
    text = _GLUE_AND.sub(" وَ", text)                       # أحمد & سارة
    text = _EMAIL.sub(_spell_email, text)
    text = _FIXED_RE.sub(lambda match: _FIXED[match[1]], text)
    text = _USSD.sub(_spell_ussd, text)
    text = _VAT.sub(lambda match: match[1] + " الْقِيمَةِ الْمُضَافَةِ", text)
    text = _DOT_THOUSANDS.sub(lambda match: match[1].replace(".", ""), text)
    text = _IBAN.sub(_spell_iban, text)                   # before codes and phones: SA44 is not a flight code
    text = _ORDER_ID.sub(_spell_order_id, text)
    text = _FORMULA.sub(_spell_formula, text)
    text = _GENERATION.sub(lambda match: f" {_sukun(_ENGLISH_DIGITS[int(match[1])] + ' ' + _LETTER_NAMES[match[2]])} ", text)
    text = _CODE.sub(_spell_code, text)
    text = re.sub(r"(?<=[A-Za-z])-(?=[\dA-Za-z])", " ", text)
    text = _MONEY.sub(_spell_money, text)
    text = _MONEY_CODE.sub(_spell_money_code, text)
    text = _MONEY_WORD.sub(_spell_money_word, text)
    text = _PER_RE.sub(lambda match: _PER[match[1]], text)
    text = _UNIT_RE.sub(_spell_unit, text)
    text = _DEGREES.sub(_spell_degrees, text)
    text = _PERCENT.sub(_spell_percent, text)
    text = _ISO_TIME.sub(_spell_iso_time, text)            # date + time: the hour word joins them
    text = _ISO.sub(_spell_iso, text)                      # dates before phones: 2026-11-17 is not a number run
    text = _YEAR_RANGE.sub(_spell_year_range, text)
    text = _MIN_ILA_YEARS.sub(_spell_min_ila_years, text)
    text = _DAY_RANGE.sub(_spell_day_range, text)
    text = _DAY_MONTH.sub(_spell_day_month, text)
    text = _MONTH_YEAR.sub(_spell_month_year, text)
    text = _YEAR_RE.sub(_spell_year, text)
    text = _BC.sub(" قَبْلَ الْمِيلَادِ ", text)
    text = _MONTH_YEAR_DIGITS.sub(_spell_month_year_digits, text)
    text = _DMY.sub(_spell_dmy, text)
    text = _EXPIRY.sub(_spell_expiry, text)
    text = _DM.sub(_spell_dm, text)
    text = _FRACTION.sub(_spell_fraction, text)
    text = _TIME_RANGE.sub(_spell_time_range, text)
    text = _TIME.sub(_spell_time, text)
    text = _HOUR_RANGE.sub(_spell_hour_range, text)
    text = _BARE_HOUR.sub(_spell_bare_hour, text)
    text = _PHONE.sub(_spell_phone, text)
    text = _PLUS_CODE.sub(lambda match: " بِلَس, " + " ".join(_ONES[int(d)] for d in match[1]) + " ", text)
    text = _SHORT_CODE.sub(_spell_short_code, text)
    text = _ORDER_CONTEXT.sub(_spell_order_digits, text)   # after phones and ids: رقم الهاتف 050... stays grouped
    text = _MINUS.sub(" نَاقِصُ ", text)
    text = _OPERATOR.sub(lambda match: _OPERATORS[match[1] or match[2]], text)
    text = _TITLE.sub(_spell_title, text)
    text = _PO_BOX.sub(_spell_po_box, text)
    text = _ETC.sub(" إِلَى آخِرِهِ ", text)
    text = _NUMBERED.sub(_spell_numbered, text)
    text = _ARTICLE_NUMBER.sub(_spell_article_number, text)
    text = _COUNTED_NOUN.sub(_spell_counted, text)         # a number before its counted noun agrees with it
    text = _NUMBER.sub(_spell_number, text)
    text = _ARTICLE_LATIN.sub(_spell_article_latin, text)
    text = _LATIN_WORD.sub(_spell_latin, text)
    text = text.replace("%", " بِالْمِئَةِ ")
    text = re.sub(r"(?<![\u0621-\u064A\u064B-\u0652])مِنْ(?=\s+ال)", "مِنَ", text)    # مِنَ الْأَوَّلِ
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s", "—", text)
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", text).strip())


# A number's case changes its written form (عِشْرُونَ / عِشْرِينَ); a recogniser writes
# either. Scoring compares words, so the forms of one number count as one word.
_NUMBER_FOLD = {"عشرين": "عشرون", "ثلاثين": "ثلاثون", "اربعين": "اربعون", "خمسين": "خمسون", "ستين": "ستون",
                "سبعين": "سبعون", "ثمانين": "ثمانون", "تسعين": "تسعون", "اثنين": "اثنان", "اثنتين": "اثنتان",
                "اثنتي": "اثنتا", "مئتين": "مئتان", "مئتي": "مئتا", "مئتا": "مئتان", "الفين": "الفان", "الفي": "الفان",
                "مليونين": "مليونان", "مليارين": "ملياران", "ثمانيا": "ثماني", "ثمان": "ثماني",
                # the accusative alif (خَمْسًا, أَلْفًا, دُولَارًا) is said or dropped in a pause: one word either way
                "واحدا": "واحد", "صفرا": "صفر", "ثلاثا": "ثلاث", "اربعا": "اربع", "خمسا": "خمس", "ستا": "ست",
                "سبعا": "سبع", "تسعا": "تسع", "عشرا": "عشر", "الفا": "الف", "مليونا": "مليون", "مليارا": "مليار",
                "دولارا": "دولار", "ريالا": "ريال", "دينارا": "دينار", "درهما": "درهم", "جنيها": "جنيه", "سنتا": "سنت",
                "قرشا": "قرش", "بنسا": "بنس", "فلسا": "فلس"}


def scoring_text(text):
    """``text`` as it is compared with a speech recogniser's transcript: no
    tashkeel, no punctuation, numbers in words, one spelling for the letters
    that writers and recognisers mix up (hamza seats, alif maqsura, ta
    marbuta). Reference and transcript both go through it. This follows the
    recipe of the Open Universal Arabic ASR Leaderboard, which is looser than
    spelling rules on purpose: it must not count a spelling habit as a
    misread word."""
    # Two spellings of one word each, both in use: مائة and مئة; اثنا and اثني (case) and اثنى.
    text = strip_tashkeel(normalize_text(text)).replace("مائ", "مئ").translate(_SCORING).replace("اثني", "اثنا")
    words = re.findall(f"[{_ARABIC}]+|[A-Za-z]+", text)
    words = [w[0] + _NUMBER_FOLD.get(w[1:], w[1:]) if w[:1] == "و" and w[1:] in _NUMBER_FOLD else _NUMBER_FOLD.get(w, w)
             for w in words]
    text = " ".join(words).lower()
    return re.sub(r"(?<!\S)و (?=\S)", "و", text)             # "و 12" and "واثنا عشر": the conjunction joins its word


def _numerals_as_digits(text):
    return re.sub(r"[0-9]+", lambda m: " " + " ".join(_ONES[int(c)] for c in m[0]) + " ", text)


def _latin_as_letter_names(text):
    return re.sub(r"\b[A-Za-z]{1,4}\b", lambda m: " " + " ".join(_LETTER_NAMES.get(c.upper(), c) for c in m[0]) + " ",
                  text)


def transcript_errors(reference, transcript):
    """``(wer, cer, reading)`` of a recogniser ``transcript`` against the
    ``reference`` that was read, both through ``scoring_text``.

    A transcript is ambiguous where the speech was spelled: a recogniser writes
    "130945" for six digits read one by one, and "rb" or "bdf" for spelled Latin
    letters. ``scoring_text`` reads a numeral run as one cardinal number, so a
    right digit string scored as five wrong words (audit 2026-11-21: 57 false
    rejects in corpus v2). Each spelled reading of the transcript is tried and
    the closest one is kept, with its name; the reference is never changed.
    Digits themselves are checked by digit accuracy, not here.
    """
    from jiwer import cer, wer
    ref = scoring_text(reference)
    best = None
    for reading, text in (("plain", transcript), ("digits", _numerals_as_digits(transcript)),
                          ("latin", _latin_as_letter_names(transcript)),
                          ("digits+latin", _latin_as_letter_names(_numerals_as_digits(transcript)))):
        hyp = scoring_text(text) or "<empty>"
        score = (float(wer(ref, hyp)), float(cer(ref, hyp)), reading)
        if best is None or score[0] < best[0]:
            best = score
    return best


# ---------------------------------------------------------------- one word

def _units(word):
    """``[[letter, marks], ...]``: every letter with the set of marks on it."""
    units = []
    for char in word:
        if char in MARKS:
            if units:
                units[-1][1].add(char)
        else:
            units.append([char, set()])
    return units


def _bare(marks):
    """No vowel, no sukun, no shadda: the writer left the letter unmarked."""
    return not (marks & _VOWEL_MARKS) and SUKUN not in marks and SHADDA not in marks


def _repair(units):
    """Spelling conventions that hide or add a sound, undone in place."""
    # مائة is said مئة: the alif is a spelling relic.
    for i in range(len(units) - 2):
        if units[i][0] == "م" and units[i + 1][0] == ALIF and units[i + 2][0] == "ئ":
            del units[i + 1]
            break
    # Tanwin written on a final alif belongs to the letter before it.
    if len(units) > 1 and units[-1][0] == ALIF and FATHATAN in units[-1][1] and not units[-2][1] & (_VOWEL_MARKS - {FATHA}):
        units[-1][1].discard(FATHATAN)
        units[-2][1].discard(FATHA)
        units[-2][1].add(FATHATAN)
    # A fatha put on a final alif maqsura belongs to the letter before it: عَلىَ.
    if len(units) > 1 and units[-1][0] == MAQSURA and units[-1][1] == {FATHA} and _bare(units[-2][1]):
        units[-1][1].clear()
        units[-2][1].add(FATHA)
    skeleton = "".join(letter for letter, _ in units)
    for start in range(3):
        if start and (len(skeleton) <= start or skeleton[start - 1] not in _PROCLITICS):
            break
        rest = skeleton[start:]
        if rest in _HIDDEN_LONG_A:
            at = start + _HIDDEN_LONG_A[rest]
            following = units[at + 1][0] if at + 1 < len(units) else ""
            if following not in (ALIF, MAQSURA) and not units[at][1] & {DAMMA, KASRA}:
                units[at][1].add(DAGGER)
        if rest in _SILENT_LETTER:
            del units[start + _SILENT_LETTER[rest]]
        if rest in _HIDDEN_LONG_A or rest in _SILENT_LETTER:
            return
    # لكن and what is built on it (لكنه, ولكنهم): la:kin.
    for start in range(3):
        if skeleton[start:start + 3] == "لكن" and all(c in _PROCLITICS for c in skeleton[:start]):
            lam, kaf = units[start][1], units[start + 1][1]
            if (KASRA in kaf or _bare(kaf)) and not lam & {DAMMA, KASRA} and SUKUN not in lam:
                lam.add(DAGGER)
            return


def _wasl_after_proclitic(units, i):
    """The alif at ``i`` is a silent hamzat al-wasl behind one or two
    proclitics (وَالْبَيْت, بِاسْمِ, فَاسْتَمَعَ), not a long a (وَاحِد)."""
    if i not in (1, 2) or i + 1 >= len(units) or not set(units[i][1]) <= {KASRA, DAMMA}:
        return False                           # bare, or with the vowel it has when it starts a phrase (وَاِثْنَا)
    for letter, marks in units[:i]:
        if letter not in _PROCLITICS or SHADDA in marks or SUKUN in marks:
            return False
    letter, marks = units[i + 1]
    if letter in (WAW, YA) and FATHA in units[i - 1][1]:
        return False                           # a long a before a glide, as in borrowed words: وَايْ فَايْ
    return SUKUN in marks or KASRA in units[i - 1][1] or (letter == LAM and _bare(marks) and i + 2 < len(units))


def word_phones(word, initial=True, pausal=True):
    """One diacritized word -> ``(phones, elided, article)``.

    ``initial``: the word starts a breath group, so a hamzat al-wasl is spoken.
    ``pausal``: a pause follows. ``elided`` is true when the word starts with a
    silent hamzat al-wasl; ``article`` when its first syllable is the spoken
    definite article, which never takes the stress.
    """
    units = _units(word)
    _repair(units)
    count = len(units)
    out, elided, article, double_next = [], False, False, False

    def close(letter, marks, i):
        """The vowel after the consonant at ``i``, in context or pausal form."""
        short = next((v for m, v in _SHORT.items() if m in marks), None)
        nunation = next((v for m, v in _NUNATION.items() if m in marks), None)
        last = i == count - 1 or (FATHATAN in marks and i == count - 2 and units[-1][0] in (ALIF, MAQSURA) and _bare(units[-1][1]))
        if pausal and last:
            if nunation == "a":
                out.append("aː")
            elif short and len(out) == 3 and out[1] in ("a", "i", "u"):
                out.append(short)              # هُوَ، لَكَ، بِهِ keep their vowel
        elif short or nunation:
            out.append(short or nunation)
            if nunation:
                out.append("n")
        if DAGGER in marks:
            if out[-1] == "a":
                out[-1] = "aː"
            elif out[-1] not in VOWEL_SET:
                out.append("aː")

    for i, (letter, marks) in enumerate(units):
        following = units[i + 1] if i + 1 < count else None
        previous = units[i - 1] if i else None
        before = out[-1] if out else None
        doubled = SHADDA in marks or double_next
        double_next = False
        if letter in (ALIF, WASLA) and (i == 0 or letter == WASLA or _wasl_after_proclitic(units, i)):
            if i or not initial:
                elided = elided or i == 0
                if i and before not in VOWEL_SET:
                    out.append("i" if previous[0] in "بل" else "a")     # the proclitic was left unmarked: والبيت
                continue
            if count == 1:
                out.extend(("ʔ", "a"))
                continue
            vowel = next((v for m, v in _SHORT.items() if m in marks), None)
            if vowel is None:
                if following[0] == LAM and not following[1] & _VOWEL_MARKS - {FATHA} and (
                        FATHA not in following[1] or SHADDA in following[1]):
                    vowel, article = "a", True                         # the article, also in الَّذِي
                else:
                    vowel = "u" if count > 2 and DAMMA in units[2][1] else "i"
            out.extend(("ʔ", vowel))
        elif letter == ALIF:
            if previous and FATHATAN in previous[1]:
                continue
            if i == count - 1 and count > 2 and previous[0] == WAW and before in ("uː", "w"):
                continue                       # the alif after the plural waw: كَتَبُوا
            if before == "a":
                out[-1] = "aː"
            elif before not in VOWEL_SET:
                out.append("aː")
        elif letter == MADDA:
            out.extend(("ʔ", "aː"))
        elif letter == MAQSURA and _bare(marks):
            if previous and FATHATAN in previous[1]:
                continue
            if before in ("a", "i"):
                out[-1] = _LENGTHEN[before]
            elif before is not None and before not in VOWEL_SET and _bare(previous[1]):
                out.append("aː")
        elif letter == MARBUTA:
            if before is not None and before not in VOWEL_SET:
                out.append("a")
            if not _bare(marks) and not (pausal and i == count - 1):
                out.append("t")
                close(letter, marks, i)
        elif letter in (WAW, YA, MAQSURA) and _bare(marks) and DAGGER not in marks:
            glide, short = ("w", "u") if letter == WAW else ("j", "i")
            if before == short:
                out[-1] = _LENGTHEN[short]
            elif i == 0 or before in VOWEL_SET:
                out.append(glide)
                if count == 1 or (i == 0 and letter == WAW and following[0] in LETTERS and following[0] not in (WAW, YA)):
                    out.append("a")            # the conjunction, left unmarked: وكتب
            elif following and following[0] in (ALIF, MAQSURA, MADDA) and not (letter == WAW and i + 1 == count - 1):
                out.append(glide)
            elif not previous[1] & _VOWEL_MARKS and SUKUN not in previous[1]:
                out.append(_LENGTHEN[short])   # the short vowel before it was left out: مصريّين
            else:
                out.append(glide)
        elif letter in (WAW, YA) and SUKUN in marks and SHADDA not in marks and before == ("u" if letter == WAW else "i"):
            out[-1] = _LENGTHEN[before]
        elif (letter == LAM and not marks & _VOWEL_MARKS and SHADDA not in marks and DAGGER not in marks and following
              and SHADDA in following[1]):
            continue                           # the article before a doubled letter, with or without a sukun on it
        elif (letter == LAM and i == 1 and _bare(marks) and units[0][0] in (ALIF, WASLA) and count > 3
              and following[0] in _SUN and _bare(following[1])):
            double_next = True                 # the same, written without marks
        else:
            sound = LETTERS.get(letter if letter != MAQSURA else YA)
            if sound is None:
                continue
            out.append(sound + LONG if doubled else sound)
            close(letter, marks, i)
    return out, elided, article


def stress_levels(phones, article=False):
    """Stress per phone (1 on the vowel of the stressed syllable). A last
    syllable that is superheavy takes it; else a heavy syllable before the
    last; else the third from the end. One-syllable words have none unless
    superheavy, which leaves the particles unstressed."""
    levels = [0] * len(phones)
    nuclei = [i for i, p in enumerate(phones) if p in VOWEL_SET]
    if not nuclei:
        return levels
    weights = []
    for k, at in enumerate(nuclei):
        end = nuclei[k + 1] if k + 1 < len(nuclei) else len(phones)
        slots = sum(2 if p.endswith(LONG) else 1 for p in phones[at + 1:end])
        coda = slots - 1 if k + 1 < len(nuclei) else slots
        long = phones[at].endswith(LONG)
        weights.append(int(long) + max(coda, 0))        # 0 light, 1 heavy, 2 and more superheavy
    last = len(nuclei) - 1
    if weights[last] >= 2:
        chosen = last
    elif last == 0:
        return levels
    elif weights[last - 1] >= 1 or last == 1:
        chosen = last - 1
    else:
        chosen = last - 2
    if article and chosen == 0 and last > 0:
        chosen = 1
    levels[nuclei[chosen]] = 1
    return levels


# ---------------------------------------------------------------- utterance

def _helping_vowel(word):
    """The vowel a word ending in a consonant takes before a silent hamzat al-wasl, where two
    consonants would meet: fatha on مِنْ (مِنَ الْبَيْتِ), damma on the plural pronoun م
    (عَلَيْهِمُ الْ), kasra everywhere else (قُلِ الْحَقَّ, لِينْكِ التَّفْعِيلِ)."""
    bare = strip_tashkeel(word)
    if bare in ("من", "ومن", "فمن"):
        return "a"
    if bare.endswith(("هم", "كم", "تم")) and len(bare) > 2:
        return "u"
    return "i"


def pieces(text, pausal=True):
    """``[(is_punctuation, value), ...]`` and the words that could not be read.
    A text piece's value is a list of words, each a list of ``(phone, stress)``."""
    items = [(m.lastgroup, m[0]) for m in _TOKEN.finditer(normalize_text(text))]
    result, unknown, run, initial = [], [], [], True
    previous_word = ""

    def flush():
        if run:
            result.append((False, [list(zip(phones, stress_levels(phones, article))) for phones, article in run]))
            run.clear()

    for index, (kind, value) in enumerate(items):
        if kind == "other":
            unknown.append(value)
        elif kind == "mark":
            flush()
            result.append((True, value))
            initial = initial or value in PAUSES
        else:
            after = next((v for k, v in items[index + 1:] if k != "other"), None)
            before_pause = after is None or after in PAUSES or (after in PUNCTUATION and all(
                v in PUNCTUATION for k, v in items[index + 1:] if k != "other") )
            phones, elided, article = word_phones(value, initial, pausal and before_pause)
            if not phones:
                continue
            if elided and run and run[-1][0][-1] in _SHORTEN:
                run[-1][0][-1] = _SHORTEN[run[-1][0][-1]]       # فِي الْبَيْت: fi lbayt
            elif elided and run and run[-1][0][-1] not in VOWEL_SET:
                run[-1][0].append(_helping_vowel(previous_word))  # أَيْ الصِّفَاتِ: ʔayi ssifaat
            run.append((phones, article))
            previous_word = value
            initial = False
    flush()
    return result, unknown


def tokenize(pieces, unknown=()):
    """Build the token sequence from ``(is_punctuation, value)`` pieces."""
    symbols, stress = [BOS], [0]
    for punctuation, value in pieces:
        if punctuation:
            if symbols[-1] != value:  # collapse repeats such as "!!"
                symbols.append(value)
                stress.append(0)
            continue
        for word in value:
            if symbols[-1] in PHONE_SET:
                symbols.append(SP)
                stress.append(0)
            for phone, level in word:
                symbols.append(phone)
                stress.append(level)
    symbols.append(EOS)
    stress.append(0)
    if not any(s in PHONE_SET for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(stress), tuple(unknown))


def phonemize(text, pausal=True):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    return tokenize(*pieces(text, pausal))


def is_phone(token_ids):
    """Boolean list/tensor helper: tokens that must be realised as audio."""
    return [int(i) in PHONE_IDS for i in token_ids]
