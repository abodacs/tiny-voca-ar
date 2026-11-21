"""The fixed listening and scoring set: what every teacher and every checkpoint is asked to read.

Ten kinds of text, because a voice fails differently on each: a short reply
has no room to hide a bad start or ending; a medium sentence shows ordinary
rhythm; a long text of several sentences shows whether the voice holds up and
how sentences are joined; numbers go through the number reader (dates, clock
times, money, per cent) before they reach the voice; phone numbers are read
digit by digit in groups and never as a quantity; dates are read as ordinals
with month names and years in words, an impossible date as plain numbers;
order ids name their Latin letters in Arabic and read their digits one by one
with no character skipped; a question needs its own melody; the "arabic"
sentences are dense with what is hard in Arabic (the emphatics, the throat
sounds, qaf against kaf, doubling, the article before sun and moon letters,
tanwin); "code_switch" puts words in Latin letters inside Arabic sentences,
the last one a word the lexicon does not know, which must be skipped and
reported, never guessed. None of these sentences may ever be put in the
training text.

Minimal pairs have their own sets in ``tiny_voca.harakat``: ``GROUPS`` (the
same letters, other marks) and ``SOUND_GROUPS`` (one consonant or one length).
"""

import re

CASES = (
    ("short", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ."),
    ("short", "شُكْرًا لَكَ، إِلَى اللِّقَاءِ."),
    ("short", "نَعَمْ، هَذَا صَحِيحٌ."),
    ("medium", "يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ."),
    ("medium", "وَصَلَتِ الطَّائِرَةُ فِي مَوْعِدِهَا، وَكَانَ الْمُسَافِرُونَ سُعَدَاءَ بِالْعَوْدَةِ إِلَى بُيُوتِهِمْ."),
    ("medium", "أَرْسَلْتُ إِلَيْكَ الْمِلَفَّ قَبْلَ سَاعَةٍ، فَأَخْبِرْنِي إِنْ لَمْ يَصِلْ."),
    ("long", "قَبْلَ أَنْ نَبْدَأَ الْمُرَاجَعَةَ، دَعُونِي أُلَخِّصْ أَهَمَّ مَا جَاءَ فِي اجْتِمَاعِ الْأَمْسِ. "
             "اِتَّفَقَ الْفَرِيقُ عَلَى تَأْجِيلِ الْإِصْدَارِ أُسْبُوعًا وَاحِدًا، لِأَنَّ نَمُوذَجَ الْكَلَامِ الْجَدِيدَ مَا زَالَ يَحْتَاجُ إِلَى اخْتِبَارَاتٍ أَكْثَرَ "
             "عَلَى الْأَجْهِزَةِ الْبَطِيئَةِ. بَعْدَ ذَلِكَ، سَنَجْمَعُ آرَاءَ الْمُسْتَخْدِمِينَ الْأَوَائِلِ، وَنُقَرِّرُ أَيَّ الْمَزَايَا تَبْقَى فِي النُّسْخَةِ النِّهَائِيَّةِ."),
    ("long", "تَقَعُ الْمَكْتَبَةُ الْجَدِيدَةُ فِي وَسَطِ الْمَدِينَةِ، قُرْبَ الْحَدِيقَةِ الْعَامَّةِ. "
             "تَفْتَحُ أَبْوَابَهَا كُلَّ يَوْمٍ مِنَ الصَّبَاحِ حَتَّى الْمَسَاءِ، وَتُقَدِّمُ لِزُوَّارِهَا آلَافَ الْكُتُبِ فِي الْعُلُومِ وَالْآدَابِ. "
             "وَفِي نِهَايَةِ كُلِّ أُسْبُوعٍ، تُنَظِّمُ لِقَاءً مَفْتُوحًا مَعَ أَحَدِ الْكُتَّابِ."),
    ("long", "بَدَأَ الْمَشْرُوعُ قَبْلَ ثَلَاثِ سَنَوَاتٍ بِفَرِيقٍ صَغِيرٍ مِنَ الْمُهَنْدِسِينَ. "
             "فِي الْبِدَايَةِ، وَاجَهَ الْفَرِيقُ صُعُوبَاتٍ كَثِيرَةً، لَكِنَّهُ لَمْ يَتَوَقَّفْ عَنِ الْعَمَلِ. "
             "وَالْيَوْمَ، يَسْتَخْدِمُ الْمَلَايِينُ مِنَ النَّاسِ مَا صَنَعُوهُ فِي حَيَاتِهِمُ الْيَوْمِيَّةِ."),
    ("numbers", "مَوْعِدُكَ يَوْمَ 14 مَارِسَ السَّاعَةَ 3:45 مَسَاءً، وَالتَّكْلِفَةُ الْإِجْمَالِيَّةُ $1,280.50 شَامِلَةً ضَرِيبَةً نِسْبَتُهَا 19%."),
    ("numbers", "فِي الْمَدْرَسَةِ 350 طَالِبًا وَ 28 مُعَلِّمًا."),
    ("numbers", "اِرْتَفَعَتِ الْأَسْعَارُ بِنِسْبَةِ 7.5% هَذَا الْعَامَ."),
    ("phone", "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ."),
    ("phone", "لِلتَّوَاصُلِ مِنْ خَارِجِ الْبِلَادِ اِتَّصِلْ عَلَى +966 50 123 4567."),
    ("phone", "خِدْمَةُ الْعُمَلَاءِ عَلَى الرَّقْمِ (050) 123-4567 طَوَالَ الْأُسْبُوعِ."),
    ("phone", "لِحَجْزِ الطَّاوِلَاتِ اِتَّصِلُوا بِرَقْمِ 050-123-4567 مُسَاءً."),
    ("phone", "فِي حَالَةِ الطَّوَارِئِ اِتَّصِلْ فَوْرًا بِالرَّقْمِ الْمُوَحَّدِ 911."),
    ("date", "يُنْطَلَقُ الْمُؤْتَمَرُ يَوْمَ 17/11/2026 فِي الرِّيَاضِ."),
    ("date", "تَبْدَأ الْوَرَشَاتُ فِي 2026-11-17 وَتَنْتَهِي بَعْدَ أُسْبُوعٍ."),
    ("date", "غَادَرَتِ الشُّحْنَةُ الْمَخْزَنَ يَوْمَ 17 نُوفَمْبِر 2026 صَبَاحًا."),
    ("date", "فِي نُوفَمْبِر 2025 اِنْتَهَتْ أَعْمَالُ التَّوْسِعَةِ."),
    ("date", "تَقَدَّمَتِ الشَّرِكَةُ بِطَلَبِ التَّرْخِيصِ فِي شَهْرِ مَارِسَ 2027."),
    ("date", "كَانَ عَامُ 2026 عَامًا صَعْبًا عَلَى السُّوقِ."),
    ("date", "يَسْتَمِرُّ الْمَهْرَجَانُ مِنْ 17 إِلَى 19 نُوفَمْبِر 2026 فِي جِدَّةَ."),
    ("date", "طُبِعَ التَّارِيخُ الْخَاطِئُ 31/02/2026 عَلَى الْبَطَاقَةِ بِالْخَطَأِ."),
    ("order_id", "رَقْمُ طَلَبِكَ هُوَ 70231 وَسَيَصِلُ خِلَالَ يَوْمَيْنِ."),
    ("order_id", "الْفَاتُورَةُ AB-4821 صَادِرَةٌ بِاسْمِكَ مُنْذُ أُسْبُوعٍ."),
    ("order_id", "شُحْنَتُكَ الْجَدِيدَةُ ORD-4821-CD فِي الطَّرِيقِ الْآنَ."),
    ("order_id", "تَابِعْ طَلَبَكَ بِالرَّمْزِ #70231 عَلَى الْمَوْقِعِ."),
    ("order_id", "الطَّلَبُ No. 4821 جَاهِزٌ لِلِاسْتِلَامِ مِنَ الْمَخْزَنِ."),
    ("question", "هَلْ تُرِيدُ أَنْ أَحْجِزَ طَاوِلَةً لِثَمَانِيَةِ أَشْخَاصٍ، أَمْ أَنْتَظِرُ حَتَّى تَسْأَلَ أَصْدِقَاءَكَ؟"),
    ("question", "مَتَى تَصِلُ الطَّائِرَةُ الْقَادِمَةُ مِنَ الْقَاهِرَةِ؟"),
    ("question", "لِمَاذَا لَمْ تُخْبِرْنِي بِذَلِكَ مِنْ قَبْلُ؟"),
    ("arabic", "طَلَبَ الضَّابِطُ مِنَ الصَّيَّادِ أَنْ يُظْهِرَ بِطَاقَتَهُ."),
    ("arabic", "عَادَ الْحَاجُّ مِنْ رِحْلَتِهِ إِلَى مَكَّةَ مَعَ أَهْلِهِ وَأَحْبَابِهِ."),
    ("arabic", "قَرَأَ الْقَاضِي الْقَرَارَ، ثُمَّ كَتَبَ كَلِمَةً قَصِيرَةً."),
    ("arabic", "الشَّمْسُ وَالْقَمَرُ وَالنُّجُومُ وَالْأَرْضُ آيَاتٌ لِلنَّاظِرِينَ."),
    ("arabic", "رَأَيْتُ رَجُلًا كَرِيمًا يَحْمِلُ كِتَابًا قَدِيمًا."),
    ("arabic", "غَرَّدَ الطَّائِرُ فَوْقَ غُصْنِ الشَّجَرَةِ الْخَضْرَاءِ."),
    ("code_switch", "أَرْسِلْ لِي الْمِلَفَّ عَلَى WhatsApp قَبْلَ الِاجْتِمَاعِ."),
    ("code_switch", "اِبْحَثْ عَنِ الْعُنْوَانِ فِي Google، ثُمَّ أَرْسِلِ الرَّابِطَ عَبْرَ email."),
    ("code_switch", "سَنَعْقِدُ اللِّقَاءَ عَلَى Zoom يَوْمَ الْخَمِيسِ."),
    ("code_switch", "اِشْتَرَيْتُ جِهَازًا جَدِيدًا مِنْ شَرِكَةِ Xiaomi."),
)
KINDS = ("short", "medium", "long", "numbers", "phone", "date", "order_id", "question", "arabic", "code_switch")


def cases():
    """``[{"id", "kind", "text"}, ...]`` in a fixed order with stable ids."""
    counts, rows = {}, []
    for kind, text in CASES:
        counts[kind] = counts.get(kind, 0) + 1
        rows.append({"id": f"{kind}-{counts[kind]}", "kind": kind, "text": text})
    return rows


# Leak check (docs/plan-round3.md, lesson L4). A 4.5M model can memorize its training text, so an
# eval sentence must not reach training whole, inside a longer row, or as a long shared run of words.
LEAK_RUN_WORDS = 8


def _runs(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _run_words(scoring_text, text):
    # Numerals are left out of the shared-run check: templates share "+966 50" by design, and
    # read as digit words that prefix alone is 7 words. Exact and contained still see the digits.
    return scoring_text(re.sub(r"[0-9٠-٩+]+", " ", text)).split()


class LeakFinder:
    """``finder(text)`` -> ``[(check, case), ...]``: one entry per eval sentence that ``text`` leaks,
    the strictest check that fires ("exact", "contained" or "shared_run"), all after ``scoring_text``.
    The shared-run check ignores numerals (see ``_run_words``)."""

    def __init__(self, eval_cases=None, n=LEAK_RUN_WORDS):
        from .text import scoring_text
        self.scoring_text, self.n, self.evals = scoring_text, n, []
        for case in cases() if eval_cases is None else eval_cases:
            words = scoring_text(case["text"]).split()
            if words:
                self.evals.append((case, " ".join(words), _runs(_run_words(scoring_text, case["text"]), n)))

    def __call__(self, text):
        words = self.scoring_text(text).split()
        joined, runs, found = " ".join(words), _runs(_run_words(self.scoring_text, text), self.n), []
        for case, eval_joined, eval_runs in self.evals:
            if joined == eval_joined:
                found.append(("exact", case))
            elif f" {eval_joined} " in f" {joined} ":
                found.append(("contained", case))
            elif runs & eval_runs:
                found.append(("shared_run", case))
        return found
