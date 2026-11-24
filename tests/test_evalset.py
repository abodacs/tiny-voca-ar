"""The eval set must itself be right: a wrong reference would blame the voice for our mistake."""

import unittest

from tiny_voca import harakat
from tiny_voca.evalset import CASES, KINDS, cases
from tiny_voca.infer import finished, sentences
from tiny_voca.text import LEXICON, PHONE_SET, needs_tashkeel, normalize_text, phonemize, scoring_text


class EvalSetTests(unittest.TestCase):
    def test_every_kind_is_there_with_stable_ids(self):
        rows = cases()
        self.assertEqual([row["id"] for row in rows[:4]], ["short-1", "short-2", "short-3", "medium-1"])
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(len({row["text"] for row in rows}), len(rows))
        counts = {kind: sum(1 for row in rows if row["kind"] == kind) for kind in KINDS}
        self.assertEqual(set(kind for kind, _ in CASES), set(KINDS))
        self.assertTrue(all(count >= 3 for count in counts.values()), counts)

    def test_every_case_is_diacritized_and_readable(self):
        for row in cases():
            self.assertFalse(needs_tashkeel(row["text"]), row["id"])
            for sentence in sentences(finished(row["text"])):
                result = phonemize(sentence)
                self.assertLessEqual(len(result), 512, row["id"])                  # one call of the model
                if row["kind"] != "code_switch":
                    self.assertEqual(result.unknown, (), row["id"])

    def test_each_kind_is_what_it_says(self):
        by_kind = {kind: [row["text"] for row in cases() if row["kind"] == kind] for kind in KINDS}
        self.assertTrue(all(len(scoring_text(text).split()) <= 6 for text in by_kind["short"]))
        self.assertTrue(all(8 <= len(scoring_text(text).split()) <= 20 for text in by_kind["medium"]))
        self.assertTrue(all(len(sentences(text)) >= 3 for text in by_kind["long"]))
        self.assertTrue(all(any(char.isdigit() for char in text) for text in by_kind["numbers"]))
        self.assertTrue(all(not any(char.isdigit() for char in normalize_text(text)) for text in by_kind["numbers"]))
        for kind in ("phone", "date", "order_id"):                      # structured numbers, read by their own rules
            self.assertTrue(all(any(char.isdigit() for char in text) for text in by_kind[kind]), kind)
            self.assertTrue(all(not any(char.isdigit() for char in normalize_text(text)) for text in by_kind[kind]), kind)
        digit_words = ("صِفْر", "وَاحِد", "اِثْنَان", "ثَلَاثَة", "أَرْبَعَة", "خَمْسَة", "سِتَّة", "سَبْعَة", "ثَمَانِيَة", "تِسْعَة")
        self.assertTrue(all(any(word in normalize_text(text) for word in digit_words) for text in by_kind["phone"]))
        self.assertTrue(all("أَلْف" in normalize_text(text) for text in by_kind["date"] if "31/02" not in text))
        self.assertTrue(all("رَقْم" in text or any("A" <= char <= "Z" for char in text) or "#" in text or "No" in text
                            for text in by_kind["order_id"]))
        self.assertTrue(all(text.endswith("؟") for text in by_kind["question"]))
        self.assertTrue(all(any("a" <= char.lower() <= "z" for char in text) for text in by_kind["code_switch"]))
        sounds = {symbol for text in by_kind["arabic"] for symbol in phonemize(text).symbols if symbol in PHONE_SET}
        for hard in ("sˤ", "dˤ", "tˤ", "ðˤ", "ʕ", "ħ", "q", "x", "ɣ", "ʔ", "h", "k"):
            self.assertTrue(hard in sounds or hard + "ː" in sounds, hard)
        self.assertTrue(any(symbol.endswith("ː") and symbol[0] not in "aiu" for symbol in sounds))     # a doubled consonant

    def test_numbers_are_read_as_an_arabic_speaker_reads_them(self):
        said = normalize_text(next(row["text"] for row in cases() if row["id"] == "numbers-1"))
        # v4: numbers carry the case their sentence gives them; a time alone is an adverb (accusative),
        # an amount alone a nominative; £ is the pound sterling.
        for part in ("الرَّابِعَ عَشَرَ مِنْ مَارِسَ", "السَّاعَةَ الثَّالِثَةَ وَخَمْسًا وَأَرْبَعِينَ دَقِيقَةً مَسَاءً",
                     "أَلْفٌ وَمِئَتَانِ وَثَمَانُونَ دُولَارًا وَخَمْسُونَ سِنْتًا", "تِسْعَةَ عَشَرَ بِالْمِئَةِ"):
            self.assertIn(part, said)
        for text, expected in (
                               ("3:45", "الثَّالِثَةَ وَخَمْسًا وَأَرْبَعِينَ دَقِيقَةً"),
                               ("9:30", "التَّاسِعَةَ وَالنِّصْفَ"),
                               ("12:00", "الثَّانِيَةَ عَشْرَةَ"),
                               ("15:15", "الثَّالِثَةَ وَالرُّبْعَ عَصْرًا"),
                               ("0:05", "الثَّانِيَةَ عَشْرَةَ وَخَمْسَ دَقَائِقَ لَيْلًا"),
                               ("7:01", "السَّابِعَةَ وَدَقِيقَةً وَاحِدَةً"),
                               ("7:02", "السَّابِعَةَ وَدَقِيقَتَيْنِ"),
                               ("8:11", "الثَّامِنَةَ وَإِحْدَى عَشْرَةَ دَقِيقَةً"),
                               ("6:22", "السَّادِسَةَ وَاِثْنَتَيْنِ وَعِشْرِينَ دَقِيقَةً"),
                               ("6:58", "السَّادِسَةَ وَثَمَانِيًا وَخَمْسِينَ دَقِيقَةً"),
                               ("$5", "خَمْسَةُ دُولَارَاتٍ"),
                               ("$1", "دُولَارٌ وَاحِدٌ"),
                               ("$2", "دُولَارَانِ"),
                               ("$11", "أَحَدَ عَشَرَ دُولَارًا"),
                               ("$103", "مِئَةٌ وَثَلَاثَةُ دُولَارَاتٍ"),
                               ("$0.05", "خَمْسَةُ سِنْتَاتٍ"),
                               ("£3.25", "ثَلَاثَةُ جُنَيْهَاتٍ إِسْتِرْلِينِيَّةٍ وَخَمْسَةٌ وَعِشْرُونَ بِنْسًا"),
                               ("7.5%", "سَبْعَةٌ فَاصِلَةُ خَمْسَةٍ بِالْمِئَةِ")):
            self.assertEqual(normalize_text(text), expected, text)
        self.assertEqual(normalize_text("قَالَ: 5"), "قَالَ: خَمْسَةٌ")                  # a colon after a word is no clock

    def test_latin_words(self):
        self.assertEqual(normalize_text("WhatsApp"), LEXICON["whatsapp"] + "ْ")          # v4: the pause sukun is written
        known = phonemize("أَرْسِلْهُ عَلَى WhatsApp الْآنَ.")
        self.assertEqual(known.unknown, ())
        self.assertIn("w a t s aː b", " ".join(known.symbols))
        unknown = phonemize("مِنْ شَرِكَةِ Xiaomi.")
        self.assertEqual(unknown.unknown, ("Xiaomi",))                                 # skipped and reported, never guessed
        self.assertNotIn("<unk>", unknown.symbols)
        for word, spelling in LEXICON.items():
            self.assertEqual(word, word.lower())
            self.assertFalse(needs_tashkeel(spelling), word)
            self.assertEqual(phonemize(spelling).unknown, (), word)
        self.assertEqual(" ".join(phonemize("وَايْ فَايْ", pausal=False).symbols[1:-1]), "w aː j <sp> f aː j")

    def test_sound_pairs(self):
        rows = harakat.cases(groups=harakat.SOUND_GROUPS, prefix="s")
        self.assertEqual(rows[0]["id"], "s00-0")
        undecidable = [row["word"] for row in rows
                       if all(harakat.labels_of(rival) == harakat.labels_of(row["text"]) for rival in row["rivals"])]
        self.assertEqual(undecidable, ["ذَلَّ", "ظَلَّ"])                               # the recogniser merges these two
        for group in harakat.SOUND_GROUPS:
            said = [tuple(phonemize(harakat.CARRIER.format(word)).symbols) for word in group]
            self.assertEqual(len(set(said)), len(group), group)


if __name__ == "__main__":
    unittest.main()
