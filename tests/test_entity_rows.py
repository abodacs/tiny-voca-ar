"""Round-3 entity rows: the dual-ASR keyword rule and the row checks."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from entity_rows import check_row, heard, missed_keywords, read_rows  # noqa: E402


class KeywordRule(unittest.TestCase):
    def test_missed_only_when_neither_recogniser_hears_it(self):
        keywords = "خَمْسَةٌ بِالْمِئَةِ|5%;التَّوْفِيرِ"
        whisper = "نسبة الفائدة على حساب التوفير 5% في السنة"
        cohere = "نسبة الفائدة على حساب التوفيق خمسة بالمئة"
        self.assertEqual(missed_keywords(keywords, [whisper, cohere]), [])
        self.assertEqual(missed_keywords(keywords, ["نسبة الفائدة ستة بالمئة", "حساب"]),
                         ["خَمْسَةٌ بِالْمِئَةِ", "التَّوْفِيرِ"])

    def test_one_recogniser_is_enough(self):
        self.assertEqual(missed_keywords("أَيْ تِي إِمْ|atm", ["من أي جهاز ATM قريب", ""]), [])

    def test_whole_words_only(self):
        self.assertFalse(heard(["زُوم"], "زوما"))

    def test_keyword_joined_to_a_proclitic(self):
        self.assertTrue(heard(["خَمْسٍ وَأَرْبَعِينَ"], "عند السابعة وخمس وأربعين دقيقة"))

    def test_phone_digits_written_as_one_numeral(self):
        self.assertTrue(heard(["وَاحِدْ اِثْنَانْ ثَلَاثَةْ"], "اتصل على 0501234567"))


class Files(unittest.TestCase):
    def test_every_row_passes_its_checks(self):
        paths = sorted((ROOT / "data/text/written_r3").glob("*.tsv")) + [ROOT / "data/text/written_r3_hold/entities_hard.tsv"]
        rows = [row for path in paths for row in read_rows(path)]
        self.assertGreaterEqual(len(rows), 180)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual({row["id"]: check_row(row) for row in rows if check_row(row)}, {})


if __name__ == "__main__":
    unittest.main()


class FrontEnd(unittest.TestCase):
    def test_every_entity_row_reads_with_its_gold_phonemes(self):
        from entity_rows import frontend_status
        paths = sorted((ROOT / "data/text/written_r3").glob("*.tsv")) + [ROOT / "data/text/written_r3_hold/entities_hard.tsv"]
        bad = {row["id"]: said for path in paths for row in read_rows(path)
               for status, said in [frontend_status(row)] if status != "ok"}
        self.assertEqual(bad, {})
