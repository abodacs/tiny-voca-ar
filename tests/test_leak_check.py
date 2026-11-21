"""Eval-set leak checks (docs/plan-round3.md, lesson L4)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from leak_check import leaks  # noqa: E402

EVAL = [{"id": "e-1", "text": "ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ صَبَاحًا مَعَ أَخِيهِ الصَّغِيرِ."}]


def row(text, rid="r"):
    return {"id": rid, "text": text}


class LeakCheck(unittest.TestCase):
    def check_of(self, text, n=8):
        hits = leaks([row(text)], EVAL, n=n)
        return hits[0]["check"] if hits else None

    def test_exact_match_ignores_tashkeel_and_punctuation(self):
        self.assertEqual(self.check_of("ذهب الولد إلى المدرسة صباحا مع أخيه الصغير"), "exact")

    def test_eval_sentence_inside_a_longer_row(self):
        self.assertEqual(self.check_of("قَالَتِ الْأُمُّ: ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ صَبَاحًا مَعَ أَخِيهِ الصَّغِيرِ."),
                         "contained")

    def test_shared_run_of_words(self):
        self.assertEqual(self.check_of("ذهب الولد إلى المدرسة صباحا مع أخيه الكبير", n=6), "shared_run")
        self.assertIsNone(self.check_of("ذهب الولد إلى المدرسة صباحا مع أخيه الكبير", n=8))

    def test_contained_needs_whole_words(self):
        # "الصغيرة" holds "الصغير" as letters, not as a word: no containment.
        self.assertIsNone(self.check_of("ذهب الولد إلى المدرسة صباحا مع أخيه الصغيرة", n=20))

    def test_shared_run_ignores_numerals(self):
        # tpl-00037 vs phone-2: only "+966 50" (7 digit words) plus "اتصل على" are shared.
        hits = leaks([row("لِلْحَجْزِ اِتَّصِلْ عَلَى +966 50 990 3216 مِنَ السَّبْتِ إِلَى الْخَمِيسِ.")])
        self.assertEqual(hits, [])

    def test_real_leak_in_corpus_v1_is_found(self):
        hits = leaks([row("نَعَمْ، هَذَا صَحِيحٌ تَمَامًا.", "written_v1-0005")])
        self.assertEqual([(h["check"], h["eval_id"]) for h in hits], [("contained", "short-3")])

    def test_unrelated_row_is_clean(self):
        self.assertIsNone(self.check_of("السَّمَاءُ صَافِيَةٌ الْيَوْمَ."))

    def test_real_eval_set_loads(self):
        self.assertEqual(leaks([row("السَّمَاءُ صَافِيَةٌ الْيَوْمَ.")]), [])


if __name__ == "__main__":
    unittest.main()
