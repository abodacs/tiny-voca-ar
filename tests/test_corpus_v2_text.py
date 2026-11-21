"""Regression tests for the corpus v2 text faults found by the 2026-11-21 audit
(scripts/audit_corpus_v2.py). Each test failed on the code as it was."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diacritize import mark_conflicts, mark_ratio, normalize_marks, transfer_marks  # noqa: E402


class NormalizeMarks(unittest.TestCase):
    def test_vowel_on_bare_alif_keeps_the_alif(self):
        # was: "اِشَادَ" -> "ًِشَادَ" (alif deleted, a stray tanween added)
        for word in ("اِشَادَ", "اُكْتُبْ", "اَعْلَنَتْ", "وَالَّتِي", "ثَلَاثُونَ", "لَا"):
            self.assertEqual(normalize_marks(word), word)

    def test_tanween_written_on_the_alif_moves_to_the_letter(self):
        # "مرحباً" and "مرحبًا" are one pronunciation; keep the alif, swap the order
        self.assertEqual(normalize_marks("مَرْحَباً"), "مَرْحَبًا")
        self.assertEqual(normalize_marks("قَلِيلاً"), "قَلِيلًا")


class TransferMarks(unittest.TestCase):
    def test_punctuation_of_the_source_survives(self):
        # CATT returned the question without its ؟ (prose2-question-000)
        source = "متى تبدأ عروض الافلام؟"
        catt = "مَتَى تَبْدَأُ عُرُوضُ الْأَفْلَامِ"
        self.assertEqual(transfer_marks(source, catt), "مَتَى تَبْدَأُ عُرُوضُ الأَفْلَامِ؟")  # article sukun dropped by convention

    def test_restored_hamza_seat_is_kept(self):
        self.assertEqual(transfer_marks("اعلنت الوزارة.", "أَعْلَنَتِ الْوِزَارَةُ"), "أَعْلَنَتِ الوِزَارَةُ.")

    def test_lost_or_changed_letter_is_refused(self):
        self.assertIsNone(transfer_marks("اعلنت", "عَلَنَتْ"))          # letter lost
        self.assertIsNone(transfer_marks("التراث", "التِّرَاتُ"))        # ث -> ت swapped
        self.assertIsNone(transfer_marks("ثلاثون", "ثَلْثُونَ"))

    def test_source_marks_are_never_replaced(self):
        # round 2: CATT overwrote Shawqi's vocative fatha; a contradiction is now refused, not hidden
        self.assertIsNone(transfer_marks("قاهرَ العصر", "قَاهِرُ العَصْرِ"))
        self.assertEqual(mark_conflicts("قاهرَ العصر", "قَاهِرُ العَصْرِ"), ["قاهرَ"])
        self.assertIsNone(transfer_marks("يشرّب", "يَشْرَبُ"))            # source shadda the voter lacks
        self.assertEqual(transfer_marks("قاهرَ العصر", "قَاهِرَ العَصْرِ"), "قَاهِرَ العَصْرِ")

    def test_source_mark_fills_a_gap(self):
        self.assertEqual(transfer_marks("سُبل", "سبُلِ"), "سُبُلِ")

    def test_tanween_on_alif_is_one_tanween(self):
        self.assertEqual(transfer_marks("حقاً", "حَقًّا"), "حَقًّا")

    def test_source_hamza_seat_is_never_lost(self):
        self.assertEqual(transfer_marks("إلى البيت", "اِلَى البَيْتِ"), "إِلَى البَيْتِ")

    def test_ocr_double_vowel_is_ignored(self):
        self.assertEqual(transfer_marks("قواهَُ", "قُوَاهُ"), "قُوَاهُ")

    def test_mark_ratio(self):
        self.assertGreaterEqual(mark_ratio("سَيُعَادُ إِلَيْكَ المَبْلَغُ"), 0.5)
        self.assertLess(mark_ratio("فإن أحسن ما في الإنسان ضميره"), 0.5)


class DigitAccuracy(unittest.TestCase):
    """v2 references spell the digits; the gate read only numerals from the
    reference, found none, returned None, and never rejected a clip."""

    def test_spelled_reference_is_scored(self):
        from run_evals import digit_accuracy
        text = "رَقْمُ التَّحَقُّقِ هُوَ وَاحِد ثَلَاثَة صِفْر تِسْعَة أَرْبَعَة خَمْسَة"
        right = digit_accuracy(text, "رقم التحقق هو 130945")
        self.assertEqual((right["expected"], right["accuracy"]), (6, 1.0))
        wrong = digit_accuracy(text, "رقم التحقق هو 13945")
        self.assertLess(wrong["accuracy"], 1.0)

    def test_numeral_reference_unchanged(self):
        from run_evals import digit_accuracy
        self.assertEqual(digit_accuracy("اتصل على 0501234567", "اتصل على صفر خمسة صفر 1234567")["accuracy"], 1.0)


class HamzaVowel(unittest.TestCase):
    def test_bare_hamza_below_gets_its_kasra_in_the_label(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from text_contract import explicit_hamza_vowel, lint
        from tiny_voca.text import phonemize
        def phones(t):
            return [s for s in phonemize(t).symbols if not s.startswith("<")]
        self.assertEqual(phones("إنْ"), ["ʔ", "n"])                       # the fault: no vowel
        self.assertEqual(phones(explicit_hamza_vowel("إنْ")), ["ʔ", "i", "n"])
        self.assertEqual(explicit_hamza_vowel("وَإلَى إِلَى"), "وَإِلَى إِلَى")
        self.assertIn("hamza_vowel_missing", lint("أنْ يَكْتُبَ", "prose"))
        self.assertEqual(lint(explicit_hamza_vowel("إنْ كَانَ"), "prose"), [])


class FinalVowel(unittest.TestCase):
    def test_unmarked_pronoun_kaf_mid_sentence_is_unreadable(self):
        from text_contract import lint, unmarked_finals
        self.assertEqual(unmarked_finals("يُمْكِنُك إِلْغَاؤُهُ فِي أَيِّ وَقْتٍ"), ["يُمْكِنُك"])
        self.assertIn("final_vowel_missing", lint("سَأَلْتُك فَأَجَبْتَ سَرِيعًا", "classical"))
        self.assertEqual(unmarked_finals("يُمْكِنُكَ إِلْغَاؤُهُ فِي أَيِّ وَقْتٍ"), [])     # marked: fine
        self.assertEqual(unmarked_finals("شَكَرْتُك، ثُمَّ ذَهَبْتُ"), [])                   # pause: sukun is right
        self.assertEqual(unmarked_finals("رَقْمُهُ خَمْسَة سِتَّة وَاحِد صِفْر"), [])        # spelled digits are pausal

    def test_isolated_exam_letter(self):
        from text_contract import lint
        self.assertIn("isolated_letter", lint("س عِشْرُونَ: اُكْتُبِ الْجَوَابَ.", "course"))


if __name__ == "__main__":
    unittest.main()
