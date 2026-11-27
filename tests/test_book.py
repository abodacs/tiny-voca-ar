"""Book text pipeline (src/tiny_voca/book.py, docs/plan-book-reading.md). Made-up text only: no book is quoted."""

import unittest

from tiny_voca.book import (book_sentences, clean_page, layer_line, mark_issues, noise_line, paragraphs,
                            quoted_names, reading_text, repair_layer, repeated_lines, units, unmatched_words,
                            vote_marks)


def span(text, left, right):
    return {"text": text, "bbox": (left, 0, right, 10)}


def by_full_stop(text):
    return [part.strip() + "." for part in text.split(".") if part.strip()]


class RepairLayer(unittest.TestCase):
    def test_mark_after_space_joins_its_letter(self):
        self.assertEqual(repair_layer("الْمُعَل ِّمَةُ"), "الْمُعَلِّمَةُ")

    def test_marks_and_punctuation_at_line_start_go_to_line_end(self):
        self.assertEqual(repair_layer(":ِأَقْرَأُ الْمِثَال"), "أَقْرَأُ الْمِثَالِ:")

    def test_lam_alef_ligature(self):
        self.assertEqual(repair_layer("الوحدة األولى"), "الوحدة الأولى")
        self.assertEqual(repair_layer("الأَْدَوَاتُ"), "الْأَدَوَاتُ")
        self.assertEqual(repair_layer("مُنْذُ آلاَ فِ السِّنِينَ"), "مُنْذُ آلاَفِ السِّنِينَ")

    def test_word_la_is_not_joined(self):
        self.assertEqual(repair_layer("لاَ تَذْهَبْ"), "لاَ تَذْهَبْ")

    def test_guillemets_and_space_before_punctuation(self):
        self.assertEqual(repair_layer("»هَيَّا« ، قَالَ ."), "«هَيَّا»، قَالَ.")

    def test_one_line_out_per_line_in(self):
        self.assertEqual(len(repair_layer("\nأ\n\nب\n").split("\n")), 5)


class LayerLine(unittest.TestCase):
    def test_visual_order_spans_are_put_back(self):
        text, flag = layer_line([span("ِكَلِمَة", 0, 30), span(" فِي", 30, 60)])
        self.assertEqual((text, flag), ("فِي كَلِمَةِ", "reordered"))

    def test_zero_width_spans_are_flagged(self):
        self.assertEqual(layer_line([span("س", 0, 5), span("َ", 3, 3)])[1], "fragmented")

    def test_logical_order_spans_stay(self):
        self.assertEqual(layer_line([span("أَوَّلُ", 60, 90), span(" ثَانٍ", 30, 60)]), ("أَوَّلُ ثَانٍ", None))


class Headers(unittest.TestCase):
    def test_header_spelled_differently_by_ocr_is_found(self):
        bodies = ["سافر التاجر بعيدا", "نامت القطة مبكرا", "كتب الطالب درسه", "زرع الفلاح حقله"]
        headers = ["البحر الكبير", "البحر الكبيز", "البحز الكبير", "البحر الكبير"]
        pages = {page: f"{header}\n{body}\n{body[::-1]}" for page, (header, body) in enumerate(zip(headers, bodies), 1)}
        drop = repeated_lines(pages)
        self.assertTrue(all(0 in lines for lines in drop.values()))
        self.assertFalse(any(1 in lines for lines in drop.values()))

    def test_body_line_that_shares_words_with_a_header_stays(self):
        header = "الدرس الثاني رحلة إلى البحر"
        pages = {page: f"{header}\nسطر {page}" for page in range(2, 6)}
        pages[1] = "اليوم موعدنا مع رحلة إلى البحر\nسطر واحد"
        self.assertNotIn(0, repeated_lines(pages)[1])


class CleanPage(unittest.TestCase):
    def test_drops_page_numbers_footnotes_noise_and_config_lines(self):
        text = "رأس\nقال الرجل كلاما (١) طيبا.\n١٢\n(١) هامش عن الكلام.\nب ي ر ك ال\nعلامة مائية\nسطر أخير."
        body, notes, dropped = clean_page(text, drop_index={0}, drop_lines=["مائية"])
        self.assertEqual([line for line, _ in body], ["قال الرجل كلاما طيبا.", "سطر أخير."])
        self.assertEqual(notes, ["(١) هامش عن الكلام."])
        self.assertEqual(dropped, ["رأس", "١٢", "ب ي ر ك ال", "علامة مائية"])

    def test_noise_line(self):
        self.assertTrue(noise_line("بِيرِ ك ال مِصْرِي حَفِ ال"))
        self.assertFalse(noise_line("الرَّدْهَة: الْمَدْخَل."))


class Paragraphs(unittest.TestCase):
    def test_short_line_ending_a_sentence_ends_the_paragraph_and_pages_join(self):
        long = "هذا سطر طويل يمتد حتى نهاية الهامش في الصفحة"
        pages = {1: [long, long, "قصير.", long], 2: ["تتمة قصيرة.", long, long, "خاتمة."]}
        paras = paragraphs(pages)
        self.assertEqual([page for page, _, _ in paras], [1, 1, 2])
        self.assertTrue(paras[1][1].startswith(long) and paras[1][1].endswith("تتمة قصيرة."))


class Units(unittest.TestCase):
    def test_ids_hashes_and_flags(self):
        paras = [(7, "جملة أولى. جملة ثانية فيها خطأ.", [("fragmented", "جملة ثانية فيها خطأ.")])]
        rows = units("book", paras, split=by_full_stop)
        self.assertEqual([row["id"] for row in rows], ["book-p007-g01-s01", "book-p007-g01-s02"])
        self.assertEqual([row["flags"] for row in rows], [[], ["fragmented"]])
        self.assertEqual(len(rows[0]["sha"]), 12)

    def test_ocr_reference_flags_glued_words_only(self):
        paras = [(1, "ذهبنا إلى المدرسةصباحا.", [("fragmented", "ذهبنا إلى")])]
        row = units("b", paras, split=by_full_stop, reference={1: "ذهبنا الى المدرسه صباحا"})[0]
        self.assertEqual((row["flags"], row["unmatched"], row["line_flags"]),
                         (["ocr_mismatch"], ["المدرسةصباحا"], ["fragmented"]))

    def test_unmatched_words_tolerates_ocr_letter_errors(self):
        self.assertEqual(unmatched_words("بِالْقُرْبِ مِنَ الْجِيزَةِ", "بالفقرب من الجيرة"), [])


class Sentences(unittest.TestCase):
    def test_ellipsis_before_a_conjunction_is_a_pause(self):
        self.assertEqual(book_sentences("وصلنا الجيزة... وما إن نزلنا حتى فرحنا. ثم عدنا."),
                         ["وصلنا الجيزة... وما إن نزلنا حتى فرحنا.", "ثم عدنا."])

    def test_ellipsis_before_a_new_thought_ends(self):
        self.assertEqual(book_sentences("أعيش بينهم... أسمع الأصوات."), ["أعيش بينهم...", "أسمع الأصوات."])

    def test_no_cut_inside_quotes_or_after_a_lone_letter_or_number(self):
        self.assertEqual(book_sentences("قالت: «هيا. لقد وصلنا». د. أحمد جاء. ١. أولا تعال."),
                         ["قالت: «هيا. لقد وصلنا».", "د. أحمد جاء.", "١. أولا تعال."])

    def test_long_sentence_cut_at_the_middle_clause(self):
        sentence = "ذهب الولد إلى السوق، واشترى خبزا، ثم رجع إلى البيت مسرعا."
        self.assertEqual(book_sentences(sentence, max_letters=30),
                         ["ذهب الولد إلى السوق، واشترى خبزا،", "ثم رجع إلى البيت مسرعا."])

    def test_reading_text_turns_inner_ellipsis_into_a_pause(self):
        self.assertEqual(reading_text("وصلنا... وما إن نزلنا. بينهم..."), "وصلنا، وما إن نزلنا. بينهم...")


def letters_only(word):
    """Stand-in for phones under which two spellings sound the same."""
    return "".join(char for char in word if not "\u064b" <= char <= "\u0652")


class SecondTashkeelCheck(unittest.TestCase):
    def test_shadda_without_vowel(self):
        self.assertEqual(mark_issues("مُحَدّدَةٍ"), ["shadda_without_vowel"])
        self.assertEqual(mark_issues("مُحَدَّدَةٍ"), [])
        self.assertEqual(mark_issues("رَدّ"), [])

    def test_majority_outvotes_the_first_voter(self):
        text, report = vote_marks("لمنطقة محددة", ["لِمَنْطِقَةٍ مُحَدَدَةٍ", "لِمَنْطِقَةٍ مُحَدِّدَةٍ",
                                                   "لِمَنْطِقَةٍ مُحَدِّدَةٍ"], lambda w: w)
        self.assertEqual(text, "لِمَنْطِقَةٍ مُحَدِّدَةٍ")
        self.assertEqual([(r["word"], r["status"]) for r in report], [("محددة", "outvoted")])

    def test_no_majority_is_flagged_not_guessed(self):
        text, report = vote_marks("فسنخمن", ["فَسَنَخْمَنُ", "فَسَنُخَمْنُ", "فَسَنَخْمِنُ"], lambda w: w)
        self.assertEqual((text, report[0]["status"]), ("فَسَنَخْمَنُ", "split"))

    def test_pattern_form_is_replaced_by_an_equal_sounding_clean_form(self):
        text, report = vote_marks("محددة", ["مُحَدّدَةٍ", "مُحَدَّدَةٍ"], letters_only)
        self.assertEqual((text, report), ("مُحَدَّدَةٍ", []))

    def test_pattern_without_a_clean_alternative_is_reported(self):
        _, report = vote_marks("محددة", ["مُحَدّدَةٍ", "مُحَدِّدَةٍ"], lambda w: w)
        self.assertEqual((report[0]["status"], report[0]["issues"]), ("split", ["shadda_without_vowel"]))

    def test_quoted_name_loses_its_case_ending_only(self):
        self.assertEqual(quoted_names("نهر «فَيُزِيرُ» وقالت: «هَيَّا، لَقَدْ وَصَلْنَا»"),
                         ("نهر «فَيُزِير» وقالت: «هَيَّا، لَقَدْ وَصَلْنَا»", ["فَيُزِير"]))


if __name__ == "__main__":
    unittest.main()
