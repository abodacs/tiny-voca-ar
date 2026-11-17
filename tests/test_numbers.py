"""Structured numbers: phone numbers, dates and order ids.

Every rule in this file failed on the behaviour of 2026-11-16, which read a
phone number as a quantity (0501234567 became "خَمْسُمِئَة وَوَاحِد مِلْيُون..."),
a date as three separate numbers with pauses (17/11/2026), and an order id
with its letters skipped and its digits read as a quantity (AB-4821). The
readings below are the contract, including the grouping of a phone number and
the pauses (commas) between its groups.
"""

import unittest

from tiny_voca.text import normalize_text, phonemize, scoring_text


class PhoneTests(unittest.TestCase):
    def test_local_number_digit_by_digit_in_groups(self):
        self.assertEqual(normalize_text("رَقْمِي 0501234567."),
                         "رَقْمِي صِفْر خَمْسَة صِفْر, وَاحِد اِثْنَان ثَلَاثَة, أَرْبَعَة خَمْسَة سِتَّة سَبْعَة .")

    def test_international_as_written_with_plus_and_spaces(self):
        self.assertEqual(normalize_text("اِتَّصِلْ عَلَى +966 50 123 4567."),
                         "اِتَّصِلْ عَلَى بِلَس, تِسْعَة سِتَّة سِتَّة, خَمْسَة صِفْر, وَاحِد اِثْنَان ثَلَاثَة, "
                         "أَرْبَعَة خَمْسَة سِتَّة سَبْعَة .")

    def test_parentheses_and_dashes_follow_the_writing(self):
        self.assertEqual(normalize_text("خِدْمَةُ الْعُمَلَاءِ عَلَى (050) 123-4567 طَوَالَ الْأُسْبُوعِ."),
                         "خِدْمَةُ الْعُمَلَاءِ عَلَى صِفْر خَمْسَة صِفْر, وَاحِد اِثْنَان ثَلَاثَة, "
                         "أَرْبَعَة خَمْسَة سِتَّة سَبْعَة طَوَالَ الْأُسْبُوعِ.")

    def test_dashed_form(self):
        self.assertEqual(normalize_text("لِلْحَجْزِ اِتَّصِلُوا بِرَقْمِ 050-123-4567 مُسَاءً."),
                         "لِلْحَجْزِ اِتَّصِلُوا بِرَقْمِ صِفْر خَمْسَة صِفْر, وَاحِد اِثْنَان ثَلَاثَة, "
                         "أَرْبَعَة خَمْسَة سِتَّة سَبْعَة مُسَاءً.")

    def test_bare_international_gets_the_country_code_first(self):
        self.assertEqual(normalize_text("+966501234567"),
                         "بِلَس, تِسْعَة سِتَّة سِتَّة, خَمْسَة صِفْر وَاحِد, اِثْنَان ثَلَاثَة أَرْبَعَة, خَمْسَة سِتَّة سَبْعَة")

    def test_double_zero_prefix(self):
        self.assertEqual(normalize_text("اِتَّصِلْ بِ 00966501234567 مِنْ خَارِجِ الْبِلَادِ."),
                         "اِتَّصِلْ بِ صِفْر صِفْر, تِسْعَة سِتَّة سِتَّة, خَمْسَة صِفْر وَاحِد, اِثْنَان ثَلَاثَة أَرْبَعَة, "
                         "خَمْسَة سِتَّة سَبْعَة مِنْ خَارِجِ الْبِلَادِ.")

    def test_short_code(self):
        self.assertEqual(normalize_text("فِي الطَّوَارِئِ اِتَّصِلْ فَوْرًا بِالرَّقْمِ الْمُوَحَّدِ 911."),
                         "فِي الطَّوَارِئِ اِتَّصِلْ فَوْرًا بِالرَّقْمِ الْمُوَحَّدِ تِسْعَة وَاحِد وَاحِد .")

    def test_an_overlong_last_group_is_still_all_digits(self):
        # A number written with a group longer than four digits (as a recogniser writes it back) is still one phone number.
        self.assertEqual(normalize_text("اِتَّصِلْ عَلَى 050-1234567."),
                         "اِتَّصِلْ عَلَى صِفْر خَمْسَة صِفْر, وَاحِد اِثْنَان ثَلَاثَة أَرْبَعَة خَمْسَة سِتَّة سَبْعَة .")

    def test_never_a_quantity(self):
        for text in ("رَقْمِي 0501234567.", "اِتَّصِلْ عَلَى +966 50 123 4567.", "عَلَى (050) 123-4567."):
            said = normalize_text(text)
            self.assertNotIn("مِلْيُون", said, text)
            self.assertNotIn("آلَاف", said, text)
            self.assertNotIn("مِئَة", said, text)
            self.assertIn("صِفْر", said, text)

    def test_quantities_are_untouched(self):
        self.assertEqual(normalize_text("فِي الْمَدْرَسَةِ 350 طَالِبًا وَ 28 مُعَلِّمًا."),
                         "فِي الْمَدْرَسَةِ ثَلَاثُمِئَة وَخَمْسُون طَالِبًا وَ ثَمَانِيَة وَعِشْرُون مُعَلِّمًا.")


class DateTests(unittest.TestCase):
    def test_day_month_year_with_slashes(self):
        self.assertEqual(normalize_text("مَوْعِدُنَا 17/11/2026 فِي الْعَاصِمَةِ."),
                         "مَوْعِدُنَا السَّابِعِ عَشَرَ مِنْ نُوفَمْبِرَ عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ فِي الْعَاصِمَةِ.")

    def test_iso_year_month_day(self):
        self.assertEqual(normalize_text("تَبْدَأ الْوَرَشَاتُ فِي 2026-11-17 مَسَاءً."),
                         "تَبْدَأ الْوَرَشَاتُ فِي السَّابِعِ عَشَرَ مِنْ نُوفَمْبِرَ عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ مَسَاءً.")

    def test_day_with_month_name_and_year(self):
        self.assertEqual(normalize_text("غَادَرَتِ الشُّحْنَةُ الْمَخْزَنَ يَوْمَ 17 نُوفَمْبِر 2026 صَبَاحًا."),
                         "غَادَرَتِ الشُّحْنَةُ الْمَخْزَنَ يَوْمَ السَّابِعِ عَشَرَ مِنْ نُوفَمْبِرَ عَامِ "
                         "أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ صَبَاحًا.")

    def test_month_name_and_year_only(self):
        self.assertEqual(normalize_text("فِي نُوفَمْبِر 2025 اِنْتَهَتْ أَعْمَالُ التَّوْسِعَةِ."),
                         "فِي نُوفَمْبِرَ عَامِ أَلْفَيْنِ وَخَمْسَةٍ وَعِشْرِينَ اِنْتَهَتْ أَعْمَالُ التَّوْسِعَةِ.")

    def test_month_and_year_as_digits(self):
        self.assertEqual(normalize_text("قَرَّرَ الْمَجْلِسُ فِي 11/2026 إِيقَافَ الْمَشْرُوعِ."),
                         "قَرَّرَ الْمَجْلِسُ فِي نُوفَمْبِرَ عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ إِيقَافَ الْمَشْرُوعِ.")

    def test_a_year_alone_after_عام(self):
        self.assertEqual(normalize_text("كَانَ عَامُ 2026 عَامًا صَعْبًا عَلَى السُّوقِ."),
                         "كَانَ عَامُ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ عَامًا صَعْبًا عَلَى السُّوقِ.")
        self.assertEqual(normalize_text("فِي سَنَةِ 1448 تَغَيَّرَ كُلُّ شَيْءٍ."),
                         "فِي سَنَةِ أَلْفٍ وَأَرْبَعِمِئَةٍ وَثَمَانِيَةٍ وَأَرْبَعِينَ تَغَيَّرَ كُلُّ شَيْءٍ.")

    def test_the_day_is_an_ordinal_and_one_is_الأول(self):
        self.assertEqual(normalize_text("نَبْدَأ الْعَمَلَ فِي 1/11/2026 بِإِذْنِ اللهِ."),
                         "نَبْدَأ الْعَمَلَ فِي الْأَوَّلِ مِنْ نُوفَمْبِرَ عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ بِإِذْنِ اللهِ.")
        self.assertEqual(normalize_text("اِجْتَمَعْنَا يَوْمَ 1 يَنَايِر مَعَ الْفَرِيقِ."),
                         "اِجْتَمَعْنَا يَوْمَ الْأَوَّلِ مِنْ يَنَايِرَ مَعَ الْفَرِيقِ.")
        self.assertEqual(normalize_text("فِي 3 مَارِسَ الْمَاضِي."),
                         "فِي الثَّالِثِ مِنْ مَارِسَ الْمَاضِي.")

    def test_day_month_without_year(self):
        self.assertEqual(normalize_text("اِجْتِمَاعُ الْقِسْمِ يَوْمَ 17/11 كُلَّ عَامٍ."),
                         "اِجْتِمَاعُ الْقِسْمِ يَوْمَ السَّابِعِ عَشَرَ مِنْ نُوفَمْبِرَ كُلَّ عَامٍ.")

    def test_a_range_with_a_dash_and_with_إلى(self):
        self.assertEqual(normalize_text("يَسْتَمِرُّ الْمَهْرَجَانُ 17-19 نُوفَمْبِر فِي جِدَّةَ."),
                         "يَسْتَمِرُّ الْمَهْرَجَانُ مِنَ السَّابِعِ عَشَرَ إِلَى التَّاسِعِ عَشَرَ مِنْ نُوفَمْبِرَ فِي جِدَّةَ.")
        self.assertEqual(normalize_text("الْمَبِيعَاتُ مِنْ 17 إِلَى 19 نُوفَمْبِر 2026 كَانَتْ مُرْتَفِعَةً."),
                         "الْمَبِيعَاتُ مِنَ السَّابِعِ عَشَرَ إِلَى التَّاسِعِ عَشَرَ مِنْ نُوفَمْبِرَ عَامِ "
                         "أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ كَانَتْ مُرْتَفِعَةً.")

    def test_a_range_of_years(self):
        self.assertEqual(normalize_text("اِسْتَمَرَّ الْعَمَلُ عَامَ 2020-2026 بِشَكْلٍ مُتَّصِلٍ."),
                         "اِسْتَمَرَّ الْعَمَلُ عَامَ مِنْ أَلْفَيْنِ وَعِشْرِينَ إِلَى أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ "
                         "بِشَكْلٍ مُتَّصِلٍ.")

    def test_impossible_dates_are_read_plainly(self):
        self.assertEqual(normalize_text("طُبِعَ 31/02/2026 عَلَى الْبَطَاقَةِ بِالْخَطَأِ."),
                         "طُبِعَ وَاحِد وَثَلَاثُون / اِثْنَان / أَلْفَان وَسِتَّة وَعِشْرُون عَلَى الْبَطَاقَةِ بِالْخَطَأِ.")

    def test_a_leap_day_is_a_date(self):
        self.assertEqual(normalize_text("أُقِيمَتِ الْمُبَارَاةُ فِي 29/02/2024 بِالرِّيَاضِ."),
                         "أُقِيمَتِ الْمُبَارَاةُ فِي التَّاسِعِ وَالْعِشْرِينَ مِنْ فِبْرَايِرَ عَامِ "
                         "أَلْفَيْنِ وَأَرْبَعَةٍ وَعِشْرِينَ بِالرِّيَاضِ.")

    def test_two_digit_years_and_ambiguous_fractions_stay_numbers(self):
        self.assertEqual(normalize_text("كَانَ ذَلِكَ فِي 17/11/26 عَلَى وَجْهِ السُّرْعَةِ."),
                         "كَانَ ذَلِكَ فِي سَبْعَةَ عَشَر / أَحَدَ عَشَر / سِتَّة وَعِشْرُون عَلَى وَجْهِ السُّرْعَةِ.")
        self.assertEqual(normalize_text("أَكْثَرُ مِنْ 3/4 الْفَرِيقِ مُوَافِقٌ."),
                         "أَكْثَرُ مِنْ ثَلَاثَة / أَرْبَعَة الْفَرِيقِ مُوَافِقٌ.")


class OrderIdTests(unittest.TestCase):
    def test_digits_after_رقم(self):
        self.assertEqual(normalize_text("رَقْمُ طَلَبِكَ هُوَ 70231 وَسَيَصِلُ خِلَالَ يَوْمَيْنِ."),
                         "رَقْمُ طَلَبِكَ هُوَ سَبْعَة صِفْر اِثْنَان ثَلَاثَة وَاحِد وَسَيَصِلُ خِلَالَ يَوْمَيْنِ.")

    def test_letters_plus_digits(self):
        self.assertEqual(normalize_text("الْفَاتُورَةُ AB-4821 صَادِرَةٌ مُنْذُ أُسْبُوعٍ."),
                         "الْفَاتُورَةُ أَيْ بِي, أَرْبَعَة ثَمَانِيَة اِثْنَان وَاحِد صَادِرَةٌ مُنْذُ أُسْبُوعٍ.")

    def test_hyphenated_groups(self):
        self.assertEqual(normalize_text("شُحْنَتُكَ الْجَدِيدَةُ ORD-4821-CD فِي الطَّرِيقِ."),
                         "شُحْنَتُكَ الْجَدِيدَةُ أَوْ أَرْ دِي, أَرْبَعَة ثَمَانِيَة اِثْنَان وَاحِد, سِي دِي فِي الطَّرِيقِ.")

    def test_leading_hash(self):
        self.assertEqual(normalize_text("تَابِعْ طَلَبَكَ بِالرَّمْزِ #70231 عَلَى الْمَوْقِعِ."),
                         "تَابِعْ طَلَبَكَ بِالرَّمْزِ رَقْم سَبْعَة صِفْر اِثْنَان ثَلَاثَة وَاحِد عَلَى الْمَوْقِعِ.")

    def test_leading_No(self):
        self.assertEqual(normalize_text("الطَّلَبُ No. 4821 جَاهِزٌ لِلِاسْتِلَامِ."),
                         "الطَّلَبُ رَقْم أَرْبَعَة ثَمَانِيَة اِثْنَان وَاحِد جَاهِزٌ لِلِاسْتِلَامِ.")

    def test_a_single_letter_group(self):
        self.assertEqual(normalize_text("حُفِظَ الْمَلَفُ تَحْتَ الرَّمْزِ TR-2046-X."),
                         "حُفِظَ الْمَلَفُ تَحْتَ الرَّمْزِ تِي أَرْ, اِثْنَان صِفْر أَرْبَعَة سِتَّة, إِكْس .")

    def test_bare_digits_without_context_stay_a_quantity(self):
        self.assertEqual(normalize_text("فِي الْمَخْزَنِ 4821 قِطْعَةً."),
                         "فِي الْمَخْزَنِ أَرْبَعَةُ آلَاف وَثَمَانِمِئَة وَوَاحِد وَعِشْرُون قِطْعَةً.")

    def test_a_number_after_a_pronoun_bearing_رقم(self):
        # An OTP sentence: its number is... The digits are one by one, never a quantity.
        self.assertEqual(normalize_text("أَرْسَلْنَا رَمْزًا إِلَى جَوَّالِكَ، رَقْمُهُ 572190."),
                         "أَرْسَلْنَا رَمْزًا إِلَى جَوَّالِكَ, رَقْمُهُ خَمْسَة سَبْعَة اِثْنَان وَاحِد تِسْعَة صِفْر .")
        self.assertEqual(normalize_text("رَقْمُكَ هُوَ 4821."),
                         "رَقْمُكَ هُوَ أَرْبَعَة ثَمَانِيَة اِثْنَان وَاحِد .")
        self.assertEqual(normalize_text("رَقْمِي السِّرِّيُّ هُوَ 90211."),
                         "رَقْمِي السِّرِّيُّ هُوَ تِسْعَة صِفْر اِثْنَان وَاحِد وَاحِد .")

    def test_no_character_is_skipped(self):
        self.assertEqual(phonemize("رَقْمُ الْفَاتُورَةِ AB-4821 مَوْجُودٌ فِي الْمَرْفَقِ.").unknown, ())

    def test_uppercase_words_are_not_order_ids(self):
        # COVID-19: two digits after the hyphen, so not an order id; the word stays unknown and the 19 a quantity.
        result = phonemize("فِي أَزْمَةِ COVID-19 تَوَقَّفَتِ الْأَعْمَالُ.")
        self.assertEqual(result.unknown, ("COVID",))
        self.assertEqual(scoring_text("فِي أَزْمَةِ COVID-19 تَوَقَّفَتِ الْأَعْمَالُ."),
                         scoring_text("فِي أَزْمَةِ COVID تِسْعَةَ عَشَر تَوَقَّفَتِ الْأَعْمَالُ."))


class GeneratedWordsTests(unittest.TestCase):
    """Every word the rules emit must itself be readable by the front end."""

    def test_months(self):
        from tiny_voca.text import _MONTHS
        for month in _MONTHS:
            result = phonemize(month)
            self.assertEqual(result.unknown, (), month)
            self.assertGreaterEqual(sum(1 for s in result.symbols if s not in ("<bos>", "<eos>", "<sp>")), 3, month)

    def test_letter_names(self):
        from tiny_voca.text import _LETTER_NAMES
        for letter, name in _LETTER_NAMES.items():
            result = phonemize(name)
            self.assertEqual(result.unknown, (), (letter, name))
            self.assertGreaterEqual(len([s for s in result.symbols if s not in ("<bos>", "<eos>", "<sp>")]), 2, letter)

    def test_day_ordinals(self):
        from tiny_voca.text import _MONTHS, _day_ordinal
        for month in range(1, 13):
            for day in range(1, 32):
                words = _day_ordinal(day) + " مِنْ " + _MONTHS[month - 1]
                result = phonemize(words)
                self.assertEqual(result.unknown, (), (month, day))

    def test_year_words(self):
        from tiny_voca.text import _year_words
        for year in (750, 1000, 1100, 1200, 1448, 1900, 1998, 1999, 2000, 2005, 2010, 2020, 2026, 2100, 3000):
            result = phonemize("عَامِ " + _year_words(year))
            self.assertEqual(result.unknown, (), year)
            self.assertNotEqual(_year_words(year), "")


if __name__ == "__main__":
    unittest.main()
