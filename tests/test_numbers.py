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


class CountedGenderTests(unittest.TestCase):
    """3..10 with a feminine counted noun take the masculine numeral form, and the
    11..99 unit flips with it; a masculine or unknown noun keeps today's reading."""

    def test_three_to_ten_with_a_feminine_noun(self):
        self.assertEqual(normalize_text("اسْتَغْرَقَ 3 سَاعَاتٍ."), "اسْتَغْرَقَ ثَلَاث سَاعَاتٍ .")
        self.assertEqual(normalize_text("فِي 7 دَقَائِقَ نُجَازُ طَلَبَكَ."), "فِي سَبْع دَقَائِقَ نُجَازُ طَلَبَكَ.")
        self.assertEqual(normalize_text("5 مَرَّاتٍ فِي الْأُسْبُوعِ."), "خَمْس مَرَّاتٍ فِي الْأُسْبُوعِ.")

    def test_teens_and_units_with_a_feminine_noun(self):
        self.assertEqual(normalize_text("اِنْتَظَرْتُ 15 دَقِيقَةً."), "اِنْتَظَرْتُ خَمْسَ عَشْرَةَ دَقِيقَةً .")
        self.assertEqual(normalize_text("تَأَخَّرَتِ الرِّحْلَةُ 21 دَقِيقَةً."),
                         "تَأَخَّرَتِ الرِّحْلَةُ وَاحِدَة وَعِشْرِينَ دَقِيقَةً .")
        self.assertEqual(normalize_text("رَاجَعْنَا 33 مُعَامَلَةً."),
                         "رَاجَعْنَا ثَلَاث وَثَلَاثِينَ مُعَامَلَةً .")

    def test_one_with_a_counted_noun_follows_it(self):
        self.assertEqual(normalize_text("أَرْسِلْ 1 رِسَالَةً إِلَى الْعُمَلَاءِ."),
                         "أَرْسِلْ رِسَالَةً وَاحِدَة إِلَى الْعُمَلَاءِ.")
        self.assertEqual(normalize_text("قَرَأْتُ 1 كِتَابًا هَذَا الشَّهْرَ."),
                         "قَرَأْتُ كِتَابًا وَاحِد هَذَا الشَّهْرَ.")

    def test_masculine_and_unknown_nouns_are_unchanged(self):
        self.assertEqual(normalize_text("فِي الْمَدْرَسَةِ 350 طَالِبًا وَ 28 مُعَلِّمًا."),
                         "فِي الْمَدْرَسَةِ ثَلَاثُمِئَة وَخَمْسُون طَالِبًا وَ ثَمَانِيَة وَعِشْرُون مُعَلِّمًا.")

    def test_dates_still_win_over_counting(self):
        self.assertEqual(normalize_text("يُنْطَلَقُ الْمُؤْتَمَرُ يَوْمَ 9 سِبْتَمْبِر 2026."),
                         "يُنْطَلَقُ الْمُؤْتَمَرُ يَوْمَ التَّاسِعِ مِنْ سِبْتَمْبِرَ عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ .")


class HijriTests(unittest.TestCase):
    def test_day_month_year_in_hijri(self):
        said = normalize_text("يَبْدَأُ صِيَامُ رَمَضَانَ يَوْمَ 1 رَمَضَانَ 1447هـ.")
        for part in ("الْأَوَّلِ مِنْ رَمَضَانَ", "أَلْفٍ وَأَرْبَعِمِئَةٍ وَسَبْعَةٍ وَأَرْبَعِينَ هِجْرِيًّا"):
            self.assertIn(part, said)

    def test_hijri_month_and_day_without_the_marker(self):
        self.assertEqual(normalize_text("الْمَوْعِدُ 14 شَوَّال 1447."),
                         "الْمَوْعِدُ الرَّابِعِ عَشَرَ مِنْ شَوَّالَ عَامِ أَلْفٍ وَأَرْبَعِمِئَةٍ وَسَبْعَةٍ وَأَرْبَعِينَ .")

    def test_hijri_month_year(self):
        self.assertEqual(normalize_text("فِي رَمَضَانَ 1446 كَانَ الْإِقْبَالُ كَبِيرًا."),
                         "فِي رَمَضَانَ عَامِ أَلْفٍ وَأَرْبَعِمِئَةٍ وَسِتَّةٍ وَأَرْبَعِينَ كَانَ الْإِقْبَالُ كَبِيرًا.")

    def test_thirty_is_kept_in_hijri(self):
        self.assertIn("الثَّلَاثِينَ مِنْ ذِي الْحِجَّةِ", normalize_text("الْحَجُّ يَوْمَ 30 ذِي الْحِجَّةِ."))

    def test_an_impossible_hijri_day_is_read_plainly(self):
        self.assertEqual(normalize_text("طُبِعَ 31 رَمَضَانَ بِالْخَطَأِ."),
                         "طُبِعَ وَاحِد وَثَلَاثُون رَمَضَانَ بِالْخَطَأِ.")


class IbanTests(unittest.TestCase):
    IBAN_WORDS = ("إِس أَيْ, أَرْبَعَة أَرْبَعَة, اِثْنَان صِفْر صِفْر صِفْر, صِفْر صِفْر صِفْر وَاحِد, "
                  "اِثْنَان ثَلَاثَة أَرْبَعَة خَمْسَة, سِتَّة سَبْعَة ثَمَانِيَة تِسْعَة, تِسْعَة صِفْر وَاحِد اِثْنَان")

    def test_written_in_groups_of_four(self):
        said = normalize_text("حَوِّلْ إِلَى الْحِسَابِ SA44 2000 0001 2345 6789 9012.")
        self.assertTrue(said.startswith("حَوِّلْ إِلَى الْحِسَابِ " + self.IBAN_WORDS), said)

    def test_bare_run_groups_from_the_left(self):
        said = normalize_text("الْحِسَابُ SA4420000001234567899012 جَاهِزٌ.")
        self.assertTrue(said.startswith("الْحِسَابُ " + self.IBAN_WORDS + " جَاهِزٌ."), said)

    def test_order_ids_and_letters_dashes_are_not_ibans(self):
        self.assertEqual(normalize_text("الْعَقْدُ SA-3108 سَيَنْتَهِي."),
                         "الْعَقْدُ إِس أَيْ, ثَلَاثَة وَاحِد صِفْر ثَمَانِيَة سَيَنْتَهِي.")
        self.assertEqual(normalize_text("مَرِّرِ الْبِطَاقَةَ QR-7529."),
                         "مَرِّرِ الْبِطَاقَةَ كِيُو أَرْ, سَبْعَة خَمْسَة اِثْنَان تِسْعَة .")
        self.assertEqual(normalize_text("طَلَبُ الشِّرَاءِ PO-8841."),
                         "طَلَبُ الشِّرَاءِ بِي أَوْ, ثَمَانِيَة ثَمَانِيَة أَرْبَعَة وَاحِد .")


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


class RoundThreeReadings(unittest.TestCase):
    """Readings corpus v2 round 3 needs (2026-11-21): amounts with currency WORDS and decimals,
    date-times, 24-hour times, year ranges, dot-grouped thousands. Each failed on FRONTEND_VERSION 2."""

    def test_currency_word_reads_like_its_sign(self):
        self.assertEqual(normalize_text("سعره 3.99 دولار").replace("سعره ", ""),
                         normalize_text("$3.99").strip())

    def test_riyal_with_halalas_counts_the_feminine_halala(self):
        self.assertEqual(normalize_text("المبلغ 12.50 ريال"), "المبلغ اِثْنَا عَشَر رِيَال وَخَمْسُون هَلَلَة")
        self.assertEqual(normalize_text("المبلغ 5.03 ريال"), "المبلغ خَمْسَةُ رِيَالَات وَثَلَاث هَلَلَات")
        self.assertEqual(normalize_text("دفعت 1 ريال"), "دفعت رِيَال وَاحِد")

    def test_accusative_spelling_of_the_currency_is_consumed(self):
        self.assertEqual(normalize_text("دفعت 20 ريالا"), "دفعت عِشْرُون رِيَال")

    def test_other_currencies_and_subunits(self):
        self.assertIn("دَرَاهِم", normalize_text("7 درهم"))
        self.assertIn("وَخَمْسَةُ فُلُوس", normalize_text("2.05 دينار"))
        self.assertIn("قُرُوش", normalize_text("4.05 جنيه"))

    def test_dot_grouped_thousands_are_one_number(self):
        self.assertEqual(normalize_text("ب 1.250.000 ريال"), normalize_text("ب 1250000 ريال"))
        self.assertIn("فَاصِلَة", normalize_text("الوزن 1.250 كيلو"))        # one dot group: a decimal

    def test_datetime_gets_the_hour_word(self):
        out = normalize_text("الموعد 2026-11-21 14:30")
        self.assertIn("وَعِشْرِينَ السَّاعَةَ الثَّانِيَة وَالنِّصْف ظُهْرًا", out)

    def test_24_hour_time_gets_its_part_of_day(self):
        self.assertEqual(normalize_text("الساعة 19:00"), "الساعة السَّابِعَة مَسَاءً")
        self.assertEqual(normalize_text("الساعة 16:15"), "الساعة الرَّابِعَة وَالرُّبْع عَصْرًا")
        self.assertEqual(normalize_text("الساعة 00:30"), "الساعة الثَّانِيَةَ عَشْرَة وَالنِّصْف لَيْلًا")
        self.assertEqual(normalize_text("الساعة 9:15 صباحا"), "الساعة التَّاسِعَة وَالرُّبْع صباحا")   # 12-hour: unchanged

    def test_year_range_with_min_ila_is_genitive(self):
        self.assertEqual(normalize_text("من 2024 إلى 2026"),
                         "مِنْ عَامِ أَلْفَيْنِ وَأَرْبَعَةٍ وَعِشْرِينَ إِلَى عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ")
