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
                         "فِي الْمَدْرَسَةِ ثَلَاثُمِئَةٍ وَخَمْسُونَ طَالِبًا وَثَمَانِيَةٌ وَعِشْرُونَ مُعَلِّمًا .")


class DateTests(unittest.TestCase):
    def test_day_month_year_with_slashes(self):
        self.assertEqual(normalize_text("مَوْعِدُنَا 17/11/2026 فِي الْعَاصِمَةِ."),
                         "مَوْعِدُنَا السَّابِعَ عَشَرَ مِنْ نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ فِي الْعَاصِمَةِ.")

    def test_iso_year_month_day(self):
        self.assertEqual(normalize_text("تَبْدَأ الْوَرَشَاتُ فِي 2026-11-17 مَسَاءً."),
                         "تَبْدَأ الْوَرَشَاتُ فِي السَّابِعَ عَشَرَ مِنْ نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ مَسَاءً.")

    def test_day_with_month_name_and_year(self):
        self.assertEqual(normalize_text("غَادَرَتِ الشُّحْنَةُ الْمَخْزَنَ يَوْمَ 17 نُوفَمْبِر 2026 صَبَاحًا."),
                         "غَادَرَتِ الشُّحْنَةُ الْمَخْزَنَ يَوْمَ السَّابِعَ عَشَرَ مِنْ نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ صَبَاحًا.")

    def test_month_name_and_year_only(self):
        self.assertEqual(normalize_text("فِي نُوفَمْبِر 2025 اِنْتَهَتْ أَعْمَالُ التَّوْسِعَةِ."),
                         "فِي نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَخَمْسَةٍ وَعِشْرِينَ اِنْتَهَتْ أَعْمَالُ التَّوْسِعَةِ.")

    def test_month_and_year_as_digits(self):
        self.assertEqual(normalize_text("قَرَّرَ الْمَجْلِسُ فِي 11/2026 إِيقَافَ الْمَشْرُوعِ."),
                         "قَرَّرَ الْمَجْلِسُ فِي نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ إِيقَافَ الْمَشْرُوعِ.")

    def test_a_year_alone_after_عام(self):
        self.assertEqual(normalize_text("كَانَ عَامُ 2026 عَامًا صَعْبًا عَلَى السُّوقِ."),
                         "كَانَ عَامُ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ عَامًا صَعْبًا عَلَى السُّوقِ.")
        self.assertEqual(normalize_text("فِي سَنَةِ 1448 تَغَيَّرَ كُلُّ شَيْءٍ."),
                         "فِي سَنَةِ أَلْفٍ وَأَرْبَعِمِئَةٍ وَثَمَانٍ وَأَرْبَعِينَ تَغَيَّرَ كُلُّ شَيْءٍ.")

    def test_the_day_is_an_ordinal_and_one_is_الأول(self):
        self.assertEqual(normalize_text("نَبْدَأ الْعَمَلَ فِي 1/11/2026 بِإِذْنِ اللهِ."),
                         "نَبْدَأ الْعَمَلَ فِي الْأَوَّلِ مِنْ نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ بِإِذْنِ اللهِ.")
        self.assertEqual(normalize_text("اِجْتَمَعْنَا يَوْمَ 1 يَنَايِر مَعَ الْفَرِيقِ."),
                         "اِجْتَمَعْنَا يَوْمَ الْأَوَّلِ مِنْ يَنَايِرَ مَعَ الْفَرِيقِ.")
        self.assertEqual(normalize_text("فِي 3 مَارِسَ الْمَاضِي."),
                         "فِي الثَّالِثِ مِنْ مَارِسَ الْمَاضِي.")

    def test_day_month_without_year(self):
        self.assertEqual(normalize_text("اِجْتِمَاعُ الْقِسْمِ يَوْمَ 17/11 كُلَّ عَامٍ."),
                         "اِجْتِمَاعُ الْقِسْمِ يَوْمَ السَّابِعَ عَشَرَ مِنْ نُوفَمْبِرَ كُلَّ عَامٍ.")

    def test_a_range_with_a_dash_and_with_إلى(self):
        self.assertEqual(normalize_text("يَسْتَمِرُّ الْمَهْرَجَانُ 17-19 نُوفَمْبِر فِي جِدَّةَ."),
                         "يَسْتَمِرُّ الْمَهْرَجَانُ مِنَ السَّابِعَ عَشَرَ إِلَى التَّاسِعَ عَشَرَ مِنْ نُوفَمْبِرَ فِي جِدَّةَ.")
        self.assertEqual(normalize_text("الْمَبِيعَاتُ مِنْ 17 إِلَى 19 نُوفَمْبِر 2026 كَانَتْ مُرْتَفِعَةً."),
                         "الْمَبِيعَاتُ مِنَ السَّابِعَ عَشَرَ إِلَى التَّاسِعَ عَشَرَ مِنْ نُوفَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ كَانَتْ مُرْتَفِعَةً.")

    def test_a_range_of_years(self):
        self.assertEqual(normalize_text("اِسْتَمَرَّ الْعَمَلُ عَامَ 2020-2026 بِشَكْلٍ مُتَّصِلٍ."),
                         "اِسْتَمَرَّ الْعَمَلُ عَامَ مِنْ أَلْفَيْنِ وَعِشْرِينَ إِلَى أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ "
                         "بِشَكْلٍ مُتَّصِلٍ.")

    def test_impossible_dates_are_read_plainly(self):
        self.assertEqual(normalize_text("طُبِعَ 31/02/2026 عَلَى الْبَطَاقَةِ بِالْخَطَأِ."),
                         "طُبِعَ وَاحِدٌ وَثَلَاثُونَ / اِثْنَانِ / أَلْفَانِ وَسِتَّةٌ وَعِشْرُونَ عَلَى الْبَطَاقَةِ بِالْخَطَأِ.")

    def test_a_leap_day_is_a_date(self):
        self.assertEqual(normalize_text("أُقِيمَتِ الْمُبَارَاةُ فِي 29/02/2024 بِالرِّيَاضِ."),
                         "أُقِيمَتِ الْمُبَارَاةُ فِي التَّاسِعِ وَالْعِشْرِينَ مِنْ فِبْرَايِرَ عَامَ أَلْفَيْنِ وَأَرْبَعَةٍ وَعِشْرِينَ بِالرِّيَاضِ.")

    def test_two_digit_years_stay_numbers_and_small_slashes_are_fractions(self):
        # v4: n/d with n < d <= 10 and no date word before it is a fraction (3/4 الفريق); بتاريخ 3/4 is a date.
        self.assertEqual(normalize_text("كَانَ ذَلِكَ فِي 17/11/26 عَلَى وَجْهِ السُّرْعَةِ."),
                         "كَانَ ذَلِكَ فِي سَبْعَةَ عَشَرَ / أَحَدَ عَشَرَ / سِتَّةٌ وَعِشْرُونَ عَلَى وَجْهِ السُّرْعَةِ.")
        self.assertEqual(normalize_text("أَكْثَرُ مِنْ 3/4 الْفَرِيقِ مُوَافِقٌ."),
                         "أَكْثَرُ مِنْ ثَلَاثَةِ أَرْبَاعِ الْفَرِيقِ مُوَافِقٌ.")


class OrderIdTests(unittest.TestCase):
    def test_digits_after_رقم(self):
        self.assertEqual(normalize_text("رَقْمُ طَلَبِكَ هُوَ 70231 وَسَيَصِلُ خِلَالَ يَوْمَيْنِ."),
                         "رَقْمُ طَلَبِكَ هُوَ سَبْعَة صِفْر اِثْنَان ثَلَاثَة وَاحِد وَسَيَصِلُ خِلَالَ يَوْمَيْنِ.")

    def test_letters_plus_digits(self):
        self.assertEqual(normalize_text("الْفَاتُورَةُ AB-4821 صَادِرَةٌ مُنْذُ أُسْبُوعٍ."),
                         "الْفَاتُورَةُ أَيْ بِي, أَرْبَعَة ثَمَانِيَة اِثْنَان وَاحِد صَادِرَةٌ مُنْذُ أُسْبُوعٍ.")

    def test_hyphenated_groups(self):
        self.assertEqual(normalize_text("شُحْنَتُكَ الْجَدِيدَةُ ORD-4821-CD فِي الطَّرِيقِ."),
                         "شُحْنَتُكَ الْجَدِيدَةُ أُو أَرْ دِي, أَرْبَعَة ثَمَانِيَة اِثْنَان وَاحِد, سِي دِي فِي الطَّرِيقِ.")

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
                         "فِي الْمَخْزَنِ أَرْبَعَةُ آلَافٍ وَثَمَانِمِئَةٍ وَوَاحِدَةٌ وَعِشْرُونَ قِطْعَةً .")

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
        # COVID-19: two digits after the hyphen, so not an order id: the word (LEXICON) and the 19 a quantity.
        self.assertEqual(normalize_text("فِي أَزْمَةِ COVID-19 تَوَقَّفَتِ الْأَعْمَالُ."),
                         "فِي أَزْمَةِ كُوفِيدْ تِسْعَةَ عَشَرَ تَوَقَّفَتِ الْأَعْمَالُ.")
        self.assertEqual(phonemize("فِي أَزْمَةِ Linux-19 تَوَقَّفَتِ الْأَعْمَالُ.").unknown, ("Linux",))


class CountedGenderTests(unittest.TestCase):
    """3..10 with a feminine counted noun take the masculine numeral form, and the
    11..99 unit flips with it; a masculine or unknown noun keeps today's reading."""

    def test_three_to_ten_with_a_feminine_noun(self):
        self.assertEqual(normalize_text("اسْتَغْرَقَ 3 سَاعَاتٍ."),
                         "اسْتَغْرَقَ ثَلَاثَ سَاعَاتٍ .")
        self.assertEqual(normalize_text("فِي 7 دَقَائِقَ نُجَازُ طَلَبَكَ."),
                         "فِي سَبْعِ دَقَائِقَ نُجَازُ طَلَبَكَ.")
        self.assertEqual(normalize_text("5 مَرَّاتٍ فِي الْأُسْبُوعِ."),
                         "خَمْسُ مَرَّاتٍ فِي الْأُسْبُوعِ.")

    def test_teens_and_units_with_a_feminine_noun(self):
        self.assertEqual(normalize_text("اِنْتَظَرْتُ 15 دَقِيقَةً."), "اِنْتَظَرْتُ خَمْسَ عَشْرَةَ دَقِيقَةً .")
        self.assertEqual(normalize_text("اِنْتَظَرْنَا 21 دَقِيقَةً."),
                         "اِنْتَظَرْنَا وَاحِدَةً وَعِشْرِينَ دَقِيقَةً .")
        self.assertEqual(normalize_text("رَاجَعْنَا 33 مُعَامَلَةً."),
                         "رَاجَعْنَا ثَلَاثًا وَثَلَاثِينَ مُعَامَلَةً .")

    def test_one_with_a_counted_noun_follows_it(self):
        self.assertEqual(normalize_text("أَرْسِلْ 1 رِسَالَةً إِلَى الْعُمَلَاءِ."),
                         "أَرْسِلْ رِسَالَةً وَاحِدَةً إِلَى الْعُمَلَاءِ.")
        self.assertEqual(normalize_text("قَرَأْتُ 1 كِتَابًا هَذَا الشَّهْرَ."),
                         "قَرَأْتُ كِتَابًا وَاحِدًا هَذَا الشَّهْرَ.")

    def test_masculine_and_unknown_nouns_are_unchanged(self):
        self.assertEqual(normalize_text("فِي الْمَدْرَسَةِ 350 طَالِبًا وَ 28 مُعَلِّمًا."),
                         "فِي الْمَدْرَسَةِ ثَلَاثُمِئَةٍ وَخَمْسُونَ طَالِبًا وَثَمَانِيَةٌ وَعِشْرُونَ مُعَلِّمًا .")

    def test_dates_still_win_over_counting(self):
        self.assertEqual(normalize_text("يُنْطَلَقُ الْمُؤْتَمَرُ يَوْمَ 9 سِبْتَمْبِر 2026."),
                         "يُنْطَلَقُ الْمُؤْتَمَرُ يَوْمَ التَّاسِعِ مِنْ سِبْتَمْبِرَ عَامَ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ .")


class HijriTests(unittest.TestCase):
    def test_day_month_year_in_hijri(self):
        said = normalize_text("يَبْدَأُ صِيَامُ رَمَضَانَ يَوْمَ 1 رَمَضَانَ 1447هـ.")
        for part in ("الْأَوَّلِ مِنْ رَمَضَانَ", "أَلْفٍ وَأَرْبَعِمِئَةٍ وَسَبْعَةٍ وَأَرْبَعِينَ هِجْرِيًّا"):
            self.assertIn(part, said)

    def test_hijri_month_and_day_without_the_marker(self):
        self.assertEqual(normalize_text("الْمَوْعِدُ 14 شَوَّال 1447."),
                         "الْمَوْعِدُ الرَّابِعَ عَشَرَ مِنْ شَوَّالَ عَامَ أَلْفٍ وَأَرْبَعِمِئَةٍ وَسَبْعَةٍ وَأَرْبَعِينَ .")

    def test_hijri_month_year(self):
        self.assertEqual(normalize_text("فِي رَمَضَانَ 1446 كَانَ الْإِقْبَالُ كَبِيرًا."),
                         "فِي رَمَضَانَ عَامَ أَلْفٍ وَأَرْبَعِمِئَةٍ وَسِتَّةٍ وَأَرْبَعِينَ كَانَ الْإِقْبَالُ كَبِيرًا.")

    def test_thirty_is_kept_in_hijri(self):
        self.assertIn("الثَّلَاثِينَ مِنْ ذِي الْحِجَّةِ", normalize_text("الْحَجُّ يَوْمَ 30 ذِي الْحِجَّةِ."))

    def test_an_impossible_hijri_day_is_read_plainly(self):
        self.assertEqual(normalize_text("طُبِعَ 31 رَمَضَانَ بِالْخَطَأِ."),
                         "طُبِعَ وَاحِدٌ وَثَلَاثُونَ رَمَضَانَ بِالْخَطَأِ.")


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
                         "طَلَبُ الشِّرَاءِ بِي أُو, ثَمَانِيَة ثَمَانِيَة أَرْبَعَة وَاحِد .")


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
        self.assertEqual(normalize_text("المبلغ 12.50 ريال"),
                         "المبلغ اِثْنَا عَشَرَ رِيَالًا وَخَمْسُونَ هَلَلَةً")
        self.assertEqual(normalize_text("المبلغ 5.03 ريال"),
                         "المبلغ خَمْسَةُ رِيَالَاتٍ وَثَلَاثُ هَلَلَاتٍ")
        self.assertEqual(normalize_text("دفعت 1 ريال"),
                         "دفعت رِيَالًا وَاحِدًا")

    def test_accusative_spelling_of_the_currency_is_consumed(self):
        self.assertEqual(normalize_text("دفعت 20 ريالا"),
                         "دفعت عِشْرِينَ رِيَالًا")

    def test_other_currencies_and_subunits(self):
        self.assertIn("دَرَاهِم", normalize_text("7 درهم"))
        self.assertIn("وَخَمْسُونَ فِلْسًا", normalize_text("2.05 دينار"))   # a dinar has 1000 fils: .05 = .050
        self.assertIn("قُرُوش", normalize_text("4.05 جنيه"))

    def test_dot_grouped_thousands_are_one_number(self):
        self.assertEqual(normalize_text("ب 1.250.000 ريال"), normalize_text("ب 1250000 ريال"))
        self.assertIn("فَاصِلَة", normalize_text("الوزن 1.250 كيلو"))        # one dot group: a decimal

    def test_datetime_gets_the_hour_word(self):
        out = normalize_text("الموعد 2026-11-21 14:30")
        self.assertIn("وَعِشْرِينَ, السَّاعَةَ الثَّانِيَةَ وَالنِّصْفَ ظُهْرًا", out)

    def test_24_hour_time_gets_its_part_of_day(self):
        self.assertEqual(normalize_text("الساعة 19:00"),
                         "الساعة السَّابِعَةَ مَسَاءً")
        self.assertEqual(normalize_text("الساعة 16:15"),
                         "الساعة الرَّابِعَةَ وَالرُّبْعَ عَصْرًا")
        self.assertEqual(normalize_text("الساعة 00:30"),
                         "الساعة الثَّانِيَةَ عَشْرَةَ وَالنِّصْفَ لَيْلًا")
        self.assertEqual(normalize_text("الساعة 9:15 صباحا"),
                         "الساعة التَّاسِعَةَ وَالرُّبْعَ صباحا")   # 12-hour: unchanged

    def test_year_range_with_min_ila_is_genitive(self):
        self.assertEqual(normalize_text("من 2024 إلى 2026"),
                         "مِنْ عَامِ أَلْفَيْنِ وَأَرْبَعَةٍ وَعِشْرِينَ إِلَى عَامِ أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ")


class FrontEndV4Tests(unittest.TestCase):
    """Root causes fixed for FRONTEND_VERSION 4 (docs/dataset.md §6). Each case failed on v3."""

    def test_a_hijri_numeric_date_keeps_its_hijri_month(self):
        said = normalize_text("عِيدُ الْأَضْحَى يَوْمَ 10/12/1448هـ.")
        self.assertIn("الْعَاشِرِ مِنْ ذِي الْحِجَّةِ", said)
        self.assertNotIn("دِيسَمْبِرَ", said)
        self.assertIn("مِيلَادِيًّا", normalize_text("اُفْتُتِحَتِ الْجَامِعَةُ عَامَ 1957م."))

    def test_vowels_tell_a_verb_from_a_preposition_or_head_with_its_letters(self):
        self.assertIn("حَوِّلْ أَلْفَيْ دِرْهَمٍ", normalize_text("حَوِّلْ 2,000 دِرْهَمٍ إِلَى حِسَابِكَ."))
        self.assertIn("آخَرَ ثَلَاثَةُ رِيَالَاتٍ", normalize_text("عَمُولَةُ السَّحْبِ مِنْ صَرَّافِ بَنْكٍ آخَرَ 3 رِيَالَاتٍ."))
        self.assertIn("آخِرِ ثَلَاثَةِ", normalize_text("فِي آخِرِ 3 أَيَّامٍ"))

    def test_a_verb_with_its_subject_takes_the_number_as_object(self):
        self.assertIn("تَقْبَلُونَ مِئَةَ دِرْهَمٍ", normalize_text("هَلْ تَقْبَلُونَ 100 دِرْهَمٍ نَقْدًا؟"))
        self.assertIn("خَمْسِينَ رِيَالًا", normalize_text("أَعْطَيْتُ الْبَائِعَ 50 رِيَالًا."))
        # a three-letter noun in تْ is not a verb, and neither is a definite word
        self.assertIn("تِسْعُونَ دَقِيقَةً", normalize_text("وَقْتُ الْمُسَابَقَةِ 90 دَقِيقَةً."))
        self.assertIn("ثَلَاثُونَ دِينَارًا", normalize_text("سِعْرُ الْعِطْرِ فِي الْكُوَيْتِ 30 د.ك بَعْدَ الْخَصْمِ."))

    def test_a_dinar_has_a_thousand_fils(self):
        self.assertIn("دِينَارٌ وَاحِدٌ وَخَمْسُمِئَةِ فِلْسٍ", normalize_text("سِعْرُهُ 1.5 دِينَارٍ"))
        self.assertIn("وَمِئَتَيْنِ وَخَمْسِينَ فِلْسًا", normalize_text("دَفَعْتُ 2.250 د.ك"))
        self.assertIn("وَخَمْسُونَ فِلْسًا", normalize_text("سِعْرُهُ 12.50 دِرْهَمٍ"))       # a dirham has 100
        self.assertIn("فَاصِلَةُ تِسْعِمِئَةٍ", normalize_text("سِعْرُ اللِّتْرِ $3.999 الْيَوْمَ"))   # no 1000th of a dollar

    def test_24_7_is_round_the_clock_not_a_date(self):
        self.assertEqual(normalize_text("الْخِدْمَةُ مُتَاحَةٌ 24/7 طَوَالَ الْعَامِ."),
                         "الْخِدْمَةُ مُتَاحَةٌ عَلَى مَدَارِ السَّاعَةِ طَوَالَ الْعَامِ.")

    def test_a_preposition_is_never_a_counted_noun(self):
        self.assertEqual(normalize_text("عَرْضُ الْيَوْمِ 1+1 عَلَى كُلِّ الْعُطُورِ."),
                         "عَرْضُ الْيَوْمِ وَاحِدٌ زَائِدُ وَاحِدٍ عَلَى كُلِّ الْعُطُورِ.")

    def test_compound_ordinals_are_fixed_on_fatha(self):
        self.assertIn("الْخَامِسَ عَشَرَ مِنْ دِيسَمْبِرَ عَامَ", normalize_text("فِي 15/12/2026."))

    def test_the_word_before_a_number_decides_its_case(self):
        self.assertIn("عِنْدَ الْحَادِيَةَ عَشْرَةَ وَخَمْسٍ وَأَرْبَعِينَ دَقِيقَةً", normalize_text("تَصِلُ عِنْدَ 23:45."))
        self.assertIn("سِتَّةً وَخَمْسِينَ", normalize_text("يُسَاوِي 56 تَمَامًا."))
        self.assertIn("ثَلَاثِينَ ثَانِيَةً", normalize_text("اِنْتَظِرْ 30 ثَانِيَةً."))
        self.assertIn("لِمِئَةٍ وَثَمَانِينَ رَاكِبًا", normalize_text("تَتَّسِعُ لِـ180 رَاكِبًا."))
        self.assertIn("خَمْسَةً وَعِشْرِينَ", normalize_text("بَلَغَ الْمَجْمُوعُ 25."))         # the verb takes it as object

    def test_a_verb_earlier_in_the_clause_takes_the_number(self):
        self.assertIn("ثَلَاثَةَ مَلَايِينِ رِيَالٍ", normalize_text("بَلَغَتْ أَرْبَاحُ الشَّرِكَةِ 3 مَلَايِينِ رِيَالٍ."))

    def test_currency_words_with_tashkeel_take_their_coins(self):
        self.assertIn("أَلْفٌ وَمِئَتَانِ وَخَمْسُونَ رِيَالًا وَخَمْسٌ وَسَبْعُونَ هَلَلَةً",
                      normalize_text("رَصِيدُكَ الْحَالِيُّ 1,250.75 رِيَالًا."))

    def test_sterling_codes_and_abbreviations(self):
        self.assertIn("جُنَيْهًا إِسْتِرْلِينِيًّا", normalize_text("تُدْفَعُ £30 عَنْ كُلِّ حَقِيبَةٍ."))
        self.assertIn("رِيَالًا سُعُودِيًّا", normalize_text("الرَّسْمُ 25 SAR فَقَطْ."))
        self.assertIn("دِينَارًا كُوَيْتِيًّا", normalize_text("السِّعْرُ 99 د.ك الْيَوْمَ."))

    def test_symbols_units_and_degrees(self):
        self.assertIn("سِتُّونَ كِيلُومِتْرًا فِي السَّاعَةِ", normalize_text("السُّرْعَةُ 60 كم/س الْآنَ."))
        self.assertIn("مِئَةِ دَرَجَةٍ مِئَوِيَّةٍ", normalize_text("يَغْلِي عِنْدَ 100°C دَائِمًا."))
        self.assertIn("ثَلَاثُ دَرَجَاتٍ تَحْتَ الصِّفْرِ", normalize_text("الْحَرَارَةُ -3° الْآنَ."))
        self.assertIn("نَجْمَة, مِئَةٌ, مُرَبَّعْ", normalize_text("اُطْلُبْ *100# الْآنَ."))
        self.assertIn("آتْ", normalize_text("رَاسِلْنَا عَلَى support@shop.com الْيَوْمَ."))

    def test_acronyms_codes_formulas(self):
        self.assertIn("إِسْ إِمْ إِسْ", normalize_text("رِسَالَةُ SMS وَصَلَتْ."))
        self.assertIn("إِسْ فِي وَاحِد صِفْر اِثْنَان أَرْبَعَة", normalize_text("الرِّحْلَةُ SV1024 الْيَوْمَ."))
        self.assertIn("إِيتْشْ تُو أُو", normalize_text("الْمَاءُ H2O دَائِمًا."))
        self.assertIn("فَايْفْ جِي", normalize_text("شَبَكَةُ 5G سَرِيعَةٌ."))
        self.assertEqual(normalize_text("XD"), "XD")                               # a face, not an acronym

    def test_article_before_a_latin_word_and_hyphen_before_digits(self):
        self.assertIn("الدَّاتَا", normalize_text("رَصِيدُكَ مِنَ الـ data قَلِيلٌ."))
        self.assertIn("كُوفِيدْ تِسْعَةَ عَشَرَ", normalize_text("أَزْمَةُ COVID-19 انْتَهَتْ."))

    def test_arabic_abbreviations_only_as_whole_words(self):
        self.assertIn("الدُّكْتُورُ خَالِدٌ", normalize_text("د. خَالِدٌ هُنَا."))
        self.assertIn("إِلَى آخِرِهِ", normalize_text("نَبِيعُ الْخُضَارَ إلخ."))
        self.assertEqual(normalize_text("قُطَّاعُ الخِدْمَةِ"), "قُطَّاعُ الخِدْمَةِ")   # الخ + mark is the article

    def test_رقم_after_a_thing_is_an_id_after_a_person_a_rank(self):
        self.assertIn("خَمْسَة ثَلَاثَة ثَمَانِيَة", normalize_text("شَحْنُ الطَّلَبِ رَقْمِ 538210 الْيَوْمَ."))
        self.assertIn("رَقْمُ أَلْفٍ", normalize_text("أَنْتَ الزَّبُونُ رَقْمُ 1000 الْيَوْمَ."))

    def test_a_numbered_noun_takes_an_ordinal_unless_it_counts(self):
        self.assertIn("الْفَصْلَ الرَّابِعَ", normalize_text("اِقْرَأِ الْفَصْلَ 4 الْآنَ."))
        self.assertIn("الْقَرْنِ الْحَادِي وَالْعِشْرِينَ", normalize_text("فِي الْقَرْنِ الـ21 نَعِيشُ."))
        self.assertIn("خَمْسٌ وَعِشْرُونَ طَالِبَةً", normalize_text("فِي الصَّفِّ 25 طَالِبَةً."))

    def test_hours_marked_by_the_writer(self):
        self.assertIn("التَّاسِعَةَ صَبَاحًا", normalize_text("يَفْتَحُ 9 ص وَيُغْلِقُ 11 م."))
        self.assertIn("الْحَادِيَةَ عَشْرَةَ مَسَاءً", normalize_text("يَفْتَحُ 9 ص وَيُغْلِقُ 11 م."))
        self.assertIn("الْعَاشِرَةِ وَالنِّصْفِ صَبَاحًا", normalize_text("فِي 10:30 AM نَبْدَأُ."))
        self.assertNotIn("َبَاحًا َبَاحًا", normalize_text("أَبْوَابَهُ 8:00 صَبَاحًا"))   # the ص of صباحا is no marker
        self.assertIn("مِنَ التَّاسِعَةِ صَبَاحًا إِلَى الْخَامِسَةِ عَصْرًا", normalize_text("الْعَمَلُ 9:00-17:00 يَوْمِيًّا."))


class PercentRangeTests(unittest.TestCase):
    def test_huge_percent_in_a_transcript_does_not_crash_scoring(self):
        self.assertIsInstance(scoring_text("سَمِعْتُ 9999999999999% فِي التَّسْجِيلِ."), str)


class PhonemizerV4Tests(unittest.TestCase):
    def phones(self, text):
        return " ".join(s for s in phonemize(text).symbols if s not in ("<bos>", "<eos>", "<sp>"))

    def test_wasl_alif_with_its_kasra_after_a_proclitic_is_silent(self):
        self.assertEqual(self.phones("وَاِثْنَا عَشَرَ"), self.phones("وَاثْنَا عَشَرَ"))

    def test_two_sukuns_meeting_take_a_helping_vowel(self):
        self.assertEqual(self.phones("أَيْ الصِّفَاتِ"), self.phones("أَيِ الصِّفَاتِ"))
        self.assertEqual(self.phones("مِنْ الْبَيْتِ"), self.phones("مِنَ الْبَيْتِ"))
        self.assertEqual(self.phones("عَلَيْهِمْ الدَّرْسُ"), self.phones("عَلَيْهِمُ الدَّرْسُ"))
