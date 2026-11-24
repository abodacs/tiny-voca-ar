"""Arabic front end: tashkeel -> phonemes. Pure rules, nothing to install."""

import unittest

from tiny_voca.config import Config
from tiny_voca.text import (BOS, EOS, PHONES, SP, SYMBOLS, SYMBOL_TO_ID, VOICELESS, VOWEL_SET, NothingToPronounce,
                            frontend_fingerprint, needs_tashkeel, normalize_text, number_words, phonemize, stress_levels,
                            strip_tashkeel, word_phones)


def said(text, **options):
    """The phonemes of ``text`` as one string, the stressed vowel marked."""
    result = phonemize(text, **options)
    return " ".join(s + ("ˈ" if level else "") for s, level in zip(result.symbols[1:-1], result.stress[1:-1]))


def word(text, initial=True, pausal=False):
    return " ".join(word_phones(text, initial, pausal)[0])


class InventoryTests(unittest.TestCase):
    def test_inventory_is_stable(self):
        self.assertEqual(len(SYMBOLS), 79)
        self.assertEqual(len(set(SYMBOLS)), len(SYMBOLS))
        self.assertEqual(Config().vocab_size, len(SYMBOLS))
        self.assertEqual(len(PHONES), 28 * 2 + 6)
        self.assertEqual(SYMBOLS[:5], ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>"))
        self.assertEqual((SYMBOL_TO_ID["ʔ"], SYMBOL_TO_ID["ʔː"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["uː"]), (17, 45, 73, 78))
        self.assertTrue(VOICELESS < set(PHONES) and not VOICELESS & VOWEL_SET)
        self.assertEqual(len(frontend_fingerprint()), 64)


class WordTests(unittest.TestCase):
    def test_vowels_long_vowels_and_diphthongs(self):
        for text, expected in (("كَتَبَ", "k a t a b a"), ("كِتَابٌ", "k i t aː b u n"), ("نُورٍ", "n uː r i n"), ("كَبِيرًا", "k a b iː r a n"),
                               ("يَوْم", "j a w m"), ("بَيْت", "b a j t"), ("قَالُوا", "q aː l uː"), ("رَمَوْا", "r a m a w"),
                               ("دَعَا", "d a ʕ aː"), ("عَلَى", "ʕ a l aː"), ("هُدًى", "h u d a n"), ("فِي", "f iː"), ("آمَنَ", "ʔ aː m a n a"),
                               ("سُؤَال", "s u ʔ aː l"), ("شَيْءٍ", "ʃ a j ʔ i n"), ("مِائَة", "m i ʔ a"), ("وَلَدٌ", "w a l a d u n"),
                               ("يَكْتُبُ", "j a k t u b u"), ("جَوَاب", "dʒ a w aː b")):
            self.assertEqual(word(text), expected, text)

    def test_shadda_is_one_long_consonant(self):
        for text, expected in (("مُدَرِّسٌ", "m u d a rː i s u n"), ("قُوَّة", "q u wː a"), ("حَيَّ", "ħ a jː a"), ("دَابَّة", "d aː bː a"),
                               ("الضَّالِّينَ", "ʔ a dˤː aː lː iː n a")):
            self.assertEqual(word(text), expected, text)

    def test_the_article(self):
        self.assertEqual(word("الْقَمَرُ"), "ʔ a l q a m a r u")
        self.assertEqual(word("الشَّمْسُ"), "ʔ a ʃː a m s u")                  # sun letter: the lam is silent
        self.assertEqual(word("الشمس"), "ʔ a ʃː m s")                          # the same without marks
        self.assertEqual(word("الْقَمَرُ", initial=False), "l q a m a r u")     # hamzat al-wasl inside a breath group
        self.assertEqual(word("وَالْقَمَرِ"), "w a l q a m a r i")
        self.assertEqual(word("وَالشَّمْسِ"), "w a ʃː a m s i")
        self.assertEqual(word("بِالْبَيْتِ"), "b i l b a j t i")
        self.assertEqual(word("لِلشَّمْسِ"), "l i ʃː a m s i")
        self.assertEqual(word("وَاحِدٌ"), "w aː ħ i d u n")                     # a long a, not an article
        self.assertEqual(word("وَالِدٌ"), "w aː l i d u n")

    def test_hamzat_al_wasl(self):
        self.assertEqual(word("اسْتَمَعَ"), "ʔ i s t a m a ʕ a")
        self.assertEqual(word("اكْتُبْ"), "ʔ u k t u b")                         # damma on the third letter
        self.assertEqual(word("اِسْم", initial=False), "s m")
        self.assertEqual(word("بِاسْمِ"), "b i s m i")
        self.assertEqual(word("فَاسْتَمَعَ"), "f a s t a m a ʕ a")
        self.assertEqual(word_phones("الْبَيْت", False, False)[1:], (True, False))
        self.assertEqual(word_phones("الْبَيْت", True, False)[1:], (False, True))

    def test_words_spelled_without_their_long_a(self):
        for text, expected in (("هَذَا", "h aː ð aː"), ("هَذِهِ", "h aː ð i h i"), ("ذَلِكَ", "ð aː l i k a"), ("وَهَذَا", "w a h aː ð aː"),
                               ("كَذَلِكَ", "k a ð aː l i k a"), ("هَؤُلَاءِ", "h aː ʔ u l aː ʔ i"), ("أُولَئِكَ", "ʔ u l aː ʔ i k a"),
                               ("لَكِنْ", "l aː k i n"), ("وَلَكِنَّهُ", "w a l aː k i nː a h u"), ("اللَّهُ", "ʔ a lː aː h u"),
                               ("لِلَّهِ", "l i lː aː h i"), ("بِاللَّهِ", "b i lː aː h i"), ("الرَّحْمَنِ", "ʔ a rː a ħ m aː n i"),
                               ("إِلَهٌ", "ʔ i l aː h u n"), ("هٰذَا", "h aː ð aː"), ("عَمْرٌو", "ʕ a m r u n")):
            self.assertEqual(word(text), expected, text)

    def test_pausal_forms(self):
        for text, expected in (("كَتَبَ", "k a t a b"), ("كِتَابٌ", "k i t aː b"), ("كِتَابٍ", "k i t aː b"), ("كِتَابًا", "k i t aː b aː"),
                               ("مَسَاءً", "m a s aː ʔ aː"), ("مَدْرَسَةٌ", "m a d r a s a"), ("مَدْرَسَةً", "m a d r a s a"),
                               ("حَيَاةِ", "ħ a j aː"), ("هُدًى", "h u d aː"), ("كِتَابُهُ", "k i t aː b u h"), ("هُوَ", "h u w a"),
                               ("لَكَ", "l a k a"), ("قَالَ", "q aː l"), ("حَارٌّ", "ħ aː rː"), ("دَعَا", "d a ʕ aː"), ("يَمْشِي", "j a m ʃ iː")):
            self.assertEqual(word(text, pausal=True), expected, text)
        self.assertEqual(word("مَدْرَسَةُ"), "m a d r a s a t u")               # spoken in context
        self.assertEqual(word("مَدْرَسَة"), "m a d r a s a")                    # no mark on it: silent

    def test_careless_tashkeel_is_read_as_meant(self):
        """Spellings found in the Arabic Speech Corpus transcripts and in machine tashkeel."""
        for text, expected in (("الَّذِي", "ʔ a lː a ð iː"), ("الَّتِي", "ʔ a lː a t iː"),      # the article, not a verb's hamza
                               ("مُتَفَوِّقَاً", "m u t a f a wː i q a n"),                       # fatha and tanwin both written
                               ("عِلْمِيّاً", "ʕ i l m i jː a n"), ("عَلىَ", "ʕ a l aː"),
                               ("وشَمِلَ", "w a ʃ a m i l a"), ("والْأَرْضِ", "w a l ʔ a r dˤ i"),    # the conjunction left bare
                               ("بالْبَيْتِ", "b i l b a j t i"), ("واحِدٌ", "w aː ħ i d u n"),
                               ("الْمِصْرِيّينَ", "ʔ a l m i sˤ r i jː iː n a"),                   # no kasra after the shadda
                               ("الطَّائِفِيّْ", "ʔ a tˤː aː ʔ i f i jː"),
                               ("الْرَّسَائِلِ", "ʔ a rː a s aː ʔ i l i"), ("الْجَّلِيدِ", "ʔ a dʒː a l iː d i")):   # a sukun on the silent lam
            self.assertEqual(word(text), expected, text)

    def test_letters_of_other_alphabets_and_marks_without_sound(self):
        self.assertEqual(normalize_text("كـــتاب"), "كتاب")
        self.assertEqual(word(normalize_text("گپ")), "k b")
        self.assertEqual(strip_tashkeel("كِتَابٌ"), "كتاب")


class StressTests(unittest.TestCase):
    def test_stress_follows_syllable_weight(self):
        def stressed(phones, article=False):
            phones = phones.split()
            return " ".join(p + ("ˈ" if level else "") for p, level in zip(phones, stress_levels(phones, article)))
        self.assertEqual(stressed("k i t aː b"), "k i t aːˈ b")                 # superheavy last syllable
        self.assertEqual(stressed("k a t a b t"), "k a t aˈ b t")
        self.assertEqual(stressed("m u d a rː i s"), "m u d aˈ rː i s")         # heavy syllable before the last
        self.assertEqual(stressed("j a k t u b u"), "j aˈ k t u b u")
        self.assertEqual(stressed("k a t a b a"), "k aˈ t a b a")               # third from the end
        self.assertEqual(stressed("k a t a b"), "k aˈ t a b")
        self.assertEqual(stressed("f iː"), "f iː")                              # particles stay unstressed
        self.assertEqual(stressed("m i n"), "m i n")
        self.assertEqual(stressed("b a j t"), "b aˈ j t")
        self.assertEqual(stressed("ʔ a l w a l a d", article=True), "ʔ a l w aˈ l a d")
        self.assertEqual(stressed("t"), "t")


class UtteranceTests(unittest.TestCase):
    def test_a_sentence(self):
        self.assertEqual(said("بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ."),
                         "b iˈ s m i <sp> lː aːˈ h i <sp> rː a ħ m aːˈ n i <sp> rː a ħ iːˈ m .")
        result = phonemize("هَلْ كَتَبُوا الدَّرْسَ؟")
        self.assertEqual(result.symbols, (BOS, "h", "a", "l", SP, "k", "a", "t", "a", "b", "u", SP, "dː", "a", "r", "s", "?", EOS))
        self.assertEqual(result.ids, tuple(SYMBOL_TO_ID[s] for s in result.symbols))
        self.assertEqual(len(result.stress), len(result))
        self.assertEqual(result.unknown, ())

    def test_a_long_vowel_is_short_before_a_silent_hamzat_al_wasl(self):
        self.assertEqual(said("فِي الْبَيْتِ"), "f i <sp> l b aˈ j t")
        self.assertEqual(said("إِلَى الْمَدْرَسَةِ"), "ʔ iˈ l a <sp> l m aˈ d r a s a")
        self.assertEqual(said("فِي بَيْتٍ"), "f iː <sp> b aˈ j t")

    def test_pausal_form_only_before_a_pause(self):
        self.assertEqual(said("كِتَابٌ جَدِيدٌ، وَقَلَمٌ."), "k i t aːˈ b u n <sp> dʒ a d iːˈ d , w aˈ q a l a m .")   # the rules do not know وَ is a proclitic
        self.assertEqual(said("كِتَابٌ جَدِيدٌ", pausal=False), "k i t aːˈ b u n <sp> dʒ a d iːˈ d u n")
        self.assertEqual(said("قَالَ: «نَعَمْ.»"), 'q aːˈ l : " n aˈ ʕ a m . "')
        self.assertEqual(said("(الْبَيْتُ) كَبِيرٌ"), "( ʔ a l b aˈ j t u ) k a b iːˈ r")   # a bracket is no pause

    def test_the_article_is_spoken_after_a_pause(self):
        self.assertEqual(said("نَعَمْ. الْبَيْتُ هُنَا!"), "n aˈ ʕ a m . ʔ a l b aˈ j t u <sp> h uˈ n aː !")

    def test_marks(self):
        self.assertEqual(said("مَاذَا؟؟ نَعَمْ!!"), "m aːˈ ð aː ? n aˈ ʕ a m !")
        self.assertEqual(said("نَعَمْ... لَا"), "n aˈ ʕ a m … l aː")
        self.assertEqual(said("نَعَمْ؛ لَا"), "n aˈ ʕ a m ; l aː")

    def test_numbers(self):
        for number, expected in ((0, "صِفْر"), (7, "سَبْعَة"), (10, "عَشَرَة"), (11, "أَحَدَ عَشَر"), (20, "عِشْرُون"), (21, "وَاحِد وَعِشْرُون"),
                                 (100, "مِئَة"), (125, "مِئَة وَخَمْسَة وَعِشْرُون"), (200, "مِئَتَان"), (1000, "أَلْف"), (2000, "أَلْفَان"),
                                 (3000, "ثَلَاثَةُ آلَاف"), (15000, "خَمْسَةَ عَشَر أَلْف"), (2026, "أَلْفَان وَسِتَّة وَعِشْرُون"),
                                 (1000000, "مِلْيُون"), (5000000, "خَمْسَةُ مَلَايِين")):
            self.assertEqual(number_words(number), expected, number)
        self.assertEqual(said("عِنْدِي 3 كُتُبٍ"), said("عِنْدِي ثَلَاثَةُ كُتُبٍ"))
        self.assertEqual(said("عِنْدِي ٣ كُتُبٍ"), said("عِنْدِي 3 كُتُبٍ"))
        self.assertEqual(said("1,250"), said("أَلْفٌ وَمِئَتَانِ وَخَمْسُونَ"))
        self.assertEqual(said("3.5"), said("ثَلَاثَةٌ فَاصِلَةُ خَمْسَةٍ"))
        self.assertEqual(said("50%"), said("خَمْسُونَ بِالْمِئَةِ"))
        with self.assertRaises(ValueError):
            number_words(10 ** 12)

    def test_other_scripts_are_reported_and_skipped(self):
        result = phonemize("هَذَا Linux جَدِيدٌ")
        self.assertEqual(result.unknown, ("Linux",))
        self.assertNotIn("<unk>", result.symbols)
        for text in ("Hello there.", "...", "😀"):
            with self.assertRaises(NothingToPronounce):
                phonemize(text)
        with self.assertRaises(ValueError):
            phonemize("  ")

    def test_scoring_text(self):
        from tiny_voca.text import scoring_text
        self.assertEqual(scoring_text("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ!"), "ذهب الولد الي المدرسه")
        self.assertEqual(scoring_text("أَحْمَدُ، آمَنَ؛ سُؤَالٌ وَشَيْءٌ"), scoring_text("احمد امن سوال وشيء"))
        self.assertEqual(scoring_text("عِنْدِي ٣ كُتُبٍ"), scoring_text("عندي 3 كتب"))
        self.assertEqual(scoring_text("عِنْدِي 3 كُتُبٍ"), "عندي ثلاثه كتب")
        # What Whisper wrote for clips of "340 مِتْرًا" and "12 قَلَمًا": other spellings of the same words.
        self.assertEqual(scoring_text("يَبْلُغُ طُولُ الْجِسْرِ 340 مِتْرًا."), scoring_text("يبلغ طول الجسر ثلاثمائة وأربعون متراً."))
        self.assertEqual(scoring_text("اِشْتَرَيْتُ 3 كُتُبٍ وَ 12 قَلَمًا."), scoring_text("اشتريت ثلاثة كتب واثنى عشر قلماً."))
        self.assertEqual(scoring_text("... !"), "")

    def test_needs_tashkeel(self):
        self.assertTrue(needs_tashkeel("ذهب الولد إلى المدرسة"))
        self.assertTrue(needs_tashkeel("ذهب الولدُ إلى المدرسة"))
        self.assertFalse(needs_tashkeel("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ"))
        self.assertFalse(needs_tashkeel("Hello"))


if __name__ == "__main__":
    unittest.main()
