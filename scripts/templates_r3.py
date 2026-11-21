"""Round-3 structured sentences (Abdullah, 2026-11-21: "amounts with decimals and time and dates
(also Arabic calendars) and datetimes"). Carriers are fully vocalized; the slot is written in
digits and read by the front end (FRONTEND_VERSION 3: currency words with subunits, 24-hour
part of day, date + السَّاعَةَ + time, من/إلى year ranges in the genitive).
"""

import random

from build_corpus import HIJRI_MONTHS

# The front end reads an amount in the nominative (it has no case context), so every money slot
# sits where the nominative is right: subject or predicate. (2026-11-21: "دَفَعْتُ ثَلَاثَةُ" and
# "بِمَبْلَغِ اِثْنَا عَشَر" were wrong-case carriers.)
MONEY = [
    "سِعْرُ الْحَقِيبَةِ بَعْدَ الْخَصْمِ {M}.",
    "ثَمَنُ التَّذْكِرَةِ {M}.",
    "رَصِيدُكَ الْحَالِيُّ {M}.",
    "الْمَبْلَغُ الْمَخْصُومُ مِنْ حِسَابِكَ {M}.",
    "قِيمَةُ الْفَاتُورَةِ هَذَا الشَّهْرِ {M}.",
    "الْمَبْلَغُ الْمُسْتَرَدُّ {M}، وَيَصِلُ خِلَالَ أَيَّامِ الْعَمَلِ الْقَادِمَةِ.",
    "رَسْمُ الْخِدْمَةِ لِكُلِّ طَلَبٍ {M}.",
    "ثَمَنُ الْكِتَابَيْنِ مَعًا {M}.",
    "الْحَدُّ الْأَدْنَى لِلطَّلَبِ {M}.",
    "قِيمَةُ الْحَوَالَةِ الْوَارِدَةِ {M}.",
    "تَكْلِفَةُ الشَّحْنِ إِلَى مَدِينَتِكَ {M}.",
    "مَجْمُوعُ مَبِيعَاتِ الْيَوْمِ {M}.",
    "بَقِيَ فِي الْمَحْفَظَةِ {M}.",
    "يَتَبَقَّى عَلَيْكَ {M} فَقَطْ.",
]
PERCENT = [
    "اِرْتَفَعَتْ نِسْبَةُ النَّجَاحِ إِلَى {R} هَذَا الْعَامَ.",
    "يَحْصُلُ الْأَعْضَاءُ عَلَى خَصْمٍ بِنِسْبَةِ {R}.",
    "اِنْخَفَضَ سِعْرُ الذَّهَبِ بِنِسْبَةِ {R} خِلَالَ الْأُسْبُوعِ.",
    "بَلَغَتْ نِسْبَةُ الرُّطُوبَةِ {R} صَبَاحَ الْيَوْمِ.",
    "نَمَا الِاقْتِصَادُ بِنِسْبَةِ {R} فِي الرُّبْعِ الْأَخِيرِ.",
    "اِكْتَمَلَ تَحْمِيلُ الْمَلَفِّ بِنِسْبَةِ {R}.",
]
TEMPERATURE = [
    "سَجَّلَتْ دَرَجَةُ الْحَرَارَةِ {T} دَرَجَةً مِئَوِيَّةً ظُهْرَ الْيَوْمِ.",
    "اِرْتَفَعَتْ حَرَارَةُ الطِّفْلِ إِلَى {T} دَرَجَةً، فَأَعْطَاهُ الطَّبِيبُ دَوَاءً.",
    "يُتَوَقَّعُ أَنْ تَنْخَفِضَ الْحَرَارَةُ لَيْلًا إِلَى {T} دَرَجَةً.",
    "تُحْفَظُ الْأَدْوِيَةُ فِي دَرَجَةِ حَرَارَةٍ لَا تَتَجَاوَزُ {T} دَرَجَةً.",
    "بَلَغَتْ حَرَارَةُ مِيَاهِ الْبَحْرِ {T} دَرَجَةً مِئَوِيَّةً.",
]
CLOCK24 = [
    "تُقْلِعُ الطَّائِرَةُ السَّاعَةَ {K} مِنَ الصَّالَةِ الثَّانِيَةِ.",
    "يَبْدَأُ الْبَثُّ الْمُبَاشِرُ السَّاعَةَ {K}.",
    "مَوْعِدُ تَسْلِيمِ الطَّلَبِ قَبْلَ السَّاعَةِ {K}.",
    "يُغْلِقُ الْمَتْجَرُ أَبْوَابَهُ السَّاعَةَ {K} يَوْمِيًّا.",
    "وَصَلَ الْقِطَارُ إِلَى الْمَحَطَّةِ السَّاعَةَ {K}.",
    "حُدِّدَ مَوْعِدُ الِاجْتِمَاعِ السَّاعَةَ {K} بِتَوْقِيتِ مَكَّةَ.",
    "تَنْتَهِي صَلَاحِيَةُ الرَّمْزِ السَّاعَةَ {K}.",
    "يُفْتَحُ بَابُ التَّسْجِيلِ السَّاعَةَ {K} وَيُغْلَقُ بَعْدَ سَاعَتَيْنِ.",
]
DATE = [
    "وُلِدَتْ رِيمُ فِي {D}.",
    "يَنْتَهِي الْعَرْضُ فِي {D}.",
    "صَدَرَتِ الْفَاتُورَةُ بِتَارِيخِ {D}.",
    "تَمَّ تَمْدِيدُ الْمُهْلَةِ حَتَّى {D}.",
    "يُعْقَدُ الْمُؤْتَمَرُ فِي {D} بِقَاعَةِ الْمَدِينَةِ.",
    "اِنْتَهَتْ صَلَاحِيَةُ بِطَاقَتِكَ فِي {D}.",
    "اِفْتُتِحَ الْمَتْحَفُ لِلزُّوَّارِ فِي {D}.",
    "يَبْدَأُ دَوَامُ الْمَدَارِسِ فِي {D}.",
]
HIJRI = [
    "يَبْدَأُ صِيَامُ شَهْرِ رَمَضَانَ فِي {H}.",
    "صَدَرَ الْقَرَارُ الْوِزَارِيُّ بِتَارِيخِ {H}.",
    "تُوُفِّيَ الْعَالِمُ الْجَلِيلُ فِي {H}.",
    "يُقَامُ حَفْلُ التَّخَرُّجِ يَوْمَ {H}.",
    "تَمَّ تَوْقِيعُ الِاتِّفَاقِيَّةِ فِي {H}.",
    "وَصَلَ الْوَفْدُ إِلَى مَكَّةَ فِي {H}.",
]
DATETIME = [
    "مَوْعِدُكَ مَعَ الطَّبِيبِ فِي {X}.",
    "تَبْدَأُ الْمُبَارَاةُ فِي {X} عَلَى الْمَلْعَبِ الرَّئِيسِ.",
    "سُجِّلَ دُخُولُكَ إِلَى الْحِسَابِ فِي {X}.",
    "تَمَّ شَحْنُ طَلَبِكَ فِي {X}.",
    "آخِرُ مَوْعِدٍ لِلتَّقْدِيمِ فِي {X}.",
    "وَصَلَتْ رِسَالَتُكَ إِلَى الدَّعْمِ الْفَنِّيِّ فِي {X}.",
    "يُقْلِعُ الطَّيْرَانُ الْمُبَاشِرُ فِي {X}.",
    "اِنْقَطَعَ التَّيَّارُ الْكَهْرَبَائِيُّ فِي {X} لِمُدَّةِ سَاعَةٍ.",
]
YEAR_RANGE = [
    "عَمِلَ أَبِي فِي التَّدْرِيسِ مِنْ {Y}.",
    "اِسْتَمَرَّتِ الدِّرَاسَةُ فِي الْجَامِعَةِ مِنْ {Y}.",
    "تَضَاعَفَ عَدَدُ السُّكَّانِ مِنْ {Y}.",
    "سَكَنَتِ الْعَائِلَةُ فِي الْقَرْيَةِ مِنْ {Y}.",
    "تَوَلَّى الْإِدَارَةَ مِنْ {Y}.",
]

CURRENCIES = ("ريال", "دولار", "درهم", "دينار", "جنيه", "يورو")


def _money(r):
    whole = r.choice((r.randrange(1, 11), r.randrange(11, 100), r.randrange(100, 1000), r.randrange(1000, 100000)))
    cents = r.choice((None, None, r.randrange(1, 20) * 5, r.randrange(1, 100)))
    amount = f"{whole:,}" if whole >= 10000 else str(whole)
    return f"{amount}.{cents:02d} {r.choice(CURRENCIES)}" if cents else f"{amount} {r.choice(CURRENCIES)}"


def _percent(r):
    return r.choice((f"{r.randrange(1, 100)}%", f"{r.randrange(0, 60)}.{r.randrange(1, 10)}%"))


def _temperature(r):
    return f"{r.randrange(2, 48)}.{r.randrange(1, 10)}"


def _clock24(r):
    return f"{r.choice((r.randrange(13, 24), r.randrange(0, 4), r.randrange(5, 12))):02d}:{r.choice((0, 15, 30, 45, r.randrange(1, 60))):02d}"


def _date(r):
    day, month, year = r.randrange(1, 29), r.randrange(1, 13), r.randrange(1990, 2031)
    return f"{day:02d}/{month:02d}/{year}" if r.random() < 0.5 else f"{year}-{month:02d}-{day:02d}"


def _hijri(r):
    return f"{r.randrange(1, 30)} {r.choice(HIJRI_MONTHS)} {r.randrange(1400, 1451)}هـ"


def _datetime(r):
    return f"{r.randrange(2024, 2029)}-{r.randrange(1, 13):02d}-{r.randrange(1, 29):02d} " + _clock24(r)


def _years(r):
    first = r.randrange(1950, 2020)
    return f"{first} إِلَى {r.randrange(first + 1, min(first + 40, 2027))}"


PLAN = [("money", MONEY, "M", _money, 0.25), ("clock", CLOCK24, "K", _clock24, 0.15),
        ("datetime", DATETIME, "X", _datetime, 0.15), ("date", DATE, "D", _date, 0.15),
        ("date", HIJRI, "H", _hijri, 0.10), ("percent", PERCENT, "R", _percent, 0.08),
        ("temperature", TEMPERATURE, "T", _temperature, 0.07), ("year_range", YEAR_RANGE, "Y", _years, 0.05)]


def templated_r3(count, seed):
    r = random.Random(seed)
    rows = []
    for category, carriers, slot, fill, share in PLAN:
        for _ in range(round(count * share)):
            rows.append((category, r.choice(carriers).replace("{" + slot + "}", fill(r))))
    return rows
