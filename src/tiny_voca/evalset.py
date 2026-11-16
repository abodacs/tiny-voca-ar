"""The fixed listening and scoring set: what every teacher and every checkpoint is asked to read.

Seven kinds of text, because a voice fails differently on each: a short reply
has no room to hide a bad start or ending; a medium sentence shows ordinary
rhythm; a long text of several sentences shows whether the voice holds up and
how sentences are joined; numbers go through the number reader (dates, clock
times, money, per cent) before they reach the voice; a question needs its own
melody; the "arabic" sentences are dense with what is hard in Arabic (the
emphatics, the throat sounds, qaf against kaf, doubling, the article before sun
and moon letters, tanwin); "code_switch" puts words in Latin letters inside
Arabic sentences, the last one a word the lexicon does not know, which must be
skipped and reported, never guessed. None of these sentences may ever be put
in the training text.

Minimal pairs have their own sets in ``tiny_voca.harakat``: ``GROUPS`` (the
same letters, other marks) and ``SOUND_GROUPS`` (one consonant or one length).
"""

CASES = (
    ("short", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ."),
    ("short", "شُكْرًا لَكَ، إِلَى اللِّقَاءِ."),
    ("short", "نَعَمْ، هَذَا صَحِيحٌ."),
    ("medium", "يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ."),
    ("medium", "وَصَلَتِ الطَّائِرَةُ فِي مَوْعِدِهَا، وَكَانَ الْمُسَافِرُونَ سُعَدَاءَ بِالْعَوْدَةِ إِلَى بُيُوتِهِمْ."),
    ("medium", "أَرْسَلْتُ إِلَيْكَ الْمِلَفَّ قَبْلَ سَاعَةٍ، فَأَخْبِرْنِي إِنْ لَمْ يَصِلْ."),
    ("long", "قَبْلَ أَنْ نَبْدَأَ الْمُرَاجَعَةَ، دَعُونِي أُلَخِّصْ أَهَمَّ مَا جَاءَ فِي اجْتِمَاعِ الْأَمْسِ. "
             "اِتَّفَقَ الْفَرِيقُ عَلَى تَأْجِيلِ الْإِصْدَارِ أُسْبُوعًا وَاحِدًا، لِأَنَّ نَمُوذَجَ الْكَلَامِ الْجَدِيدَ مَا زَالَ يَحْتَاجُ إِلَى اخْتِبَارَاتٍ أَكْثَرَ "
             "عَلَى الْأَجْهِزَةِ الْبَطِيئَةِ. بَعْدَ ذَلِكَ، سَنَجْمَعُ آرَاءَ الْمُسْتَخْدِمِينَ الْأَوَائِلِ، وَنُقَرِّرُ أَيَّ الْمَزَايَا تَبْقَى فِي النُّسْخَةِ النِّهَائِيَّةِ."),
    ("long", "تَقَعُ الْمَكْتَبَةُ الْجَدِيدَةُ فِي وَسَطِ الْمَدِينَةِ، قُرْبَ الْحَدِيقَةِ الْعَامَّةِ. "
             "تَفْتَحُ أَبْوَابَهَا كُلَّ يَوْمٍ مِنَ الصَّبَاحِ حَتَّى الْمَسَاءِ، وَتُقَدِّمُ لِزُوَّارِهَا آلَافَ الْكُتُبِ فِي الْعُلُومِ وَالْآدَابِ. "
             "وَفِي نِهَايَةِ كُلِّ أُسْبُوعٍ، تُنَظِّمُ لِقَاءً مَفْتُوحًا مَعَ أَحَدِ الْكُتَّابِ."),
    ("long", "بَدَأَ الْمَشْرُوعُ قَبْلَ ثَلَاثِ سَنَوَاتٍ بِفَرِيقٍ صَغِيرٍ مِنَ الْمُهَنْدِسِينَ. "
             "فِي الْبِدَايَةِ، وَاجَهَ الْفَرِيقُ صُعُوبَاتٍ كَثِيرَةً، لَكِنَّهُ لَمْ يَتَوَقَّفْ عَنِ الْعَمَلِ. "
             "وَالْيَوْمَ، يَسْتَخْدِمُ الْمَلَايِينُ مِنَ النَّاسِ مَا صَنَعُوهُ فِي حَيَاتِهِمُ الْيَوْمِيَّةِ."),
    ("numbers", "مَوْعِدُكَ يَوْمَ 14 مَارِسَ السَّاعَةَ 3:45 مَسَاءً، وَالتَّكْلِفَةُ الْإِجْمَالِيَّةُ $1,280.50 شَامِلَةً ضَرِيبَةً نِسْبَتُهَا 19%."),
    ("numbers", "فِي الْمَدْرَسَةِ 350 طَالِبًا وَ 28 مُعَلِّمًا."),
    ("numbers", "اِرْتَفَعَتِ الْأَسْعَارُ بِنِسْبَةِ 7.5% هَذَا الْعَامَ."),
    ("question", "هَلْ تُرِيدُ أَنْ أَحْجِزَ طَاوِلَةً لِثَمَانِيَةِ أَشْخَاصٍ، أَمْ أَنْتَظِرُ حَتَّى تَسْأَلَ أَصْدِقَاءَكَ؟"),
    ("question", "مَتَى تَصِلُ الطَّائِرَةُ الْقَادِمَةُ مِنَ الْقَاهِرَةِ؟"),
    ("question", "لِمَاذَا لَمْ تُخْبِرْنِي بِذَلِكَ مِنْ قَبْلُ؟"),
    ("arabic", "طَلَبَ الضَّابِطُ مِنَ الصَّيَّادِ أَنْ يُظْهِرَ بِطَاقَتَهُ."),
    ("arabic", "عَادَ الْحَاجُّ مِنْ رِحْلَتِهِ إِلَى مَكَّةَ مَعَ أَهْلِهِ وَأَحْبَابِهِ."),
    ("arabic", "قَرَأَ الْقَاضِي الْقَرَارَ، ثُمَّ كَتَبَ كَلِمَةً قَصِيرَةً."),
    ("arabic", "الشَّمْسُ وَالْقَمَرُ وَالنُّجُومُ وَالْأَرْضُ آيَاتٌ لِلنَّاظِرِينَ."),
    ("arabic", "رَأَيْتُ رَجُلًا كَرِيمًا يَحْمِلُ كِتَابًا قَدِيمًا."),
    ("arabic", "غَرَّدَ الطَّائِرُ فَوْقَ غُصْنِ الشَّجَرَةِ الْخَضْرَاءِ."),
    ("code_switch", "أَرْسِلْ لِي الْمِلَفَّ عَلَى WhatsApp قَبْلَ الِاجْتِمَاعِ."),
    ("code_switch", "اِبْحَثْ عَنِ الْعُنْوَانِ فِي Google، ثُمَّ أَرْسِلِ الرَّابِطَ عَبْرَ email."),
    ("code_switch", "سَنَعْقِدُ اللِّقَاءَ عَلَى Zoom يَوْمَ الْخَمِيسِ."),
    ("code_switch", "اِشْتَرَيْتُ جِهَازًا جَدِيدًا مِنْ شَرِكَةِ Xiaomi."),
)
KINDS = ("short", "medium", "long", "numbers", "question", "arabic", "code_switch")


def cases():
    """``[{"id", "kind", "text"}, ...]`` in a fixed order with stable ids."""
    counts, rows = {}, []
    for kind, text in CASES:
        counts[kind] = counts.get(kind, 0) + 1
        rows.append({"id": f"{kind}-{counts[kind]}", "kind": kind, "text": text})
    return rows
