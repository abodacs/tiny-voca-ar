"""Build the Phase 0 blind pack: v2 TTS vs v2 TTS -> apptor Vocos.

Both clips of a pair come from the same TTS ONNX call; the only difference is the
post-filter. Voices, X/Y sides, and pair order are randomized. The listener must
not open ``key.json`` before the verdicts are written.

    PYTHONPATH=src python3 scripts/make_vocos_phase0_pack.py \
        --out work/listen-vocos-phase0
"""

import argparse
import csv
import html
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from tiny_voca.text import phonemize
from tiny_voca.vocos_filter import filter_wave, load, stft_kernels

TEXTS = [
    ("short-1", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ."),
    ("short-2", "شُكْرًا لَكَ، إِلَى اللِّقَاءِ."),
    ("medium-1", "يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ."),
    ("medium-2", "وَصَلَتِ الطَّائِرَةُ فِي مَوْعِدِهَا، وَكَانَ الْمُسَافِرُونَ سُعَدَاءَ بِالْعَوْدَةِ إِلَى بُيُوتِهِمْ."),
    ("question-1", "هَلْ تُرِيدُ أَنْ أَحْجِزَ طَاوِلَةً لِثَمَانِيَةِ أَشْخَاصٍ، أَمْ أَنْتَظِرُ حَتَّى تَسْأَلَ أَصْدِقَاءَكَ؟"),
    ("numbers-1", "مَوْعِدُكَ يَوْمَ 14 مَارِسَ السَّاعَةَ 3:45 مَسَاءً، وَالتَّكْلِفَةُ الْإِجْمَالِيَّةُ $1,280.50 شَامِلَةً ضَرِيبَةً نِسْبَتُهَا 19%."),
    ("date-1", "يُنْطَلَقُ الْمُؤْتَمَرُ يَوْمَ 17/11/2026 فِي الرِّيَاضِ."),
    ("code_switch-1", "أَرْسِلْ لِي الْمِلَفَّ عَلَى WhatsApp قَبْلَ الِاجْتِمَاعِ."),
    ("phone-1", "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ."),
    ("long-1", "قَبْلَ أَنْ نَبْدَأَ الْمُرَاجَعَةَ، دَعُونِي أُلَخِّصْ أَهَمَّ مَا جَاءَ فِي اجْتِمَاعِ الْأَمْسِ. اِتَّفَقَ الْفَرِيقُ عَلَى تَأْجِيلِ الْإِصْدَارِ أُسْبُوعًا وَاحِدًا، لِأَنَّ نَمُوذَجَ الْكَلَامِ الْجَدِيدَ مَا زَالَ يَحْتَاجُ إِلَى اخْتِبَارَاتٍ أَكْثَرَ عَلَى الْأَجْهِزَةِ الْبَطِيئَةِ. بَعْدَ ذَلِكَ، سَنَجْمَعُ آرَاءَ الْمُسْتَخْدِمِينَ الْأَوَائِلِ، وَنُقَرِّرُ أَيَّ الْمَزَايَا تَبْقَى فِي النُّسْخَةِ النِّهَائِيَّةِ."),
]
VOICES = (("7001", 0), ("7003", 1))
PEAK = 0.99


def limit_peak(wave: np.ndarray) -> np.ndarray:
    loudest = float(np.abs(wave).max()) if wave.size else 0.0
    return wave * (PEAK / loudest) if loudest > PEAK else wave


def synthesize(session, text: str, voice: int) -> np.ndarray:
    phones = phonemize(text)
    feeds = {
        "tokens": np.array([phones.ids], np.int64),
        "stress": np.array([phones.stress], np.int64),
        "voice": np.array([voice], np.int64),
        "speed": np.array([1.0], np.float32),
        "pitch_shift": np.array([0.0], np.float32),
        "pitch_range": np.array([1.0], np.float32),
    }
    return session.run(["audio"], feeds)[0][0].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tts", type=Path, default=Path("site/public/runtime/assets/model.onnx"))
    parser.add_argument("--vocos", type=Path, default=Path("site/public/runtime/assets/vocos.onnx"))
    parser.add_argument("--out", type=Path, default=Path("work/listen-vocos-phase0"))
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audio").mkdir(exist_ok=True)
    tts = ort.InferenceSession(str(args.tts), providers=["CPUExecutionProvider"])
    vocos = load(args.vocos, threads=4)
    kernels = stft_kernels()
    rng = random.Random(args.seed)

    pairs = []
    for text_id, text in TEXTS:
        for voice, index in VOICES:
            before = limit_peak(synthesize(tts, text, index))
            after = limit_peak(filter_wave(vocos, before, kernels))
            if before.size != after.size:
                raise RuntimeError(f"{text_id}-{voice}: lengths differ: {before.size} vs {after.size}")
            pairs.append({"text_id": text_id, "text": text, "voice": voice, "before": before, "after": after})
    rng.shuffle(pairs)

    key, rows, sections = {}, [], []
    for number, pair in enumerate(pairs, 1):
        pair_id = f"pair-{number:02d}"
        # X and Y swap at random; both files are the same utterance.
        swap = rng.random() < 0.5
        sides = {"X": "after" if swap else "before", "Y": "before" if swap else "after"}
        for side, variant in sides.items():
            sf.write(args.out / "audio" / f"{pair_id}-{side}.wav", pair[variant], 24000, subtype="PCM_16")
        key[pair_id] = {"text_id": pair["text_id"], "voice": pair["voice"], "x": sides["X"], "y": sides["Y"]}
        rows.append([pair_id, pair["text"], "", "", ""])
        sections.append(
            f"<section><h2>{pair_id}</h2><p class='text' dir='rtl' lang='ar'>{html.escape(pair['text'])}</p>"
            f"<div><b>X</b> <audio controls preload='none' src='audio/{pair_id}-X.wav'></audio></div>"
            f"<div><b>Y</b> <audio controls preload='none' src='audio/{pair_id}-Y.wav'></audio></div></section>"
        )

    page = f"""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<title>Vocos Phase 0 — 40 clips</title>
<style>
body{{font-family:"Noto Naskh Arabic","Amiri",serif;max-width:54rem;margin:2rem auto;padding:0 1rem;line-height:1.7}}
h1{{margin-bottom:.25rem}} .note{{color:#555}} section{{border-top:1px solid #ccc;padding:.7rem 0}}
h2{{font-size:1rem;margin:.2rem 0}} .text{{font-size:1.35rem;margin:.2rem 0 .5rem}}
audio{{width:100%;max-width:32rem}}
</style>
<h1>المرحلة صفر: ٤٠ مقطعاً</h1>
<p class="note">لكل زوج: استمع إلى X و Y. اختر الأفضل، وحدد أيهما أكثر طنيناً. لا تفتح <code>key.json</code> قبل إنهاء الأحكام.</p>
<p class="note">كل زوج من الجملة نفسها ومن النموذج نفسه. الفرق الوحيد هو مرشّح Vocos.</p>
{''.join(sections)}
</html>"""
    (args.out / "index.html").write_text(page, encoding="utf-8")
    (args.out / "key.json").write_text(json.dumps({"seed": args.seed, "pairs": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    with (args.out / "verdicts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "text", "prefer (X/Y/same)", "buzzier (X/Y/same)", "note"])
        writer.writerows(rows)
    (args.out / "README.md").write_text(
        "# Vocos Phase 0 blind pack\n\n"
        "20 pairs, 40 clips. Each pair is the same TTS-ONNX output; one side went through the apptor Vocos filter.\n\n"
        "1. Open `index.html`.\n"
        "2. For each pair, pick the better one and the buzzier one in `verdicts.csv`.\n"
        "3. Open `key.json` only after the verdicts are written.\n\n"
        "The key records the voice and which side is filtered.\n",
        encoding="utf-8",
    )
    print(f"wrote {len(pairs)} pairs ({len(pairs) * 2} clips) to {args.out}")
    durations = [p["before"].size / 24000 for p in pairs]
    print(f"duration: {min(durations):.2f} to {max(durations):.2f} s, total {sum(durations):.1f} s")


if __name__ == "__main__":
    main()
