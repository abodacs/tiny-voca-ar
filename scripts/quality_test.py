"""A/B the seed-data quality levers, for the ear: reference voice and sampling steps.

    PYTHONPATH=src .venvs/teacher/bin/python scripts/quality_test.py

Generates the same three eval sentences through SILMA with every combination of
reference voice (the bundled rehearsal clip the pilot used, and the studio
Arabic Speech Corpus talent, CC BY 4.0, consented in writing to speech-tech use)
and sampling steps (32, the pilot's setting, and 48, slower and cleaner).
Output: work/quality_test/<voice>-<steps>-<n>.flac. Listen and judge; the
numbers the machines give (WER, harakat margins) cannot hear robot.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_audio import load_teacher, MODEL  # noqa: E402
from tiny_voca.text import normalize_text  # noqa: E402

SENTENCES = (
    ("short", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ."),
    ("medium", "يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ."),
    ("phone", "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ."),
)
VOICES = {
    "rehearsal": ("work/voices/rehearsal.wav", "ويدقق النظر في القرآن الكريم وسائر الكتب السماوية ويتبع مسالك الرسل العظام عليهم الصلاة والسلام."),
    "asc-studio": ("work/voices/asc_reference.wav", Path("work/voices/asc_reference.txt").read_text(encoding="utf-8")),
}


def main():
    out = Path("work/quality_test")
    out.mkdir(parents=True, exist_ok=True)
    teacher = load_teacher("cuda")
    for name, (reference, ref_text) in VOICES.items():
        for steps in (32, 48):
            for index, (kind, text) in enumerate(SENTENCES):
                wave, rate, _ = teacher.infer(ref_file=reference, ref_text=ref_text, gen_text=normalize_text(text),
                                             seed=20261118, nfe_step=steps, show_info=lambda *a, **k: None,
                                             normalize_numbers=False, force_tashkeel=False)
                wave = np.asarray(wave, dtype=np.float32).reshape(-1)
                peak = float(np.max(np.abs(wave))) or 1.0
                sf.write(out / f"{name}-{steps}-{kind}.flac", wave * (0.95 / peak), rate, subtype="PCM_16")
                print(f"{name} steps {steps} {kind}: {len(wave)/rate:.2f}s", flush=True)
    print("listen in work/quality_test/")


if __name__ == "__main__":
    main()
