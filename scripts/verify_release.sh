#!/usr/bin/env bash
# Verify a published release from nothing: a fresh virtualenv, the tagged files from the Hub, the wheel inside
# them, and the three smoke sentences. No code from this checkout is imported by the synthesis step.
#
#   scripts/verify_release.sh abdullah/tiny-voca-ar v0.1.0 work/release/verify
#
# Then the base environment scores the three WAVs with Whisper (word error rate, digits).
set -euo pipefail
REPO=${1:-abdullah/tiny-voca-ar}
TAG=${2:-v0.1.0}
OUT=${3:-work/release/verify}
PY=/home/abdullah/miniconda3/bin/python3
VENV=$(pwd)/work/release/cleanvenv
rm -rf "$OUT" && mkdir -p "$OUT"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
  "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
  "$VENV/bin/pip" install -q "huggingface-hub>=0.34" soundfile numpy
fi
"$VENV/bin/pip" uninstall -q -y tiny-voca-ar 2>/dev/null || true
HF_TOKEN=$(cat ~/.cache/huggingface/token) "$VENV/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$REPO', revision='$TAG', local_dir='$OUT/download'))"
"$VENV/bin/pip" install -q "$OUT"/download/code/*.whl
cd "$OUT"                                   # nothing from the checkout on sys.path
for pair in "short|مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ." \
            "medium|يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ." \
            "phone|اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ."; do
  name=${pair%%|*}; text=${pair#*|}
  "$VENV"/bin/tiny-voca-speak --checkpoint download/tiny-voca-ar.pt --voice M2 --text "$text" --output "$name.wav"
done
"$VENV"/bin/python -c "
import tiny_voca, soundfile as sf, numpy as np
print('package from', tiny_voca.__file__)
for n in ('short', 'medium', 'phone'):
    w, r = sf.read(n + '.wav'); print(n, r, 'Hz', round(len(w) / r, 2), 's', 'peak', round(float(np.abs(w).max()), 3))
    assert r == 24000 and len(w) / r > 0.5 and np.abs(w).max() > 0.05, n
"
cd - > /dev/null
PYTHONPATH=src:scripts "$PY" -c "
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from run_evals import digit_accuracy
from tiny_voca.text import scoring_text
from jiwer import wer
texts = {'short': 'مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.',
         'medium': 'يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ.',
         'phone': 'اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ.'}
asr = WhisperModel('large-v3-turbo', device='cuda', compute_type='int8_float16')
report = {}
for name, text in texts.items():
    wave, rate = sf.read('$OUT/' + name + '.wav', dtype='float32')   # same decoding and settings as run_evals.py
    assert rate == 24000
    segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language='ar', beam_size=5,
                                 condition_on_previous_text=False)
    heard = ' '.join(s.text.strip() for s in segments)
    report[name] = {'heard': heard, 'wer': round(wer(scoring_text(text), scoring_text(heard) or '<empty>'), 4)}
    if name == 'phone':
        report[name]['digits'] = digit_accuracy(text, heard)
print(json.dumps(report, ensure_ascii=False, indent=1))
open('$OUT/report.json', 'w').write(json.dumps(report, ensure_ascii=False, indent=1))
"
