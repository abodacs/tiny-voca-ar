#!/usr/bin/env bash
# Score the browser clips from site_proof.mjs with the release checks and compare with the PyTorch release numbers.
#   bash site/proof/score_site_proof.sh <proof dir> <label>
# The WAV -> FLAC step changes only the container (same 16-bit samples, 24 kHz); nothing is edited.
set -uo pipefail
cd "$(dirname "$0")/../.."
P=$1; LABEL=$2
PY=${PY:-python3}
$PY - "$P" <<'EOF'
import sys
from pathlib import Path
import soundfile as sf
for wav in Path(sys.argv[1]).glob("*/*/*.wav"):
    data, rate = sf.read(wav, dtype="int16")
    assert rate == 24000, (wav, rate)
    sf.write(wav.with_suffix(".flac"), data, rate, subtype="PCM_16")
EOF
for v in 7001 7003; do
  PYTHONPATH=src $PY scripts/run_evals.py --audio "$P/$v/eval" --voice "$v" --output "work/evals/site-$LABEL-$v" \
    --trackio-space "" --device cpu > "$P/eval-$v.log" 2>&1 || echo "run_evals $v FAILED"
  PYTHONPATH=src $PY scripts/check_harakat.py --audio "$P/$v/h3" --voice "$v" --output "work/h3-site-$LABEL-$v" \
    > "$P/h3-$v.log" 2>&1 || echo "check_harakat $v FAILED"
done
PYTHONPATH=src:scripts $PY - "$P" "$LABEL" <<'EOF'
import json, sys
from pathlib import Path
from release import eval_numbers, harakat_numbers
P, label = Path(sys.argv[1]), sys.argv[2]
browser = json.loads((P / "browser.json").read_text())
out = {"label": label, "base": browser["base"], "load_seconds": round(browser["loadSeconds"], 1),
       "cross_origin_isolated": browser["crossOriginIsolated"], "console_errors": browser["consoleErrors"],
       "ui": browser["ui"], "clip_errors": [c for c in browser["clips"] if c.get("error")], "voices": {}}
for v in ("7001", "7003"):
    site, torch = eval_numbers(Path(f"work/evals/site-{label}-{v}")), eval_numbers(Path(f"work/evals/student-v2a-35k-{v}"))
    hs, ht = harakat_numbers(Path(f"work/h3-site-{label}-{v}")), harakat_numbers(Path(f"work/h3-v2a-35k-{v}"))
    clips = [c for c in browser["clips"] if c["voice"] == v and not c.get("error")]
    audio = sum(c["seconds"] for c in clips); model = sum(c["modelMs"] for c in clips) / 1000
    out["voices"][v] = {
        "browser": {"wer": site["mean_wer"], "digits": f"{site['digits_correct']}/{site['digits_expected']}",
                    "judge1": site["judge1_agreement"], "h3": f"{hs['passed']}/{hs['passed'] + hs['failed']}",
                    "h3_failed": hs.get("failed_words"), "audio_seconds": round(audio, 1),
                    "model_seconds": round(model, 1), "realtime_factor": round(audio / max(model, 1e-6), 1)},
        "pytorch_release": {"wer": torch["mean_wer"], "digits": f"{torch['digits_correct']}/{torch['digits_expected']}",
                            "judge1": torch["judge1_agreement"], "h3": f"{ht['passed']}/{ht['passed'] + ht['failed']}",
                            "h3_failed": ht.get("failed_words")}}
(P / "proof.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
EOF
