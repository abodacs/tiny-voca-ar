#!/usr/bin/env bash
# Evaluate a trained checkpoint on the laptop (free): the eval set (Whisper + judge 1 + digits), the harakat
# minimal pairs (H3) and judge 2. Same commands the teacher baseline used, with --checkpoint.
#
#   scripts/eval_student.sh work/release/runs/v1/inference.pt v1 M2         # v0.1.0: voice M2
#   scripts/eval_student.sh work/release/runs/v2/inference.pt v2-7001 7001   # corpus-v2 voices: one call each
#
# The voice is required: name the voice you test, never copy it from another run (docs/eval.md).
# CPU by default: the laptop GPU hard-froze the system on 2026-11-29. DEVICE=cuda only on a machine that is safe.
set -euo pipefail
CHECKPOINT=$1
NAME=$2
VOICE=${3:?name the voice: M2 for v0.1.0, 7001 or 7003 for v2}
DEVICE=${DEVICE:-cpu}
PY=/home/abdullah/miniconda3/bin/python3
export PYTHONPATH=src
"$PY" scripts/run_evals.py --checkpoint "$CHECKPOINT" --voice "$VOICE" --output "work/evals/student-$NAME" --trackio-space "" --device "$DEVICE"
"$PY" scripts/check_harakat.py --checkpoint "$CHECKPOINT" --voice "$VOICE" --output "work/h3-$NAME" --device "$DEVICE"
"$PY" scripts/judge2.py --eval-dir "work/evals/student-$NAME" --device "$DEVICE"
PYTHONPATH=src:scripts "$PY" -c "
from release import eval_numbers, harakat_numbers
from pathlib import Path
import json
s = eval_numbers(Path('work/evals/student-$NAME')); s.pop('kinds')
print(json.dumps({'student': s, 'h3': harakat_numbers(Path('work/h3-$NAME'))}, ensure_ascii=False))"
