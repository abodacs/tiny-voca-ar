"""P1.5: score the Phase 1 filter against Phase 0 on the same clips and voices.

Phase 0's numbers were: 7001 HNR 0.90 dB / UTMOS 2.28, 7003 7.25 dB / 2.53, on
``work/listen-vocos-phase0``'s 20 pairs. The same clips and the same meter are
used here, so the two are directly comparable.

    python3 scripts/measure_vocos_phase1.py --onnx <phase1 int8 onnx> \\
        --out work/vocos-phase1
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "work" / "listen-vocos-phase0"
PHASE0 = {"7001": {"hnr_high_db": 0.9003, "utmos": 2.2771},
          "7003": {"hnr_high_db": 7.2481, "utmos": 2.5259}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "vocos-phase1")
    parser.add_argument("--voices", default="7001,7003")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    from tiny_voca.vocos_filter import filter_wave, load, stft_kernels

    session = load(args.onnx, threads=4)
    kernels = stft_kernels()
    key = json.loads((PACK / "key.json").read_text(encoding="utf-8"))["pairs"]
    args.out.mkdir(parents=True, exist_ok=True)
    folders = {}
    for voice in args.voices.split(","):
        folder = args.out / "audio" / f"{voice}"
        folder.mkdir(parents=True, exist_ok=True)
        folders[voice] = folder
    written = 0
    for pair_id, info in key.items():
        voice = info["voice"]
        if voice not in folders:
            continue
        for side, variant in (("X", info["x"]), ("Y", info["y"])):
            if variant != "before":          # only the dry TTS side is re-filtered
                continue
            source = PACK / "audio" / f"{pair_id}-{side}.wav"
            wave, rate = sf.read(str(source), dtype="float32", always_2d=False)
            if wave.ndim > 1:
                wave = wave.mean(axis=1)
            filtered = filter_wave(session, wave, kernels)
            if filtered.size != wave.size:
                raise SystemExit(f"{source}: filter changed length {wave.size} -> {filtered.size}")
            sf.write(str(folders[voice] / source.name), filtered, rate, subtype="FLOAT")
            written += 1
    print(f"filtered {written} clips into {args.out / 'audio'}")

    command = [sys.executable, str(ROOT / "scripts" / "buzz_meter.py"), "--utmos", "--output",
               str(args.out / "measure.json"), *map(str, folders.values())]
    print(" ".join(command))
    subprocess.run(command, check=True)

    rows = json.loads((args.out / "measure.json").read_text(encoding="utf-8"))
    print(f"\n{'voice':6s} {'HNR P0':>8s} {'HNR P1':>8s} {'UTMOS P0':>9s} {'UTMOS P1':>9s} verdict")
    passed = True
    for row in rows:
        voice = Path(row["folder"]).name
        before = PHASE0.get(voice)
        if not before:
            continue
        hnr, utmos = row["hnr_high_db"]["median"], row["utmos"]["median"]
        ok = hnr <= before["hnr_high_db"] and utmos >= before["utmos"]
        passed &= ok
        print(f"{voice:6s} {before['hnr_high_db']:8.2f} {hnr:8.2f} "
              f"{before['utmos']:9.2f} {utmos:9.2f} {'PASS' if ok else 'FAIL'}")
    print("\nP1.5 gate:", "PASS" if passed else "FAIL",
          "(HNR not higher than Phase 0 and UTMOS not lower, per voice)")
    if not passed:
        sys.exitCode = 1


if __name__ == "__main__":
    main()
