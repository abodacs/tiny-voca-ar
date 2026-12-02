"""Measure the Phase 0 pack: unfiltered vs Vocos-filtered, split by voice.

Unblinds ``work/listen-vocos-phase0/key.json`` and reads the pack audio. Writes
one JSON file with the buzz meter and UTMOS for every folder.

    PYTHONPATH=src python3 scripts/measure_vocos_phase0.py --pack work/listen-vocos-phase0
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, default=ROOT / "work/listen-vocos-phase0")
    parser.add_argument("--utmos", action="store_true")
    args = parser.parse_args()

    key_path = args.pack / "key.json"
    if not key_path.exists():
        raise SystemExit(f"{key_path}: build the pack first")
    pairs = json.loads(key_path.read_text(encoding="utf-8"))["pairs"]
    folders = {}
    for variant in ("before", "after"):
        for voice in ("7001", "7003", ""):
            name = f"{variant}-{voice}" if voice else variant
            folders[name] = args.pack / variant / name
            folders[name].mkdir(parents=True, exist_ok=True)
    for pair_id, info in pairs.items():
        voice = info["voice"]
        for side, variant in (("X", info["x"]), ("Y", info["y"])):
            source = args.pack / "audio" / f"{pair_id}-{side}.wav"
            wave, rate = sf.read(str(source), dtype="float32", always_2d=False)
            if rate != 24000:
                raise SystemExit(f"{source}: expected 24 kHz, got {rate}")
            for name in (variant, f"{variant}-{voice}"):
                sf.write(str(folders[name] / source.name), wave, rate, subtype="FLOAT")
    ordered = [folders[name] for name in ("before", "after", "before-7001", "after-7001", "before-7003", "after-7003")]
    command = [sys.executable, str(ROOT / "scripts/buzz_meter.py"), "--utmos", "--output",
               str(args.pack / "measure.json"), *map(str, ordered)]
    if not args.utmos:
        command.remove("--utmos")
    print(" ".join(command))
    subprocess.run(command, check=True)
    print(f"wrote {args.pack / 'measure.json'}")


if __name__ == "__main__":
    main()
