"""Apply the Vocos post-filter to one audio file or a folder of them.

    PYTHONPATH=src python3 scripts/filter_audio.py \\
        site/public/runtime/assets/vocos.onnx work/in work/out

The stage is the same one the browser runs: TTS waveform -> Vocos -> waveform.
It does not change the TTS model, the text, or the timing.
"""

import argparse
from pathlib import Path

import soundfile as sf

from tiny_voca.vocos_filter import filter_wave, load, stft_kernels

AUDIO = (".wav", ".flac")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="Vocos ONNX file")
    parser.add_argument("input", type=Path, help="one audio file or a folder")
    parser.add_argument("output", type=Path, help="output file (.wav/.flac) for one input, or a folder")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    session = load(args.model, args.threads)
    kernels = stft_kernels()
    files = ([args.input] if args.input.is_file()
             else sorted(p for p in args.input.iterdir() if p.suffix.lower() in AUDIO))
    if not files:
        raise SystemExit(f"{args.input}: no .wav or .flac files")
    # A file name is one output; anything else is a folder.
    single = args.output.suffix.lower() in AUDIO
    if single and len(files) > 1:
        raise SystemExit(f"{args.output}: a file name needs one input, got {len(files)}")
    if not single:
        args.output.mkdir(parents=True, exist_ok=True)
    targets = [args.output] if single else [args.output / (path.stem + ".wav") for path in files]
    for path, target in zip(files, targets):
        wave, rate = sf.read(str(path), dtype="float32", always_2d=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), filter_wave(session, wave, kernels), rate, subtype="FLOAT")
        print(f"{path.name} -> {target} ({wave.size / rate:.2f} s)")


if __name__ == "__main__":
    main()
