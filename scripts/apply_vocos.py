"""Swap the served post-filter file, the way Phase 0 wired it in.

The browser contract does not change: same file name, same four inputs, same
output. Only three things move with a new filter, and all three are checked:

1. ``site/public/runtime/assets/vocos.onnx`` — the new weights (gitignored).
2. ``site/public/runtime/assets/vocos.json`` — provenance, licence, and the
   Phase 1 measurements, so a stale file cannot masquerade as the new one.
3. ``site/public/runtime/worker.js`` — ``VERSION`` bumped, or browsers keep the
   cached copy for ever (a lesson already paid for once).

    python3 scripts/apply_vocos.py --onnx work/vocos-phase1/vocos.int8.onnx \\
        --source "E32 Phase 1, arabic fine-tune" --measure work/vocos-phase1/measure.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "site" / "public" / "runtime" / "assets"
WORKER = ROOT / "site" / "public" / "runtime" / "worker.js"
INPUTS = ("audio", "a_real", "a_imag", "synth")


def check_contract(path: Path) -> dict:
    """Refuse a file the browser cannot drive: wrong inputs or a waveform output."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    inputs = {i.name: [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim] for i in model.graph.input}
    outputs = {o.name: [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim] for o in model.graph.output}
    problems = []
    for name in INPUTS:
        if name not in inputs:
            problems.append(f"missing input {name!r}")
    for name in ("a_real", "a_imag"):
        if name in inputs and inputs[name] != [513, 1, 1024]:
            problems.append(f"{name} has shape {inputs[name]}, expected [513, 1, 1024]")
    if "synth" in inputs and inputs["synth"] != [1026, 1, 1024]:
        problems.append(f"synth has shape {inputs['synth']}, expected [1026, 1, 1024]")
    if len(outputs) != 1:
        problems.append(f"expected one output, found {list(outputs)}")
    else:
        dims = list(outputs.values())[0]
        if len(dims) != 2:
            problems.append(f"output must be 2-D [batch, samples], found {dims}")
    if problems:
        raise SystemExit("not a compatible post-filter: " + "; ".join(problems))
    return {"inputs": inputs, "outputs": outputs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the int8 file to serve")
    parser.add_argument("--source", required=True, help="what these weights are, for vocos.json")
    parser.add_argument("--measure", type=Path, help="measure.json with Phase 1 numbers, copied into vocos.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.onnx.exists():
        raise SystemExit(f"{args.onnx}: no such file")
    contract = check_contract(args.onnx)
    digest = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
    size = args.onnx.stat().st_size

    previous = json.loads((ASSETS / "vocos.json").read_text(encoding="utf-8"))
    if previous.get("sha256") == digest:
        print(f"{args.onnx}: already served (sha256 {digest[:12]}), nothing to do")
        return

    metadata = {
        "file": "assets/vocos.onnx",
        "source": args.source,
        "license": "MIT",
        "n_fft": 1024,
        "hop": 256,
        "n_mels": 100,
        "int8": True,
        "sha256": digest,
        "bytes": size,
        "note": "Waveform post-filter. The TTS weights and model.onnx are unchanged.",
    }
    if args.measure and args.measure.exists():
        metadata["measure"] = json.loads(args.measure.read_text(encoding="utf-8"))
    print(f"new filter: {size / 1e6:.1f} MB, sha256 {digest[:12]} (was {previous.get('sha256', 'unrecorded')[:12]})")

    worker = WORKER.read_text(encoding="utf-8")
    match = re.search(r'const VERSION = "(ar-(\d+))"', worker)
    if not match:
        raise SystemExit(f"{WORKER}: no VERSION constant to bump")
    bumped = f"ar-{int(match.group(2)) + 1}"
    print(f"worker cache VERSION {match.group(1)} -> {bumped}")

    if args.dry_run:
        print(json.dumps(metadata, indent=1))
        print("dry run: nothing written")
        return
    shutil.copy2(args.onnx, ASSETS / "vocos.onnx")
    (ASSETS / "vocos.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    WORKER.write_text(worker.replace(match.group(0), f'const VERSION = "{bumped}"'), encoding="utf-8")
    print(f"served {ASSETS / 'vocos.onnx'} with VERSION {bumped}")


if __name__ == "__main__":
    main()
