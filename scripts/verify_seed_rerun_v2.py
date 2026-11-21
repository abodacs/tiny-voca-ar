"""Seed-rerun proof: two smoke runs of the same seed must produce identical manifests,
except volatile wall-clock fields (pre-registration, step 6).

    python3 scripts/verify_seed_rerun_v2.py work/corpus-v2/modal/smoke-A10G-r1 work/corpus-v2/modal/smoke-A10G-r2

Exit 0 = identical; exit 1 = differences (listed). Audio paths are compared per clip id.
"""

import json
import sys
from pathlib import Path

VOLATILE = {"generation_seconds", "seconds"}


def load(folder):
    folder = Path(folder)
    manifest = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in manifest}


def main(first, second):
    a, b = load(first), load(second)
    problems = []
    if set(a) != set(b):
        problems.append(f"clip id sets differ: only-r1 {sorted(set(a) - set(b))[:5]} "
                        f"only-r2 {sorted(set(b) - set(a))[:5]}")
    for clip in sorted(set(a) & set(b)):
        for key in sorted((set(a[clip]) | set(b[clip])) - VOLATILE):
            left, right = a[clip].get(key), b[clip].get(key)
            if left != right:
                problems.append(f"{clip}.{key}: {left!r} != {right!r}")
    print(f"clips r1 {len(a)} r2 {len(b)} — {'IDENTICAL (volatile fields ignored)' if not problems else f'{len(problems)} differences'}")
    for problem in problems[:20]:
        print("  " + problem)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
