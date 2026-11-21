"""Freeze the score sheet from the smoke distributions BEFORE bulk (pre-registration, step 2).

    python3 scripts/freeze_score_sheet_v2.py work/corpus-v2/modal/smoke-A10G

Pace bands per block = p10/p90 of the smoke's measured phones/s (smoke sample is too thin
for per-category bands — recorded as a deviation). F0 references per voice = median of the
smoke clip medians; the score gate is ±20% around them. Freeze once, commit, never tune
after bulk starts.
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "scripts" / "score_sheet_v2.json"


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, round(q * (len(values) - 1))))]


def main(folder):
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    manifest = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    bands, f0 = {}, {}
    for block, paces in sorted(run["pace_by_block"].items()):
        bands[block] = [round(quantile(paces, 0.10), 1), round(quantile(paces, 0.90), 1)]
    for voice in sorted({r["voice_id"] for r in manifest}):
        values = [r["f0_median_hz"] for r in manifest if r["voice_id"] == voice and r["f0_median_hz"]]
        f0[voice] = round(statistics.median(values), 1) if values else None
    sheet.update({"frozen": True, "source": f"frozen from {folder.name} ({run['clips']} clips, "
                                          f"rtf {run['rtf']}), pre-bulk; no post-hoc tuning",
                  "pace_bands": bands, "f0_ref_hz": f0})
    SHEET.write_text(json.dumps(sheet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"frozen": True, "pace_bands": bands, "f0_ref_hz": f0,
                      "canary": sheet["canary"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "work/corpus-v2/modal/smoke-A10G"))
