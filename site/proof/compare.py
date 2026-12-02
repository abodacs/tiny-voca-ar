"""Compare one optimization-loop run with the baseline (proof/guard.sh calls this).

    python3 proof/compare.py <baseline dir> <run dir>

Prints a verdict as JSON. FAIL when a screenshot differs from the baseline (more than 0.01% of pixels change by
more than 8 levels in any channel: anti-aliasing noise passes, a moved or recoloured element does not), when a
page or viewport is missing, when the studio smoke run fails, or when lint errors grow. Otherwise PASS, with the
metric changes against the baseline (bytes are exact; times are single runs and noisy).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TOLERANCE = 8          # channel levels
MAX_SHARE = 0.0001     # share of pixels allowed to differ


def shot_diff(a, b):
    x, y = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if x.size != y.size:
        return {"size": [x.size, y.size], "share": 1.0}
    diff = np.abs(np.asarray(x, dtype=np.int16) - np.asarray(y, dtype=np.int16)).max(axis=2) > TOLERANCE
    return {"share": round(float(diff.mean()), 6), "pixels": int(diff.sum())}


def total(metrics, key, phase):
    return sum(page[phase][key] for page in metrics["pages"].values())


def main():
    base, run = Path(sys.argv[1]), Path(sys.argv[2])
    problems, shots = [], {}
    for shot in sorted((base / "shots").glob("*.png")):
        other = run / "shots" / shot.name
        if not other.exists():
            problems.append(f"missing screenshot {shot.name}")
            continue
        shots[shot.stem] = shot_diff(shot, other)
        if shots[shot.stem]["share"] > MAX_SHARE:
            problems.append(f"screenshot {shot.stem} changed ({shots[shot.stem]})")
    bm, rm = (json.loads((d / "metrics.json").read_text()) for d in (base, run))
    for voice, smoke in rm["studio"].items():
        if isinstance(smoke, dict) and not smoke.get("ok"):
            problems.append(f"studio smoke failed for voice {voice}")
    lint = {d.name: int((d / "lint_errors").read_text()) for d in (base, run) if (d / "lint_errors").exists()}
    if len(lint) == 2 and lint[run.name] > lint[base.name]:
        problems.append(f"lint errors grew {lint}")

    def delta(b, r):
        return {"before": round(b, 1), "after": round(r, 1), "change": f"{(r - b) / b:+.1%}" if b else None}
    changes = {
        "cold_bytes_all_pages": delta(total(bm, "bytes", "cold"), total(rm, "bytes", "cold")),
        "cold_requests_all_pages": delta(total(bm, "requests", "cold"), total(rm, "requests", "cold")),
        "warm_bytes_all_pages": delta(total(bm, "bytes", "warm"), total(rm, "bytes", "warm")),
        "warm_requests_on_network": delta(total(bm, "requests", "warm") - total(bm, "cached", "warm"),
                                          total(rm, "requests", "warm") - total(rm, "cached", "warm")),
        "lcp_ms_sum": delta(total(bm, "lcp", "cold"), total(rm, "lcp", "cold")),
        "cls_sum": delta(total(bm, "cls", "cold"), total(rm, "cls", "cold")),
        "long_task_ms_sum": delta(total(bm, "longTasks", "cold"), total(rm, "longTasks", "cold")),
        "studio_model_load_bytes": delta(bm["studio"]["modelLoadBytes"], rm["studio"]["modelLoadBytes"]),
    }
    for voice in ("7001", "7003"):
        if voice in bm["studio"] and voice in rm["studio"]:
            changes[f"studio_first_audio_ms_{voice}"] = delta(bm["studio"][voice]["firstAudioMs"] or 0,
                                                              rm["studio"][voice]["firstAudioMs"] or 0)
    changes["cross_origin_isolated"] = {"before": bm["studio"]["crossOriginIsolated"], "after": rm["studio"]["crossOriginIsolated"]}
    print(json.dumps({"label": run.name, "verdict": "FAIL" if problems else "PASS", "problems": problems,
                      "screenshots": shots, "changes": changes, "lint_errors": lint}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
