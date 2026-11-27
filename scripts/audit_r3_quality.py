"""Round-3 corpus quality audit (2026-11-28): coverage table + reject mining, one command each.

The two views the pre-registered runbook (docs/handoff-round3-render.md) needs before a
bulk render, both offline and deterministic on a committed tree:

``text``  — the authored round-3 files (data/text/written_r3{,_long,_hold}): per-file
  rows, stripped-length min/median/max, marks per char, token/type, punctuation shares,
  skeleton stamps (الممتد/المتتالي), dialect collisions (bare forms, letter-name aware),
  ending2 repeats, 8-word duplicate runs (within + across sets), char-3gram near-dups
  (Jaccard >= 0.8, inside the tree and against the round-2 prior — the drop the builder
  makes silently), long-passage band compliance, subject-tag spread and entity .tsv counts.

``rejects`` — the last bulk's scored manifest (work/corpus-v2/modal/scored_manifest.jsonl):
  accept rate, WER/pace medians, reject reasons with combos, reject rates per category and
  voice, the 20 worst clips, doubtful vowel words, and the accept-rate projection if the
  same clips were re-gated under the current sheet v3.2 (pace_fast for 7003 and
  latin_term_missed no longer fire).

    python3 scripts/audit_r3_quality.py text
    python3 scripts/audit_r3_quality.py rejects [--manifest work/corpus-v2/modal/scored_manifest.jsonl]
"""

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from tiny_voca.text import strip_tashkeel                       # noqa: E402
from diacritize import mark_ratio                               # noqa: E402
from build_corpus_v2 import DIALECT_LETTERS, dialect_words, gram_set  # noqa: E402

PUNCT = "،,.؟!«»\"():؛"
SETS = {
    "r3": ROOT / "data/text/written_r3",
    "long": ROOT / "data/text/written_r3_long",
    "hold": ROOT / "data/text/written_r3_hold",
}
R2 = ROOT / "data/text/corpus_v2_r2.jsonl"
SCORED = ROOT / "work/corpus-v2/modal/scored_manifest.jsonl"
NEAR_DUP = 0.8
VANISHED_REASONS = {"pace_fast", "latin_term_missed"}   # gone under sheet v3.2


def read_lines(path):
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#") and any("ء" <= c <= "ي" for c in line):
            out.append((number, line))
    return out


def bare_tokens(text):
    return [t.strip(PUNCT) for t in strip_tashkeel(text).split() if t.strip(PUNCT)]


def load_files():
    files = []
    for set_name, d in SETS.items():
        for path in sorted(d.glob("*.txt")):
            files.append((set_name, path, read_lines(path)))
    return files


def audit_text():
    files = load_files()
    print("== per-file coverage (rows, len min/med/max, marks/char, mrk<0.5, token/type, "
          "؟%, !%, ،/s, stamps, dialect) ==")
    for set_name, path, lines in files:
        if not lines:
            print(f"  {set_name}/{path.name}: EMPTY")
            continue
        lens = [len(strip_tashkeel(t)) for _, t in lines]
        marks = [sum(c in "ًٌٍَُِّْٰ" for c in t) / max(len(strip_tashkeel(t)), 1) for _, t in lines]
        low = sum(1 for _, t in lines if mark_ratio(t) < 0.5)
        toks = [w for _, t in lines for w in bare_tokens(t)]
        q = sum("؟" in t for _, t in lines)
        bang = sum("!" in t for _, t in lines)
        comma = sum(t.count("،") for _, t in lines)
        stamps_n = sum("الممتد" in strip_tashkeel(t) or "المتتالي" in strip_tashkeel(t) for _, t in lines)
        dial = sum(1 for _, t in lines if dialect_words(bare_tokens(t), [w.strip(PUNCT) for w in t.split()]))
        dlet = sum(1 for _, t in lines if any(c in t for c in DIALECT_LETTERS))
        print(f"  {set_name}/{path.name}: n={len(lines)} len {min(lens)}/{statistics.median(lens):.0f}/{max(lens)}"
              f" mk/chr {statistics.mean(marks):.2f} mrk<0.5 {low} t/t {len(toks)}/{len(set(toks))}"
              f"={len(toks)/max(len(set(toks)),1):.2f} ؟{q/max(len(lines),1):.0%} !{bang/max(len(lines),1):.0%}"
              f" ،{comma/max(len(lines),1):.2f} stamps {stamps_n} dialect {dial}{dlet and ' dlet' or ''}")

    print("\n== ending2 repeats (>=5x per file) ==")
    cross2 = collections.Counter()
    for set_name, path, lines in files:
        last2 = collections.Counter(" ".join(bare_tokens(t)[-2:]) for _, t in lines if len(bare_tokens(t)) >= 2)
        cross2.update(k for k, v in last2.items() if v >= 3)
        for k, v in last2.most_common(4):
            if v >= 5:
                print(f"  {set_name}/{path.name}: {v}x «{k}»")
    print("== ending2 cross-file (>=8x) ==")
    for k, v in cross2.most_common():
        if v >= 8:
            print(f"  {v}x «{k}»")

    print("\n== 8-word duplicate runs (within + across sets) ==")
    run_owner, dups = {}, collections.Counter()
    for set_name, path, lines in files:
        within = {}
        for number, text in lines:
            words = bare_tokens(text)
            for i in range(len(words) - 7):
                run = " ".join(words[i:i + 8])
                if run in run_owner:
                    dups[(run_owner[run][0], set_name)] += 1
                elif run in within:
                    dups[(f"{set_name}/{path.name}", "self")] += 1
                else:
                    within[run] = number
        run_owner.update({run: (f"{set_name}/{path.name}", number) for run, number in within.items()})
    print(f"  total dup-8 hits: {sum(dups.values())}")
    for k, v in dups.most_common():
        print(f"  {k[0]} -> {k[1]}: {v}")

    print(f"\n== char-3gram near-dups (Jaccard >= {NEAR_DUP}) ==")
    gram_list = [(f"{s}/{p.name}:{n}", gram_set(strip_tashkeel(t))) for s, p, ls in files for n, t in ls]
    seen, near = [], 0
    for ident, grams in gram_list:
        for other_ident, other in seen:
            union = len(grams | other)
            if union and len(grams & other) / union >= NEAR_DUP:
                near += 1
                print(f"  {other_ident} ~ {ident}")
        seen.append((ident, grams))
    print(f"  pairs inside round-3 text: {near}")
    prior = [gram_set(strip_tashkeel(json.loads(l)["text"])) for l in R2.open(encoding="utf-8") if l.strip()]
    near_r2 = sum(1 for _, grams in gram_list
                  if any(len(grams & other) / max(len(grams | other), 1) >= NEAR_DUP for other in prior))
    print(f"  against round-2 prior ({len(prior)} rows): {near_r2}")

    print("\n== subjects.txt @subject tags ==")
    subj, current = collections.Counter(), None
    for line in (ROOT / "data/text/written_r3/subjects.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("# @subject="):
            current = line.split("=", 1)[1]
        elif line and not line.startswith("#") and any("ء" <= c <= "ي" for c in line) and current:
            subj[current] += 1
    print(f"  tags {len(subj)}, rows {sum(subj.values())}, per tag min/max {min(subj.values())}/{max(subj.values())}")

    print("\n== entity .tsv row counts ==")
    for path in sorted((ROOT / "data/text/written_r3").glob("*.tsv")) + sorted((ROOT / "data/text/written_r3_hold").glob("*.tsv")):
        rows = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        head = rows[0].split("\t") if rows else []
        body = rows[1:] if head[:2] == ["id", "category"] else rows
        print(f"  {path.parent.name}/{path.name}: rows {len(body)}")

    print("\n== long passages: band check vs # @length header ==")
    import re
    for set_name, path, lines in files:
        if set_name != "long":
            continue
        band = None
        for line in path.read_text(encoding="utf-8").splitlines():
            found = re.match(r"#\s*@length=(\d+)-(\d+)", line.strip())
            if found:
                band = (int(found.group(1)), int(found.group(2)))
        lens = [len(strip_tashkeel(t)) for _, t in lines]
        out = sum(1 for l in lens if not band[0] <= l <= band[1])
        print(f"  {path.name}: band {band}, rows {len(lines)}, out-of-band {out}")


def audit_rejects(scored_path):
    rows = [json.loads(l) for l in Path(scored_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    rej = [r for r in rows if r["status"] == "review"]
    acc = [r for r in rows if r["status"] == "accepted"]
    print(f"clips {len(rows)}  accepted {len(acc)}  rejected {len(rej)}  accept_rate {len(acc)/len(rows):.3f}")
    print(f"WER med all {statistics.median(r['normalized_wer'] for r in rows):.4f}  "
          f"accepted {statistics.median(r['normalized_wer'] for r in acc):.4f}  "
          f"pace med all {statistics.median(r['phones_per_second'] for r in rows):.2f}")

    reasons = collections.Counter(r for x in rej for r in x["review_reasons"])
    combos = collections.Counter("+".join(sorted(x["review_reasons"])) for x in rej)
    print("\nreasons:", dict(reasons.most_common()))
    print("top combos:", dict(combos.most_common(8)))

    tot_cat = collections.Counter(r["category"] for r in rows)
    rej_cat = collections.Counter(r["category"] for r in rej)
    print("\nreject rate per category (>=30 clips):")
    for cat, tot in tot_cat.most_common():
        if tot >= 30:
            print(f"  {cat}: {rej_cat[cat]}/{tot} = {rej_cat[cat]/tot:.2%}")
    tot_voice = collections.Counter(r["voice_id"] for r in rows)
    rej_voice = collections.Counter(r["voice_id"] for r in rej)
    for v, tot in tot_voice.most_common():
        print(f"  {v}: {rej_voice[v]}/{tot} = {rej_voice[v]/tot:.2%}")

    print("\n20 worst (by WER, then CER, then reason count):")
    for r in sorted(rej, key=lambda r: (-r["normalized_wer"], -r["normalized_cer"], -len(r["review_reasons"])))[:20]:
        print(f"  {r['id']} [{r['category']}] wer={r['normalized_wer']:.3f} reasons={r['review_reasons']}")
        print(f"    text: {r['text'][:60]}")
        print(f"    asr:  {(r.get('asr_transcript') or '')[:60]}")

    dv = collections.Counter(d[1] for r in rej for d in (r.get("doubtful_vowels") or [])
                             if isinstance(d, list) and len(d) > 1)
    print("\ndoubtful vowel words:", dict(dv.most_common(10)))

    flip = [r for r in rej if set(r["review_reasons"]) <= VANISHED_REASONS]
    print(f"\nre-gate projection under sheet v3.2: {len(flip)} rejects vanish "
          f"(pace_fast/latin only) -> accepted {len(acc)+len(flip)}/{len(rows)} "
          f"= {(len(acc)+len(flip))/len(rows):.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("view", choices=["text", "rejects"])
    parser.add_argument("--manifest", type=Path, default=SCORED)
    args = parser.parse_args()
    if args.view == "text":
        audit_text()
    else:
        audit_rejects(args.manifest)


if __name__ == "__main__":
    main()
