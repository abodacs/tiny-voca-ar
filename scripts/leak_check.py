"""Eval-set leak checks for a corpus text build (docs/plan-round3.md, lesson L4).

A 4.5M model can memorize its training text, so an eval sentence that reaches
training makes H3/H4 look better than the model is. Three checks, all after
``scoring_text`` (no tashkeel, no punctuation, numbers in words), in
``tiny_voca.evalset.LeakFinder``:

- exact: a training row IS an eval sentence;
- contained: an eval sentence appears inside a longer training row;
- shared_run: a training row shares a run of 8 words with an eval sentence.

The corpus builders (``build_corpus.py``, ``build_corpus_v2.assemble``) and
feature preparation (``tiny_voca.prepare``, train split) drop every row that
hits any check. This script lists the hits of a built file for review.

    python3 scripts/leak_check.py data/text/corpus_v2_r3.jsonl   # exit 1 on any hit
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_voca.evalset import LEAK_RUN_WORDS, LeakFinder  # noqa: E402


def leaks(rows, eval_cases=None, n=LEAK_RUN_WORDS):
    """``[{"id", "check", "eval_id", "text", "eval_text"}, ...]`` for every row
    of ``rows`` (dicts with ``id`` and ``text``) that leaks an eval sentence."""
    finder = LeakFinder(eval_cases, n=n)
    return [{"id": row["id"], "check": kind, "eval_id": case["id"], "text": row["text"], "eval_text": case["text"]}
            for row in rows for kind, case in finder(row["text"])]


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv):
    if len(argv) != 1:
        print("usage: python3 scripts/leak_check.py <corpus.jsonl>")
        return 2
    rows = read_rows(argv[0])
    hits = leaks(rows)
    for hit in hits:
        print(f"{hit['check']:10} {hit['id']}  <->  {hit['eval_id']}\n  row:  {hit['text']}\n  eval: {hit['eval_text']}")
    print(f"{len(rows)} rows, {len(hits)} hits ({len({h['id'] for h in hits})} rows)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
