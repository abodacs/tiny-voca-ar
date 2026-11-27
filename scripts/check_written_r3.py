"""Local gates for the authored round-3 prose files (data/text/written_r3/*.txt).

Every authored line must pass the same gates the plan promises (docs/plan-round3.md,
"Correct means all of these") before the builder sees it, run per chunk while writing
and across all files at the end:

- fully vocalized: ``mark_ratio >= 0.5`` (scripts/diacritize.py);
- 40-160 characters after tashkeel is stripped (a file may set its own band with a
  ``# @length=MIN-MAX`` header: the long passages in data/text/written_r3_long/ use
  200-250, about 20-30 s of speech);
- at most ``MAX_PHONES`` phonemes, so a line fits one call of the model (``max_tokens`` 512);
- no digits (ASCII or Arabic-Indic), no Latin letters, no dialect words/letters
  (``build_corpus_v2.DIALECT_WORDS``);
- the text contract (``text_contract.lint``: hamza seats, final vowels, isolated
  letters, dropped hamzas, mark order);
- the repo's lam-shadda convention: the article lam never carries the shadda itself
  (الَّ -> اللَّ); ``--fix`` rewrites the file with that one mechanical repair;
- no 8-word run repeated within a file or across the files checked together;
- no eval-set leak (``tiny_voca.evalset.LeakFinder``);
- the rules front end reads every line with no unknown words (``tiny_voca.text.phonemize``).

Reported, not failed: punctuation shares (the plan targets ؟ >= 6% of sentences,
! <= 1%, ، <= 1 per sentence on average for the whole corpus) and skeleton-drift
warnings (6-word runs that repeat 4+ times in a file — the template-y frames the
2026-11-22 scan caught).

    python3 scripts/check_written_r3.py data/text/written_r3/arabic_advanced_grammar.txt
    python3 scripts/check_written_r3.py data/text/written_r3/*.txt          # cross-file dups
"""

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]

import diacritize  # noqa: E402
import text_contract  # noqa: E402
from build_corpus_v2 import DIALECT_LETTERS, dialect_words  # noqa: E402
from tiny_voca.evalset import LeakFinder  # noqa: E402
from tiny_voca.text import phonemize, scoring_text, strip_tashkeel  # noqa: E402

ASCII_DIGIT = re.compile(r"[0-9]")
ARABIC_DIGIT = re.compile(r"[٠-٩]")
LATIN = re.compile(r"[A-Za-z]")
DOUBLE_MARK = re.compile(r"[؟!،؛]{2,}")          # ؟؟ slips and the like
ARTICLE_LAM_SHADDA = re.compile("اَ?لّ")          # collapsed lam-shadda; repo form is اللَّ
MIN_CHARS, MAX_CHARS = 40, 160
MAX_PHONES = 500                  # config.max_tokens (512) minus infer.py's 12-phoneme margin
DUP_RUN = 8                       # hard duplicate gate
DRIFT_RUN, DRIFT_HITS = 6, 4      # skeleton-drift warning


def read_lines(path):
    """``[(number, text), ...]`` for the sentence lines (blanks, # comments and
    stray authoring notes without Arabic letters are skipped)."""
    out = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#") and any("ء" <= c <= "ي" for c in line):
            out.append((number, line))
    return out


def runs_of(words, n):
    return set(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def allow_map(path):
    """Per-file opt-in from a ``# @allow=latin,digits`` header.

    ``subjects.txt`` (2026-11-25) uses aliased Latin (ML/AI/DNA) and spelled years in
    context: those are the builder's supported alias/digit contract, not gate mistakes.
    The opt-in is narrow and file-local; every other gate still runs on those lines.
    """
    allow = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        found = re.match(r"#\s*@allow=([^\s#]+)", line.strip())
        if found:
            for part in found.group(1).split(","):
                if part == "digits":
                    allow |= {"ascii_digit", "arabic_digit"}
                elif part:
                    allow.add(part)
    return allow


def length_band(path):
    """``(min, max)`` stripped characters: ``# @length=MIN-MAX`` header, else 40-160.

    Long passages (data/text/written_r3_long/, 2026-11-27) are 20-30 s of speech: 200-250
    stripped characters at round 3's 8-12 characters a second, so the slowest take still
    stays under ``max_frames`` (3000 frames = 32 s)."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        found = re.match(r"#\s*@length=(\d+)-(\d+)\s*$", line.strip())
        if found:
            return int(found.group(1)), int(found.group(2))
    return MIN_CHARS, MAX_CHARS


def check_file(path, lines, finder, allow=(), band=(MIN_CHARS, MAX_CHARS)):
    """``[(number, gate, detail), ...]`` for one file's hard gates."""
    issues = []
    low, high = band
    for number, text in lines:
        if diacritize.mark_ratio(text) < 0.5:
            issues.append((number, "not_fully_vocalized", "mark_ratio < 0.5"))
        stripped_len = len(strip_tashkeel(text))
        if not low <= stripped_len <= high:
            issues.append((number, "length", f"{stripped_len} stripped chars"))
        for name, rule in (("ascii_digit", ASCII_DIGIT), ("arabic_digit", ARABIC_DIGIT), ("latin", LATIN),
                           ("double_punct", DOUBLE_MARK), ("article_lam_shadda", ARTICLE_LAM_SHADDA)):
            if name in allow:
                continue
            if rule.search(text):
                issues.append((number, name, rule.search(text).group()))
        dialect = dialect_words([w.strip("،,.؟?!:;") for w in strip_tashkeel(text).split()],
                                [w.strip("،,.؟?!:;") for w in text.split()])
        if dialect:
            issues.append((number, "dialect_word", " ".join(dialect)))
        if any(letter in text for letter in DIALECT_LETTERS):
            issues.append((number, "dialect_letter", "چگپڤ"))
        if (contract := text_contract.lint(text, category=path.stem, authored=text)):
            issues.append((number, "contract:" + contract[0], text))
        phones = phonemize(text)
        if (unknown := phones.unknown):
            issues.append((number, "unknown_word", " ".join(unknown[:4])))
        if len(phones) > MAX_PHONES:
            issues.append((number, "too_many_phones", f"{len(phones)} > {MAX_PHONES}"))
        for kind, case in finder(text):
            issues.append((number, f"leak:{kind}", case["id"]))
    return issues


def check_dup_and_drift(files):
    """8-word run duplicates (hard) and 6-word drift frames (warning) across the files."""
    dups, drift = [], []
    seen = {}          # 8-run -> (file name, first line) of its first occurrence anywhere
    for path, lines in files:
        within = {}    # 8-run -> first line number in this file
        drift_counts = Counter()
        for number, text in lines:
            words = scoring_text(text).split()
            for run in runs_of(words, DUP_RUN):
                if run in seen:
                    dups.append((path.name, number, seen[run], run))
                elif run in within:
                    dups.append((path.name, number, (path.name, within[run]), run))
                else:
                    within[run] = number
            for run in runs_of(words, DRIFT_RUN):
                drift_counts[run] += 1
        seen.update({run: (path.name, number) for run, number in within.items()})
        drift.extend((path.name, run, count) for run, count in drift_counts.items() if count >= DRIFT_HITS)
    return dups, drift


def punctuation_stats(files):
    """؟ share, ! share and ، per sentence over the checked files."""
    total = sum(len(lines) for _, lines in files)
    q = sum("؟" in text for _, lines in files for _, text in lines)
    bang = sum("!" in text for _, lines in files for _, text in lines)
    comma = sum(text.count("،") for _, lines in files for _, text in lines)
    return {"sentences": total, "؟": q / max(total, 1), "!": bang / max(total, 1),
            "، per sentence": comma / max(total, 1)}


def fix_lam_shadda(path):
    """Rewrite ``path`` with the collapsed article lam (الَّ) fixed to اللَّ."""
    text = Path(path).read_text(encoding="utf-8")
    fixed = ARTICLE_LAM_SHADDA.sub("اللَّ", text)
    if fixed != text:
        Path(path).write_text(fixed, encoding="utf-8")
    return len(ARTICLE_LAM_SHADDA.findall(text))


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    fix = "--fix" in argv
    paths = [Path(arg) for arg in argv if arg != "--fix"]
    files = [(path, read_lines(path)) for path in paths]
    allows = {path: allow_map(path) for path in paths}
    if fix:
        for path, _ in files:
            fixed = fix_lam_shadda(path)
            if fixed:
                print(f"{path.name}: fixed {fixed} article lam-shadda")
        files = [(path, read_lines(path)) for path in paths]
    finder = LeakFinder()
    failed = False
    for path, lines in files:
        issues = check_file(path, lines, finder, allows[path], length_band(path))
        print(f"{path.name}: {len(lines)} lines, {len(issues)} issues")
        for number, gate, detail in issues:
            failed = True
            print(f"  {path.name}:{number} {gate}: {detail}")
    dups, drift = check_dup_and_drift(files)
    for file_a, line_a, seen, run in dups:
        failed = True
        print(f"  dup-8 {file_a}:{line_a} repeats {seen}: {run}")
    print(f"duplicate 8-word runs: {len(dups)}")
    print(f"skeleton-drift warnings ({DRIFT_RUN}-word runs in {DRIFT_HITS}+ sentences): {len(drift)}")
    for name, run, count in drift:
        print(f"  drift {name}: {count}x {run}")
    print("punctuation:", punctuation_stats(files))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
