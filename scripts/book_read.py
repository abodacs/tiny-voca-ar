"""Read a split book aloud (E25, docs/plan-book-reading.md): units.jsonl from ``book_text.py split`` -> audio.

Works for any book config in data/books/. Steps:

1. Tashkeel, with a second check (``book.vote_marks``). Three independent diacritizers read every sentence:
   CATT (corpus primary), rawi-v3 and flan-t5 (``diacritize``), each re-based on the source letters
   (``transfer_marks``: a diacritizer may only add marks).
   - A sentence without marks (``text.needs_tashkeel``) is spoken with, for each word, the form two voters agree
     on (compared as phones). A word with no majority keeps CATT's form and is flagged "marks_split". A word
     where CATT was outvoted is counted ("marks_outvoted"). This is why one voter's habits (a shadda without a
     vowel, Arabic case endings and prefixes on foreign names) no longer reach the voice.
   - A sentence that has its own marks (a publisher's) is spoken as written. The voters only check it: a word
     where two voters agree with each other and not with the book is flagged "marks_suspect" (never replaced).
   - ``book.mark_issues`` patterns left after the vote are flagged "marks_pattern".
   - A word right after a number written in digits is flagged "number_case": the diacritizers see the digits,
     not the number words, so they cannot know the case the number gives its noun (١٨٠٠٠ سَنَةً for سَنَةٍ).
   - A name in guillemets (``book.quoted_names``: «...» of one or two words) loses its case ending and is flagged
     "name_check": diacritizers inflect foreign names as Arabic words.
   Per-word reports go to tashkeel_report.jsonl. Voter outputs are cached by text hash in tashkeel.jsonl.
2. Speech: each sentence is read alone with ``infer.speak_text`` (the same path as the CLI), one WAV per
   sentence, then the sentences are joined in order with no added silence (audio rule: never insert silence).
3. A listening sheet (score_sheet.csv, failure types F1-F9 of docs/eval.md) and index.html to play it.

    PYTHONPATH=src python3 scripts/book_read.py --config data/books/alam-340.json \\
        --checkpoint work/release/runs/v1/inference.pt --voice M2 --speed 1.3 --tag v1

Output: work/book/<id>/read-<tag>/ (book.wav, units/<id>.wav, units.jsonl, score_sheet.csv, index.html).
Book text and audio stay in work/ (rights: personal and research use only).
"""

import argparse
import csv
import html
import json
import os
import re
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


VOTERS = ("catt", "rawi", "hf")


def voter_outputs(rows, cache_path):
    """{sha: {voter: diacritized text or None}} for every row, from the cache or by running the voters."""
    cache = {row["sha"]: row for row in read_jsonl(cache_path)} if cache_path.exists() else {}
    todo = [row for row in rows if row["sha"] not in cache or any(v not in cache[row["sha"]] for v in VOTERS)]
    if todo:
        from diacritize import TashkeelCATT, TashkeelHF, TashkeelRawi
        from tiny_voca.text import strip_tashkeel
        bare = [strip_tashkeel(row["text"]) for row in todo]
        made = {"catt": TashkeelCATT(), "rawi": TashkeelRawi(), "hf": TashkeelHF()}
        outputs = {name: (voter(bare) if getattr(voter, "available", True) else [None] * len(bare))
                   for name, voter in made.items()}
        with cache_path.open("a", encoding="utf-8") as out:
            for index, row in enumerate(todo):
                entry = {"sha": row["sha"], **{name: outputs[name][index] for name in VOTERS}}
                cache[row["sha"]] = entry
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return cache


def word_phones(word):
    """What a diacritized word sounds like (rules-engine phones), for comparing voters."""
    from diacritize import _phones_of
    from tiny_voca.text import strip_tashkeel
    sound = _phones_of(word)
    return tuple(sound) if sound else (strip_tashkeel(word),)


def suspect_words(text, candidates):
    """Words of a text with its own marks where two voters agree with each other and not with the text."""
    words = text.split(" ")
    voters = [c.split(" ") for c in candidates if c and len(c.split(" ")) == len(words)]
    found = []
    for i, word in enumerate(words):
        if not any("\u0621" <= char <= "\u064a" for char in word) or len(voters) < 2:
            continue
        mine, sounds = word_phones(word), [word_phones(v[i]) for v in voters]
        for sound in set(sounds):
            if sound != mine and sounds.count(sound) >= 2:
                theirs = [v[i] for v, s in zip(voters, sounds) if s == sound]
                found.append({"word": word, "status": "suspect", "issues": [], "chosen": word, "forms": theirs})
                break
    return found


def add_tashkeel(rows, cache_path, report_path):
    """Fill ``spoken`` for each row and flag what the second check found (see the module doc)."""
    from diacritize import transfer_marks
    from tiny_voca.book import mark_issues, quoted_names, reading_text, vote_marks
    from tiny_voca.text import needs_tashkeel, strip_tashkeel
    cache = voter_outputs(rows, cache_path)
    with report_path.open("w", encoding="utf-8") as report_file:
        for row in rows:
            row["flags"] = list(row.get("flags", []))
            outputs = cache[row["sha"]]
            own = not needs_tashkeel(row["text"])
            source = strip_tashkeel(row["text"])
            candidates = [transfer_marks(strip_tashkeel(row["text"]), outputs[name]) if outputs.get(name) else None
                          for name in VOTERS]
            if own:
                text, report = row["text"], suspect_words(row["text"], candidates)
                if report:
                    row["flags"].append("marks_suspect")
            else:
                text, report = vote_marks(source, candidates, word_phones)
                row["flags"].append("machine_tashkeel")
                if any(entry["status"] == "split" for entry in report):
                    row["flags"].append("marks_split")
                if any(entry["status"] == "outvoted" for entry in report):
                    row["flags"].append("marks_outvoted")
                if any(entry["status"] == "no_voter" for entry in report):
                    row["flags"].append("marks_no_voter")
            if re.search(r"[0-9٠-٩]+\s+[\u0621-\u064a]", text):
                row["flags"].append("number_case")
            text, names = quoted_names(text)
            if names:
                row["flags"].append("name_check")
                report += [{"word": name, "status": "name", "issues": [], "chosen": name, "forms": []} for name in names]
            if any(mark_issues(word) for word in text.split(" ")):
                row["flags"].append("marks_pattern")
            row["spoken"] = reading_text(text)
            for entry in report:
                report_file.write(json.dumps({"id": row["id"], **entry}, ensure_ascii=False) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", required=True, help="names the output folder, e.g. v1")
    parser.add_argument("--book-dir", type=Path, default=ROOT / "work/book")
    parser.add_argument("--allow-frontend-mismatch", action="store_true",
                        help="speak although the checkpoint was trained on an older front end (as infer.py allows)")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    book = args.book_dir / config["id"]
    units_path = book / "units.jsonl"
    if not units_path.exists():
        raise SystemExit(f"no {units_path}: run book_text.py split first")
    rows = add_tashkeel(read_jsonl(units_path), book / "tashkeel.jsonl", book / "tashkeel_report.jsonl")

    import numpy as np
    import soundfile as sf
    from tiny_voca.infer import limit_peak, load_model, match_frontend, speak_text
    from tiny_voca.text import FRONTEND_VARIABLE, NothingToPronounce
    if FRONTEND_VARIABLE not in os.environ:
        match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, check_frontend=not args.allow_frontend_mismatch)
    if args.voice not in model.config.speakers:
        raise SystemExit(f"--voice {args.voice!r}: this checkpoint has {list(model.config.speakers)}")
    rate = model.config.sample_rate

    out = book / f"read-{args.tag}"
    (out / "units").mkdir(parents=True, exist_ok=True)
    waves, started = [], time.time()
    for row in rows:
        try:
            raw, _ = speak_text(model, row["spoken"], args.voice, args.speed, seed=args.seed, peak=None)
        except NothingToPronounce:
            row["flags"].append("nothing_to_read")
            continue
        wave = limit_peak(raw).numpy()
        row["audio"] = f"units/{row['id']}.wav"
        row["seconds"] = round(len(wave) / rate, 2)
        sf.write(out / row["audio"], wave, rate, subtype="FLOAT")
        waves.append(wave)
    synth = time.time() - started
    whole = np.concatenate(waves) if waves else np.zeros(0, dtype=np.float32)
    sf.write(out / "book.wav", whole, rate, subtype="FLOAT")

    with (out / "units.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "score_sheet.csv").open("w", encoding="utf-8-sig", newline="") as file:
        sheet = csv.writer(file)
        sheet.writerow(["id", "flags", "spoken", "file", "ok (y/n)", "type (F1-F9, docs/eval.md)", "note"])
        for row in rows:
            sheet.writerow([row["id"], " ".join(row["flags"]), row["spoken"], row.get("audio", ""), "", "", ""])
    items = "\n".join(
        f"<li><b>{html.escape(row['id'])}</b> <i>{html.escape(' '.join(row['flags']))}</i>"
        f"<p dir=rtl>{html.escape(row['spoken'])}</p>"
        + (f"<audio controls preload=none src='{row['audio']}'></audio>" if "audio" in row else "") + "</li>"
        for row in rows)
    (out / "index.html").write_text(
        f"<!doctype html><meta charset=utf-8><title>{html.escape(config['id'])} {html.escape(args.tag)}</title>"
        f"<h1>{html.escape(config['id'])}: {html.escape(args.tag)}, voice {html.escape(args.voice)}, "
        f"speed {args.speed}{', front end mismatch allowed' if args.allow_frontend_mismatch else ''}</h1><p>Whole: <audio controls src='book.wav'></audio></p><ol>{items}</ol>",
        encoding="utf-8")
    audio = len(whole) / rate
    flags = {}
    for row in rows:
        for flag in row["flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    print(json.dumps({"book": config["id"], "sentences": len(rows), "spoken": len(waves), "flags": flags, "audio_seconds": round(audio, 1),
                      "times_real_time": round(audio / max(synth, 1e-9), 1),
                      "frontend_mismatch_allowed": args.allow_frontend_mismatch, "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
