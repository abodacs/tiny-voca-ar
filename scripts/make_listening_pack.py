"""Build a local listening pack for a released checkpoint: one page to open in a browser, plus a score sheet.

    PYTHONPATH=src python3 scripts/make_listening_pack.py            # -> work/listen-v0.1.0/index.html

Sections (all voice M2):
  1. New sentences: support, numbers, dates and harakat traps the model never saw (not in the training corpus, not
     in the eval set). Made now from the checkpoint.
  2. Eval set, student next to teacher: the 43 sentences behind the card's numbers, with what Whisper heard.
  3. Harakat minimal pairs (H3): words that differ only in their vowels, with the judge's verdict.

Steps for listening are in docs/eval.md ("Listening guide"), copied into the pack as README.md.
"""

import argparse
import csv
import html
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent

NEW = (
    ("greeting", "أَهْلًا بِكَ، بِمَاذَا أَخْدُمُكَ هَذَا الْمَسَاءَ؟"),
    ("name", "مَعَكَ سَارَةُ مِنْ فَرِيقِ خِدْمَةِ الْعُمَلَاءِ."),
    ("apology", "نَعْتَذِرُ عَنِ التَّأْخِيرِ، وَسَنَحُلُّ الْمُشْكِلَةَ فِي أَقْرَبِ وَقْتٍ."),
    ("yes-no question", "هَلْ وَصَلَكَ الطَّلَبُ كَامِلًا؟"),
    ("wh question", "أَيُّ خِدْمَةٍ أُخْرَى أَسْتَطِيعُ تَقْدِيمَهَا لَكَ؟"),
    ("order id", "طَلَبُكَ رَقْمُ 48213 فِي الطَّرِيقِ إِلَيْكَ الْآنَ."),
    ("one-time code", "رَقْمُ التَّحَقُّقِ 739204، فَلَا تُشَارِكْهُ مَعَ أَحَدٍ."),
    ("phone", "يُمْكِنُكَ الِاتِّصَالُ بِنَا عَلَى الرَّقْمِ 0551234987."),
    ("date", "مَوْعِدُكَ الْقَادِمُ فِي 21 دِيسَمْبِر 2026."),
    ("date, numeric", "صَدَرَ الْإِيصَالُ بِتَارِيخِ 4/1/2027."),
    ("clock", "يَفْتَحُ الْفَرْعُ أَبْوَابَهُ فِي 8:30 صَبَاحًا."),
    ("amount", "الْمَبْلَغُ الْمُسْتَحَقُّ 250 رِيَالًا."),
    ("IBAN", "أَرْسِلِ الْمَبْلَغَ إِلَى الْحِسَابِ SA03 8000 0000 6080 1016 7519."),
    ("thanks", "شُكْرًا لِصَبْرِكَ، يَسْعَدُنَا أَنْ نَخْدُمَكَ دَائِمًا."),
    ("shadda", "ذَهَبَ الطُّلَّابُ إِلَى الْمَكْتَبَةِ لِيَقْرَؤُوا الْكُتُبَ الْجَدِيدَةَ."),
    ("ظ and ذ", "الْعِلْمُ نُورٌ، وَالْجَهْلُ ظَلَامٌ، وَهَذَا مَعْرُوفٌ."),
    ("passive voice", "كُتِبَ الْعَقْدُ أَمْسِ، وَوُقِّعَ الْيَوْمَ."),
    ("long", "إِذَا كَانَتْ لَدَيْكَ أَيُّ أَسْئِلَةٍ أُخْرَى عَنْ حِسَابِكَ أَوْ عَنْ طُرُقِ الدَّفْعِ الْمُتَاحَةِ، فَلَا تَتَرَدَّدْ فِي "
             "التَّوَاصُلِ مَعَ فَرِيقِ الدَّعْمِ عَلَى مَدَارِ السَّاعَةِ."),
)

PAGE = """<!DOCTYPE html>
<html lang="ar"><head><meta charset="utf-8"><title>tiny-voca-ar {tag}: listening pack</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem; color: #222; }}
h1, h2, p, li {{ direction: ltr; text-align: left; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 2.5rem; }}
th, td {{ border-bottom: 1px solid #ddd; padding: .45rem .5rem; vertical-align: middle; text-align: left; }}
th {{ background: #f4f4f4; position: sticky; top: 0; }}
td.ar {{ direction: rtl; text-align: right; font-size: 1.25rem; font-family: "Noto Naskh Arabic", "Amiri", serif; }}
td.small {{ font-size: .85rem; color: #555; }}
audio {{ height: 2rem; width: 15rem; }}
.fail {{ color: #b00; font-weight: 600; }}
</style></head><body>
<h1>tiny-voca-ar {tag}: listening pack</h1>
<p>Checkpoint <code>{checkpoint}</code> (step {step}), voice M2. Write what you hear in <code>score_sheet.csv</code>.
How to listen and what to listen for: <code>README.md</code> in this folder.</p>
{sections}
</body></html>
"""


def audio(path):
    return f'<audio controls preload="none" src="{html.escape(path)}"></audio>'


def table(title, intro, headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "\n".join("<tr>" + "".join(rows_cell for rows_cell in row) + "</tr>" for row in rows)
    return f"<h2>{title}</h2>\n<p>{intro}</p>\n<table><tr>{head}</tr>\n{body}\n</table>"


def cell(value, kind=""):
    return f'<td class="{kind}">{value}</td>' if kind else f"<td>{value}</td>"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def listening_guide(source=ROOT / "docs/eval.md"):
    """The pack's README: the listening guide between the markers in docs/eval.md, headings lifted one level."""
    text = source.read_text(encoding="utf-8")
    start, end = "<!-- listening-pack:start -->", "<!-- listening-pack:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"{source}: expected one listening-pack start and end marker")
    guide = text.split(start, 1)[1].split(end, 1)[0].strip("\n")
    lines = [line[1:] if line.startswith("###") else line for line in guide.split("\n")]
    return "# Listening to tiny-voca-ar v0.1.0 on the laptop\n\n" + "\n".join(lines) + "\n"


PICK = ("greeting", "apology", "wh question", "date", "thanks", "long")     # the sentences of the speed A/Bs


def speed_sections(out):
    """Section 4, when the speed experiments have run: the student at faster settings, the teacher at other paces."""
    sentences = [(label, text) for label, text in NEW if label in PICK]
    sections = []
    settings = (("default", "speed 1.0"), ("faster", "--speed 1.3"), ("faster-livelier", "--speed 1.3 --pitch-range 1.2"))
    if (out / "student-settings").is_dir():
        rows = [[cell(html.escape(text), "ar")] + [cell(audio(f"student-settings/{tag}-{number}.wav")) for tag, _ in settings]
                for number, (_, text) in enumerate(sentences, 1)]
        sections.append(table("4a. Student v0.1.0 at faster settings (no retraining)", "Made with "
                              "<code>tiny-voca-speak</code> options. 1.0 is about 10.5 phones/s; 1.3 is about 13.6, the human "
                              "ClArTTS pace.", ["Text"] + [name for _, name in settings], rows))
    pace = out / "teacher-pace" / "pace.json"
    if pace.exists():
        report = json.loads(pace.read_text(encoding="utf-8"))
        names = sorted(report)
        rows = [[cell(html.escape(text), "ar")] + [cell(audio(f"teacher-pace/{name}-{number}.flac")) for name in names]
                for number, (_, text) in enumerate(sentences, 1)]
        heads = [f"{name}: {report[name]['median_phones_per_second']} phones/s, WER {report[name]['mean_wer']}" for name in names]
        sections.append(table("4b. Teacher (SILMA) at other paces", "A is how the corpus was made. B: speed 1.5. C: short "
                              "reference with its own transcript. D: speed 1.25. E: length fixed from the phonemes. Details: "
                              "<code>docs/retro-2026-11-18-release-v0.1.0.md</code>, section 3.1.", ["Text"] + heads, rows))
    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "work/release/verify/download/tiny-voca-ar.pt",
                        help="Default: the file downloaded from the Hub by verify_release.sh (the published bytes)")
    parser.add_argument("--student-evals", type=Path, default=ROOT / "work/evals/student-v1")
    parser.add_argument("--teacher-evals", type=Path, default=ROOT / "work/evals/silma-asc48")
    parser.add_argument("--h3", type=Path, default=ROOT / "work/h3-v1")
    parser.add_argument("--tag", default="v0.1.0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or ROOT / f"work/listen-{args.tag}"
    for folder in ("new", "eval", "harakat"):          # only this script's folders: teacher-pace/ and
        shutil.rmtree(out / folder, ignore_errors=True)    # student-settings/ come from other scripts and stay
    for folder in ("new", "eval/student", "eval/teacher", "harakat"):
        (out / folder).mkdir(parents=True)

    import soundfile as sf
    import torch
    from tiny_voca.infer import load_model, match_frontend, speak_text
    from tiny_voca.evalset import cases
    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, "cpu")
    step = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("step", "?")
    corpus = {json.loads(line)["text"] for line in (ROOT / "data/text/corpus_v1.jsonl").read_text(encoding="utf-8").split("\n")
              if line.strip()}
    evaltexts = {case["text"] for case in cases()}
    sheet = []

    rows = []
    for number, (label, text) in enumerate(NEW, 1):
        assert text not in corpus and text not in evaltexts, f"not new: {text}"
        name = f"new/{number:02d}.wav"
        wave, _ = speak_text(model, text, voice="M2")
        sf.write(out / name, wave.numpy(), 24000, subtype="PCM_16")
        rows.append([cell(f"{number:02d}"), cell(label), cell(html.escape(text), "ar"), cell(audio(name))])
        sheet.append({"id": f"new-{number:02d}", "section": "new", "label": label, "text": text, "file": name})
    sections = [table("1. New sentences", "Never seen in training or evaluation. This is how the model reads text it "
                      "meets for the first time.", ["#", "What it tests", "Text", "Student"], rows)]

    student = {row["id"]: row for row in read_jsonl(args.student_evals / "results.jsonl")}
    teacher = {row["id"]: row for row in read_jsonl(args.teacher_evals / "results.jsonl")}
    rows = []
    for key, row in student.items():
        for side, folder in (("student", args.student_evals), ("teacher", args.teacher_evals)):
            source = folder / f"{key}.flac"
            if source.exists():
                shutil.copy(source, out / f"eval/{side}/{key}.flac")
        other = teacher.get(key, {})
        digits = row.get("digits") or {}
        note = f"digits {digits['correct']}/{digits['expected']}" if digits else ""
        doubtful = len(row.get("doubtful_vowels") or [])
        rows.append([cell(key), cell(html.escape(row["text"]), "ar"), cell(audio(f"eval/student/{key}.flac")),
                     cell(audio(f"eval/teacher/{key}.flac")),
                     cell(f"WER {row['wer']:.2f} (teacher {other.get('wer', float('nan')):.2f})<br>"
                          f"doubtful vowels {doubtful}<br>{note}", "small")])
        sheet.append({"id": key, "section": "eval", "label": row["kind"], "text": row["text"], "file": f"eval/student/{key}.flac"})
    sections.append(table("2. Eval set: student next to teacher", "The 43 sentences behind the numbers in the model card. "
                          "The teacher is SILMA TTS with the same reference voice; the student learned from it.",
                          ["id", "Text", "Student", "Teacher", "Automatic checks"], rows))

    rows = []
    for row in read_jsonl(args.h3 / "results.jsonl"):
        shutil.copy(args.h3 / f"{row['id']}.flac", out / f"harakat/{row['id']}.flac")
        verdict = row["verdict"] if row["verdict"] == "pass" else f'<span class="fail">{row["verdict"]}</span>'
        rows.append([cell(row["id"]), cell(html.escape(row["word"]), "ar"), cell(html.escape(row["text"]), "ar"),
                     cell(audio(f"harakat/{row['id']}.flac")), cell(verdict, "small")])
        sheet.append({"id": row["id"], "section": "harakat", "label": row["word"], "text": row["text"],
                      "file": f"harakat/{row['id']}.flac"})
    sections.append(table("3. Harakat minimal pairs (H3)", "Rows with the same number (h00-0, h00-1, ...) differ only in "
                          "their vowels. Each should sound different, and as written.",
                          ["id", "Word", "Sentence", "Student", "Judge"], rows))
    sections += speed_sections(out)

    (out / "index.html").write_text(PAGE.format(tag=args.tag, checkpoint=html.escape(str(args.checkpoint.relative_to(ROOT)
                                    if args.checkpoint.is_relative_to(ROOT) else args.checkpoint)), step=step,
                                    sections="\n".join(sections)), encoding="utf-8")
    with open(out / "score_sheet.csv", "w", newline="", encoding="utf-8-sig") as stream:   # BOM: Arabic opens right in spreadsheets
        writer = csv.DictWriter(stream, ["id", "section", "label", "text", "file", "ok (y/n)", "problem (vowel, shadda, "
                                         "letter, number, rhythm, noise)", "note"])
        writer.writeheader()
        writer.writerows(sheet)
    (out / "README.md").write_text(listening_guide(), encoding="utf-8")
    print(f"wrote {out}/index.html: {len(NEW)} new, {len(student)} eval pairs, {len(sheet) - len(NEW) - len(student)} harakat clips")


if __name__ == "__main__":
    main()
