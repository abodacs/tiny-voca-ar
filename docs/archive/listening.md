# Listening to tiny-voca-ar v0.1.0 on the laptop

This is the listening gate H4 in [experiments.md](experiments.md): a native speaker hears no wrong haraka in 100
sentences across the domains. The pack below has 153 clips for H4, every one in voice `M2`, plus the speed A/Bs:

| Section | Clips | What it is |
|---|---|---|
| 1. New sentences | 18 | Support phrases, questions, order ids, codes, phone, dates, clock, amount, IBAN, shadda, ظ/ذ, passive voice, one long sentence. None is in the training corpus or the eval set. |
| 2. Eval set | 43 pairs | The sentences behind the model card's numbers. Each has the student (this model) next to the teacher (SILMA, same voice), with what Whisper heard. |
| 3. Harakat pairs | 92 | Words that differ only in their vowels (كَتَبَ, كُتِبَ, كُتُبٌ ...). The judge failed one: عِقْدٌ. |
| 4. Speed A/Bs | 18 + 30 | The student at `--speed 1.3` (human pace) and with a wider pitch range, and the teacher at five paces. Why the voice is slow: [the retro](retro-2026-11-18-release-v0.1.0.md), section 3.1. |

## Step 1. Open the pack

The pack is already built in `work/listen-v0.1.0/`. Open it in the browser:

```bash
cd ~/personal/tiny-voca-ar
xdg-open work/listen-v0.1.0/index.html
```

Each row has the text and a play button. Section 2 has two buttons: the student and the teacher.

To play from the terminal instead (`q` skips to the next clip):

```bash
cd ~/personal/tiny-voca-ar/work/listen-v0.1.0
for f in new/*.wav; do echo "$f"; ffplay -nodisp -autoexit -loglevel quiet "$f"; done
```

The texts for the terminal are in `score_sheet.csv` (same order, column `file`).

## Step 2. Listen for these

1. **Vowels as written.** Fatha, damma and kasra on every letter, case endings included (ـُ ـَ ـِ, ـٌ ـً ـٍ).
   The harakat pairs in section 3 must each sound different.
2. **Shadda.** A doubled consonant is held longer (الطُّلَّابُ, وُقِّعَ). No automatic judge can hear this.
3. **Letters the judges cannot tell apart.** ظ against ذ, ص against س, ض against د, ط against ت.
4. **Numbers.** Every digit of the phone number, the order id, the code and the IBAN, in order. Dates and clock
   times read as dates and times, amounts as amounts.
5. **Questions.** Sentences ending in ؟ should rise or sound like a question.
6. **Sound.** Clicks, buzz, robotic tone, words swallowed at the end of a sentence, long pauses.
7. **Student against teacher (section 2).** Where the student sounds worse than the teacher, note it. Where both
   are wrong, the fault came from the teacher.

## Step 3. Write it down

Open `work/listen-v0.1.0/score_sheet.csv` in LibreOffice Calc or Google Sheets. It opens with Arabic shown
correctly. For each clip, put `y` or `n` in `ok (y/n)`. For each `n`, say which kind of problem (vowel, shadda,
letter, number, rhythm, noise) and write the word you heard.

H4 passes with zero uncorrected errors. Each error found becomes a test case, and is fixed in the front end, the
corpus or training before the model goes public.

## Step 4. Try your own sentence

The text must be fully diacritized. Text without tashkeel is refused (`needs_tashkeel`). For this v0.1.0
pack, pass `--voice M2`: omitting it picks the checkpoint's safe default, which for v0.1.0 is `M2` because the
`F2` slot was never trained on Arabic and makes noise. For a corpus-v2 checkpoint the voices are `7001` and
`7003`, and `M2` is rejected.

```bash
cd ~/personal/tiny-voca-ar
PYTHONPATH=src python3 -m tiny_voca.infer \
    --checkpoint work/release/verify/download/tiny-voca-ar.pt --voice M2 \
    --text "سَيَصِلُكَ الطَّلَبُ غَدًا قَبْلَ السَّاعَةِ 5:00 مَسَاءً." --output work/mine.wav
ffplay -nodisp -autoexit work/mine.wav
```

The model speaks slower than a person, because it learned the teacher's pace. `--speed 1.3` brings it to the
human pace (13.6 phones/s) with no loss in Whisper's word error rate on the test sentences; add
`--pitch-range 1.15` for a livelier pitch. Compare them in section 4a of the pack.

The command prints the phonemes it read, one line per sentence, so a wrong vowel can be traced to the text or
the front end. Useful options: `--speed 0.9` (slower), `--text-file my.txt` (a whole text, read sentence by
sentence).

## Step 5. Test it the way a user would (optional)

This downloads the tagged release from the private Hugging Face repo into a clean virtualenv and installs the
wheel shipped with it. Nothing from this checkout is used. Then it speaks the 3 sample sentences and Whisper
scores them:

```bash
cd ~/personal/tiny-voca-ar
scripts/verify_release.sh abdullah/tiny-voca-ar v0.1.0 work/release/verify
ffplay -nodisp -autoexit work/release/verify/phone.wav
cat work/release/verify/report.json
```

On 2026-11-18 it gave word error rate 0 on all three and 10 of 10 phone digits.

## Rebuild the pack

After a new checkpoint, or to change the new sentences (the `NEW` list in the script):

```bash
cd ~/personal/tiny-voca-ar
PYTHONPATH=src python3 scripts/make_listening_pack.py \
    --checkpoint work/release/runs/v1/inference.pt --tag v0.1.0
```

Section 1 is made fresh from the checkpoint, which takes about 10 seconds on the CPU. Sections 2 and 3 are copied
from the last `scripts/eval_student.sh` run (`work/evals/student-<name>`, `work/h3-<name>`). Point `--student-evals`
and `--h3` at the run that matches the checkpoint.
