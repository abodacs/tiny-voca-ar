# Lesson 12: Explaining your training to other people

**Level:** intermediate. **Time:** 20 minutes.

After this lesson, you can:

- Explain the project in 30 seconds and in 3 minutes.
- Explain any chart with claim, evidence and limit.
- Write a run report that a reviewer can check.
- Answer the hard questions clients and engineers ask.

## Rules for every explanation

1. **Lead with the result.** Then the evidence. Then the limit.
2. **Use one name for one thing.** Say "teacher" for the large TTS and "teacher forcing" for the training method.
   Never mix them. The [glossary](glossary.md) has the names.
3. **Give numbers with their unit and their size of sample.** "WER 0.053 on 43 sentences", not "WER is great".
4. **Say what you did not measure.** It makes the rest believable.
5. **Separate measured from estimated.** Say "estimate" every time.

## The 30-second version

> tiny-voca-ar is a 4.5-million-parameter Arabic voice that runs inside a web browser. A large TTS model, the
> teacher, read about 12 hours of fully diacritized text. Our small model learned from those recordings. It reads
> the harakat as written: 99% of vowels agree with the text, and every digit in phone numbers is correct. Its weak
> point today is the sound: it is slower and flatter than a human, because it copied the teacher's pace.

## The 3-minute version

Use this order:

1. **The goal.** A voice that is correct first (harakat), natural second, and small enough for a browser.
2. **The method.** Rules turn diacritized text into phonemes. A teacher makes the audio. The student learns from it.
   (Lesson 2's diagram.)
3. **The result.** WER 0.053, judges 99.1% and 98.9%, digits 67 of 67, minimal pairs 91 of 92.
4. **The finding.** The gates measured words, not sound. The voice is 45% slower than a human narrator. The cause
   was found in the teacher's code: it counted harakat as characters.
5. **The next step.** A new teacher at human pace, new gates for sound, a fine-tune from v1.

## Explaining a chart: claim, evidence, limit

For each chart, say three sentences.

**Example, chart 2 (mel distance):**

- *Claim:* "Training stopped helping at about step 40,000."
- *Evidence:* "Validation predicted mel was 0.470 at 40,000 and 0.470 at 79,955, while the training value kept
  falling from 0.375 to 0.328."
- *Limit:* "This is 32 validation clips, and mel distance is not a listening score after the GAN starts."

**Example, chart 4 (GAN health):**

- *Claim:* "The critics can tell our audio from the teacher's in most windows."
- *Evidence:* "Critic loss fell steadily to 0.15. The balance point for this loss is 0.5."
- *Limit:* "The run was stable, and this is common for vocoder GANs. It supports, but does not prove, that the
  waveform head limits the naturalness."

**Example, chart 6 (pauses):**

- *Claim:* "The pause predictor overfits."
- *Evidence:* "Training pause accuracy rose to almost 100%. Validation fell from 0.963 at step 5,000 to 0.930."
- *Limit:* "Pause decisions on 32 clips. The effect on the ear is not measured yet."

## A run report template

Copy this for every training run. Fill every line. Write "not measured" when it is not measured.

```markdown
## Run <name> (<date>)

**Question:** <what this run tests, in one sentence>
**Pass rule:** <decided before the run>
**Result:** <pass or fail, one sentence>

| | Value |
|---|---|
| Start | from scratch / --init-from <checkpoint> at step <n> |
| Data | <annotation identity>, <clips>, <hours>, median <x> phones/s |
| Recipe changes from the last run | <flags> |
| Steps | <start> to <end>, stopped because <reason> |
| Time and cost | <hours> on <GPU>, <USD> (ledger id <id>) |
| Validation predicted mel | <start> to <end>, best <value> at <step> |
| WER / judge 1 / judge 2 / digits / H3 | <values> (teacher: <values>) |
| Phones/s, F0 spread, lead silence, MOS | <values> (v1 / human: <values>) |
| Listening | <who, how many clips, what they heard> |

**What I did not measure:** <list>
**Surprises:** <list, with the chart>
**Next:** <one step>
```

## Hard questions and honest answers

| Question | Answer |
|---|---|
| "Is it as good as ElevenLabs?" | No. It is a 4.5M model for offline and browser use. A large model on a GPU sounds better. Decision D1 is whether the small model is the product voice or the fallback. |
| "Why does it sound robotic?" | Mainly the pace (copied from the teacher, 10 against 13.5 phones/s). Then a flatter melody, and the vocoded colour of the waveform head. Lesson 5 and the retro, section 3.2. |
| "Can it read text without tashkeel?" | It can, with a warning, but the vowels are then guesses by a diacritizer. Automatic tashkeel makes 1.5% to 7% mark errors in published results. For a client, the text must arrive diacritized or be reviewed (decision D3). |
| "How do you know the harakat are right?" | Two automatic judges of different design, 92 minimal pairs, and a native listening gate (H4). The judges cannot hear shadda or ظ against ذ. Only H4 covers those. |
| "Why not train longer?" | The validation number stopped improving at about 40,000 steps. Longer training learned the training clips, not the language (charts 2 and 6). |
| "Why not a bigger batch? The GPU has room." | The frame budget already fills the A10G: 9,000 padded frames, a median of 12 clips (lesson 4). Quality comes from updates, not batch size. A smaller batch gives more updates and more epochs at the same step count. And memory follows the longest clip in the batch, not the clip count. |
| "Whose voice is it?" | v1: a clone of the Arabic Speech Corpus talent (CC BY 4.0). Whether that consent covers an avatar is an open legal question. The next voice is a designed, synthetic narrator. |
| "Can we use the training audio commercially?" | Only from teachers whose licence allows training on their output. Lesson 8 lists them. |

## Words to avoid

| Avoid | Say instead | Why |
|---|---|---|
| "The model understands Arabic" | "The model maps phonemes to sound" | The front end does the language work |
| "Accuracy 99%" | "Judge 1 agrees on 99.13% of 1,375 vowels" | Which accuracy, on what |
| "The loss went up, it broke" | "The adversarial term started at 8,000" | Expected jump |
| "Better" | "WER 0.053 against 0.065, on 43 sentences" | Size of the difference |
| "Natural" | "Predicted MOS <x>; listener said <y>" | Natural is not measured by WER |

## Where to go next

- Lesson 13: the gaps and the unknown unknowns.
