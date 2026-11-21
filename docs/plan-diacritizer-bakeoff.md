# Diacritizer bake-off (E20)

Status: planned, 2026-11-21. Text only: it runs locally on CPU, renders no audio, and costs 0 USD.

## Question

Would a third diacritizer improve the corpus consensus in `scripts/diacritize.py` (CATT plus the HF tashkeel model)?
Round 1 consensus passed 71% of rows, so the two current voters disagree often enough that a tie-breaker could help.

## Not in scope

The phoneme step stays as it is. `src/tiny_voca/text.py` agrees 97.35% with Arabic-Phonetiser, and the remaining
differences are conventions. Replacing it would break the 79-symbol inventory, the `aligner_label` map and the
harakat gates H2 and H3. Arabic-Phonetiser is CC BY-NC and eSpeak NG is already the yardstick, so neither of them
can be a voter.

## Candidates

| tool | role tested | licence | note |
|---|---|---|---|
| CATT (current) | baseline | Apache-2.0 | already a voter |
| HF tashkeel (current) | baseline | recorded at pick (E16) | already a voter |
| CAMeL Tools (morphological disambiguator) | third voter | check before use | heavier dependencies |
| arbtok (bundled ONNX diacritizer, 4.9 MB) | third voter | check before use | alpha release (0.0.1a16) |

A candidate whose licence is not compatible with Apache-2.0 is dropped before it is scored.

## Method

1. Held-out text that a human diacritized (the ClArTTS transcripts, plus the round-2 written rows that were reviewed).
2. Strip the marks, run every tool, and put its marks back on the source with `transfer_marks`.
3. Score the diacritic error rate (DER) per tool, with and without the final-letter case ending, and separately on
   the rows where the current consensus fails.
4. Score each three-voter majority against the current two-voter consensus.

## Pass when (fixed before the run)

- A candidate is adopted as the third voter only when it does both of these:
  - its DER is within 1 point of CATT's on the whole held-out set;
  - the three-voter majority resolves at least 20% of the rows that fail the current consensus, and is right on
    at least 90% of the rows it resolves.
- Otherwise the result is recorded as negative, and the consensus stays at two voters.

## Open questions (defaults apply if unanswered)

- Held-out set: ClArTTS transcripts only, or ClArTTS plus the reviewed round-2 rows? **Default:** both, reported separately.
- Is the 1-point DER margin right? **Default:** yes.
