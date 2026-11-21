# Lesson 16: Evaluating a voice agent

**Level:** wider field. **Time:** 20 minutes.

Lesson 9 scored a TTS model. An agent is harder to score: it is a pipeline with a clock, and the user's goal
matters as much as the audio. This lesson reads an agent eval report the way lesson 7 reads charts.

After this lesson, you can:

- Name every number in an agent eval report and say what it hides.
- Explain pass^k and why single-run scores lie.
- Design a small agent eval for an Arabic agent, in this course's discipline.

## Latency: the clock numbers

| Metric | What it measures | What it hides |
|---|---|---|
| **End-to-end response latency** | From the end of the user's speech to the first audible reply | Nothing — it is the number users feel |
| **Time to first token (TTFT)** | LLM request to first output token | The TTS after it |
| **Time to first audio (TTFA)** | TTS request to first audio at the client | The network and playback after it |
| **Real-time factor (RTF)** | Processing time divided by audio duration; below 1 is faster than real time | Startup cost and pauses |

This repo already reports RTF: the corpus generator ran at RTF 0.732 on an A10G against 0.958 on an L4, which
decided the GPU (experiments register, E16). The WSP round reported RTF 200× for the student — fine for offline
work, useless for a live agent. When you put the student in an agent, RTF and TTFA are the two numbers that
decide whether it can speak at all.

**P50 / P95 / P99** are the thresholds met by 50%, 95% and 99% of responses. P50 is the median. A median of
1.2 s with a P99 of 9 s is an agent that hangs once per conversation. Report P50 and P95 at least; a median
alone hides the tail, exactly as a mean hides the shape of a loss curve (lesson 7).

## Transcripts: the accuracy numbers

- **Word error rate (WER)**: substitutions + deletions + insertions, divided by reference words. The course's
  standing warning: plain WER is blind to harakat (lesson 9), because normalisation removes the marks.
- **Semantic WER**: a WER variant that counts only meaning-changing errors. For Arabic this is not a luxury:
  كَتَبَ ("he wrote") and كُتِبَ ("it was written") differ only in vowels that plain WER never sees. A semantic
  measure is one answer to the blindness.
- **Entity accuracy**: how often key details — names, dates, numbers — come out exactly right. The course's
  digit checks are a member of this family: v1 scored digits 67 of 67 (lesson 9), and the E16 digit rows
  structurally failed because Whisper writes numerals against a spelled contract (experiments register). Same
  lesson as lesson 9: measure the details separately, they hide inside a good average.

## Task success: the goal numbers

- **Task success rate**: the share of conversations that meet a predefined task-completion criterion. "The agent
  booked the right date" is a criterion; "the audio sounded nice" is not.
- **Repeatable reliability (pass^k)**: the share of scenarios that pass all k repeated runs. pass^3 requires all
  three. A pipeline with 90% per-run success is pass^3 ≈ 73% — nine failures in ten tries at best. Single-run
  evals of stochastic systems lie; pass^k is the honest number. This course already runs the same discipline on
  the training side: the seed-rerun proof and the frozen score sheets of the corpus rounds (experiments register)
  exist because one run proves nothing.

## Audio quality: the ear numbers

- **MOS**: mean opinion score, 1 to 5, from human listeners. "Predicted MOS" is a model's estimate of that
  number. This repo reports predicted MOS (v1 pilot 2.61, E16 corpus median 2.542) and pairs it with the H1–H5
  judges and Abdullah's ear (lesson 9). The rule transfers unchanged: predicted MOS screens, human listening
  decides.

## Agent failure modes to score

Three failure modes belong to no metric above, so score them as events:

1. **Hallucination**: a stated fact with no support. Score as a rate per 100 turns.
2. **False interruption**: the agent stops for a backchannel or a noise (lesson 15). Score as a rate per
  interruption-worthy moment.
3. **Handoff**: the transfer of a conversation to a human or another agent, ideally with its context. Score both
  the rate and the loss: how much context survived the jump.

## Designing a small Arabic agent eval

This course's eval set (43 sentences in 10 kinds, lesson 9) is the template. The agent version:

1. **Write scenarios, not sentences.** Each scenario is a goal ("book a service on Thursday"), not a prompt.
2. **Freeze the sheet.** Score sheet before the first run — the corpus rounds froze theirs pre-bulk, and the
   discipline is the same.
3. **Repeat k = 3.** Report pass^3, not the best run.
4. **Weight entities.** Order ids, dates, Arabic names, and code-switched brand terms get their own checks,
   because averages bury them.
5. **Report P50 and P95 latency** next to task success; a fast wrong agent and a slow right one are different
   products.
6. **Keep a rejects manifest.** The corpus kept a manifest of every rejected take (experiments register). Keep
   one for failed conversations: the failure decomposition drives the next round, not the average.

## Where to go next

- Lesson 9 is the model-side half of this lesson.
- Lesson 13: the open risks of this project; an agent adds a new layer of them.
- Back to the [course index](README.md).
