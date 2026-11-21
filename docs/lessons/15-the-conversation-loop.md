# Lesson 15: The conversation loop

**Level:** wider field. **Time:** 25 minutes.

This lesson walks one turn of a voice agent, stage by stage. Each stage has a job, a name, and a way to break.
The table at the end maps symptom to stage to fix, like lesson 10 does for training glitches.

After this lesson, you can:

- Name every stage of one spoken turn.
- Say how each stage breaks and what the fix looks like.
- Point at this repo's uses of the same tools (ASR, transcription) outside a conversation.

## One turn, seven stages

1. **Capture.** The microphone hands over a raw signal full of room noise and the agent's own playback.
2. **Voice activity detection (VAD).** Decides whether speech is present in the signal at all.
3. **Endpointing.** Decides the user has finished their turn.
4. **Speech-to-text.** Turns audio into words while the user is still speaking.
5. **The model's turn.** An LLM reads the text and writes the reply. It may call tools, pull documents, or refuse.
6. **Text-to-speech.** The reply becomes audio and starts playing (streaming, lesson 14).
7. **Barge-in watch.** While speaking, the agent keeps listening for an interruption.

## Stage 1: capture, and the echo problem

The agent hears its own voice. It just said a sentence through the speaker, and the microphone picks it up as
**echo**. **Acoustic echo cancellation (AEC)** subtracts the known playback from the mic signal, so the agent does
not hear itself and trigger on it.

Two companions:

- **Noise suppression** reduces steady background sound: fans, traffic, hum.
- **Voice isolation** goes further: keep the intended speaker, suppress competing voices.

Get this stage wrong and every later stage inherits the damage: VAD triggers on the TV, the STT reads the agent's
own last sentence, and the agent interrupts itself.

## Stage 2: VAD

A **voice activity detector** answers one question per frame: speech or no speech? Simple ones threshold the
energy; better ones use small models. Its failures are two-sided:

- **False positive**: noise judged as speech. The agent wakes up and answers nobody.
- **False negative**: soft speech judged as silence. The agent misses the start of the turn and clips the first
  word.

Arabic adds a trap: fricative-heavy words and breathy pauses sit close to the energy floor, so energy-only VADs
clip them.

## Stage 3: endpointing

**Endpointing** decides the turn is over so processing can advance. The classic method is a silence timer: no
speech for 700 ms, end the turn. The failure is the human pause: "I want to book… for Friday". A timer cuts in
and the agent answers a half sentence.

**Semantic turn detection** hands the job to a model that reads the partial transcript and asks a different
question: is this sentence *complete in meaning*? It costs latency and compute, but it stops the mid-sentence
cut-off. Production agents often run both: the timer as a floor, the semantic check as the judge.

## Stage 4: STT and the two transcripts

While the user speaks, the recogniser emits an **interim transcript**: provisional text that can change as more
audio arrives ("I want to book" → "I want to book a flight"). When endpointing closes the turn, the recogniser
fixes a **final transcript**: a segment it marks as complete. Only the final transcript should drive the reply;
acting on interim text answers questions nobody finished asking.

This repo already lives with transcripts, just offline: Whisper's transcript is what screening and WER compare
against the source text (lessons 8 and 9). Same tool, no clock pressure. A companion tool, **speaker
diarization**, labels which speaker spoke when in a recording. No agent stage here needs it, but data preparation
for multi-speaker corpora does.

## Stage 5: the model's turn

The LLM stage is where the agent reasons and acts:

- **Tool calling** (function calling): the model asks for an external action — check a calendar, look up an order.
- **Retrieval-augmented generation (RAG)**: the model pulls documents into its prompt before answering, instead
  of trusting memory.
- The **context window** bounds how much of the conversation the model can see at once.
- **Guardrails** are the rules and checks that constrain what the agent may say or do.
- A **hallucination** is generated content that is false or unsupported by the evidence. In a spoken agent it
  sounds confident, which makes it worse than a crash.

Arabic adds a stack of its own: dialect versus MSA, mid-sentence **code-switching** (lesson 9, eval kind 10), and
the tashkeel contract before any Arabic TTS can read the reply.

## Stages 6 and 7: speaking, and being interrupted

The reply starts streaming out of the TTS. Three events can follow:

- The user **barges in**. The agent must stop its own audio and hand the turn over. The time from the start of
  the user's interruption to the agent's audio stopping is the **interruption latency**.
- The user makes a **backchannel**: a brief "mm-hmm" that signals attention without taking a turn. The agent must
  not treat it as an interruption. Getting this wrong produces a **false interruption**: the agent wrongly stops
  for a noise or a listening sound.
- Nobody interrupts; the agent finishes and endpointing hands the turn back.

**Turn-taking** is the coordination layer for all of this: who speaks, who listens, and when turns change. Full
duplex (lesson 14) is what makes it possible; the policy above is what makes it polite.

## Symptom to stage to fix

| Symptom | Stage | Usual cause | Fix |
|---|---|---|---|
| Agent answers nobody | Capture or VAD | Noise judged as speech | AEC, noise suppression, VAD threshold |
| Agent misses the first word | VAD or endpointing | Turn start detected late | Lower VAD floor; start capture before endpointing closes |
| Agent cuts the user off | Endpointing | Silence timer too short | Semantic turn detection; longer floor |
| Agent answers a half sentence | Endpointing | Timer fired on a pause | Semantic turn detection |
| Agent replies to the wrong words | STT | Accented or code-switched speech | Language hints; entity checks (lesson 16) |
| Agent interrupts itself | Capture | No echo cancellation | AEC with the playback reference |
| Agent stops when the user says "mm-hmm" | Barge-in watch | Backchannel read as an interruption | Backchannel filter before cancelling |
| Agent keeps talking over the user | Barge-in watch | Interruption not detected | Full-duplex capture; shorter interruption latency |
| Agent invents facts | Model turn | Hallucination | RAG, guardrails, entity accuracy scoring |

## Where to go next

- Lesson 16 scores this loop: latency, transcripts, task success.
- Lesson 10 is the same exercise for training glitches.
- Back to the [course index](README.md).
