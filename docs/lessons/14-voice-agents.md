# Lesson 14: Voice agents and where TTS sits

**Level:** wider field. **Time:** 20 minutes.

This lesson leaves the training bench. It maps the field this course sits inside: **voice agents**. This repo has
no voice agent. The Studio speaks and listens to nothing. But the student model is exactly the part an agent
speaks with, and the corpus pipeline already uses agent tools (ASR) as judges.

After this lesson, you can:

- Draw the two voice-agent architectures and name the parts.
- Say where TTS sits and what an agent demands from it.
- Place this repo's Studio and pipeline on the map.

## What a voice agent is

A **voice agent** is a system that holds a spoken conversation: it listens, decides, and speaks. Text-to-speech is
one part of it, the mouth. The rest of the course trains the mouth. These three lessons cover the body around it.

## Two architectures

### Cascaded

The **cascaded architecture** chains three separate stages:

1. **Speech-to-text (STT/ASR)** turns the user's audio into text.
2. A **large language model (LLM)** reads the text and writes a reply in text.
3. **Text-to-speech** turns the reply into audio.

Every stage is a separate model, so you can swap each one and debug each one. The cost: errors compound. A
misheard word becomes a wrong answer spoken fluently. And the reply's text carries none of the user's emotion,
because the audio was reduced to plain words at stage 1.

### Native speech-to-speech

**Native speech-to-speech (S2S)** is one model that takes audio in and makes audio out, with no text step. It
keeps tone and hesitation, and it removes two stage boundaries from the latency budget. The cost: you cannot read
or edit what the model "thought", and you cannot swap parts.

| | Cascaded | Native S2S |
|---|---|---|
| Parts | 3 models, swappable | 1 model |
| Debugging | Each stage has text you can read | Audio in, audio out; opaque |
| Errors | Compound across stages | All in one place |
| Latency | 3 serial steps | 1 step |
| Emotion | Lost at the STT step | Can survive |

This repo's pipeline is not an agent, but it is cascaded in spirit: the teacher makes audio, Whisper's ASR reads
it back, and the score compares text (lesson 8). The ASR there is a judge, not a conversation stage.

## Streaming

A **streaming** stage works in chunks: it emits what it has instead of waiting for the whole input or output.
TTS that streams can start speaking the first words while the later words are still being generated. The Studio's
worker already splits work this way in the browser: it synthesises and plays without a server round trip
(`site/` worker; lesson 2).

## Duplex

A **half-duplex** system either listens or speaks, one direction at a time. Walkie-talkie rules. A
**full-duplex** system listens while it speaks, so it can hear a user interrupt mid-sentence. Full-duplex is what
makes interruption possible; lesson 15 builds on it.

The Studio is half-duplex with no listening side at all: it speaks only when pressed. That is the right design
for a reading tool, and the wrong design for a conversation.

## What an agent demands from TTS

Plain TTS and agent TTS differ in four demands:

| Demand | Why | What breaks without it |
|---|---|---|
| Low **time to first audio** | The agent must answer within a human pause | Dead air; users repeat themselves |
| **Streaming** output | Speech starts before generation ends | Perceived latency grows by the whole reply |
| Cancellable mid-stream | The user **barges in**; the agent must stop at once | Two people talk at once |
| Steady voice identity | Every turn is a separate synthesis call | The "same agent" drifts between turns |

The last row is quiet but critical. This project trains one voice slot per run (lesson 11). An agent that calls
TTS 50 times a conversation needs all 50 calls to sound like the same narrator, at the same pace and loudness.
The LUFS and pace gates of lesson 8 are how you keep that promise.

## Speakable text is a contract

An LLM writes for the eye: `7,280.50`, `Dr.`, `AWS`. A TTS front end reads for the ear: it needs words. Lesson 1
showed the front end (`src/tiny_voca/text.py`); the corpus digit contract spells numbers out because Whisper
scores spelled words (lesson 8). An agent has the same problem twice: the LLM's output must pass through a front
end, and Arabic adds the tashkeel requirement — bare text leaves the vowels to guess (lesson 9).

## Where to go next

- Lesson 15 walks one turn through the loop, stage by stage.
- Lesson 16 scores the whole loop with agent metrics.
- Back to the [course index](README.md).
