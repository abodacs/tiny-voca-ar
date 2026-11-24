# Glossary

One name for each concept. The lessons use only these names. The number in brackets is the lesson that explains it.

The second part of this page lists terms from the wider voice AI field. Lessons 14 to 16 use those names. The
rest of the course does not.

| Term | Meaning |
|---|---|
| **Adversarial loss** | The student's loss in the GAN: it wants the critics to say "real" on its audio. [5] |
| **Aligner** | The speech recogniser that finds where each phoneme starts. Used only to label data. [8] |
| **Annotation** | The phonemes of a clip and the duration of each one in frames. Written by `tiny_voca.annotate`. [2, 8] |
| **ASR** | Automatic speech recognition: software that turns spoken audio into text. Whisper is the ASR here. [6, 8, 9] |
| **Batch** | The group of clips used in one step. Limited by a frame budget (`--batch-frames`). [4] |
| **Branch** | A new run that starts from an old run's weights with `--init-from`. [4] |
| **Cepstrum** | A short list of numbers that describes a filter's shape. The model predicts one per frame. [3] |
| **Checkpoint** | A saved copy of the model. `last.pt` (full), `inference.pt` (model only), `step-*.pt` (kept). [4] |
| **Code-switching** | Switching between languages inside one sentence. Eval kind 10 mixes Arabic and Latin terms. [9] |
| **Critic** | A network that tells real audio from student audio. Also called a discriminator. Training only. [5] |
| **CTC** | Connectionist temporal classification: the method the aligner uses to place labels in time. [8] |
| **dBFS** | Decibels relative to full scale. 0 is the loudest sample. [1] |
| **Distillation** | A big model makes data, and a small model learns from it. [1] |
| **Dropout** | Setting random values to zero during training, so the model learns general patterns. [3] |
| **Duration** | The number of frames a phoneme lasts. [1, 3] |
| **Epoch** | One pass over all the training data. Approximate here, because the sampler draws with replacement. [4] |
| **Eval set** | 43 fixed sentences in 10 kinds, never in training. Scored with real audio. [9] |
| **Exposure bias** | A model trained only on true inputs fails on its own predicted inputs. [4] |
| **F0** | The pitch frequency of the voice in Hz. [1] |
| **Feature matching** | A loss that makes the critics' inner layers react to student audio like to real audio. [5] |
| **Features** | The stored waveform, log-mel, pitch, voicing and energy of a clip. Written by `tiny_voca.prepare`. [2] |
| **Fine-tune** | Training an already trained model on new data. Here: a branch with `--new-data`. [11] |
| **Fingerprint** | A hash of the settings that made an output. A change makes old outputs stale. [2] |
| **Frame** | A 256-sample step, 10.7 ms. The model's unit of time. [1] |
| **Front end** | The rules in `text.py` that turn diacritized text into phonemes and stress. [1] |
| **GAN** | Generative adversarial network: the student and the critics train against each other. [5] |
| **`gan_scale`** | The automatic factor that sets the adversarial gradient to 0.7 times the spectral gradient. [5] |
| **Geminate** | A doubled consonant (shadda). One token here, like `tː`. [8] |
| **Gradient** | For each parameter, the direction and strength that lowers the loss. [4] |
| **Gradient clipping** | Scaling the gradient down when its norm is above `--grad-clip`. [4] |
| **H1 to H5** | The harakat gates: front end, teacher, student, listener, automatic tashkeel. [9] |
| **Hop** | The step between frames: 256 samples. [1] |
| **Judge 1, judge 2** | The two automatic vowel checkers of different design. [9] |
| **Learning rate (LR)** | The size of each step. Warm-up, then halving every 100,000 steps. [4] |
| **Leakage** | The same sentence in training and in validation or evaluation. Makes scores too good. [4, 13] |
| **Loss** | A number that says how wrong a prediction is. Lower is better. [4, 5] |
| **LUFS** | Loudness as the ear hears it, over a clip. Target -23. [1] |
| **Mel spectrogram** | A spectrogram with 80 bands spaced like the ear hears. [1] |
| **Minimal pair** | Two words that differ only in harakat, like كَتَبَ and كُتِبَ. [9] |
| **MOS** | Mean opinion score, 1 to 5. "Predicted MOS" is a model's estimate. [9] |
| **ONNX** | A portable file format for models. The browser runs `model.onnx`. [2] |
| **Overfitting** | The model learns the training clips more than the general task. Train improves, validation does not. [4, 7] |
| **Pace** | Phones per second over the speech part of a clip. [1] |
| **Phoneme** | One sound of the language. The model reads phonemes, not letters. [1] |
| **Plateau** | The point where the validation number stops improving. [7, 11] |
| **Preemption** | The cloud provider stops and restarts your container. The run resumes from `last.pt`. [10] |
| **Prosody** | Pitch, durations and energy together: the melody and rhythm. [1] |
| **Resume** | Continue the same run with `--resume`. Nothing may change. [4] |
| **Sample rate** | How many samples one second of audio holds, in Hz. This project: 24,000 Hz. [1] |
| **Screening** | The checks on each teacher clip (WER, vowels, digits) before it is kept. [8] |
| **Semitone** | One piano step. 12 semitones double the frequency. [1] |
| **Source-filter head** | The waveform maker: a pulse train and noise, shaped by predicted filters. No neural vocoder. [3] |
| **Spectrogram** | A picture of which frequencies are loud at each moment. [1] |
| **Step** | One update of all the parameters. [4] |
| **STFT** | Short-time Fourier transform: the tool that makes a spectrogram. [1, 5] |
| **Student** | This project's 4.5M-parameter model. [1] |
| **Tashkeel** | The harakat marks that decide the vowels. [1] |
| **Teacher** | The large TTS program that makes the training audio. It never trains. [1] |
| **Teacher forcing** | A training method: frame transformer B reads the recorded prosody instead of its own. Not related to the teacher. [4] |
| **Token** | One symbol in the model's input: a phoneme, a pause mark, or `<bos>` and `<eos>`. [3] |
| **Transcript** | The text an ASR writes for a clip. Screening and WER compare it with the source text. [8, 9] |
| **Validation** | Clips kept out of training to measure overfitting. [4] |
| **Voice slot** | One of the voice names in the checkpoint config. v0.1.0 used `F2` and `M2`, but trained only `M2`. The current config uses `7001` and `7003`. [11] |
| **Voicing** | Whether the vocal folds vibrate in a frame. [1] |
| **WER** | Word error rate of Whisper's transcript against the text. Blind to harakat. [9] |
| **Warm-up** | The first 1,000 steps, where the LR rises from 0. [4] |

## Terms from the wider voice AI field

Lessons 14 to 16 explain these terms. Where this project touches a term, the entry says so.

### Architectures

| Term | Meaning |
|---|---|
| **Native speech-to-speech (S2S)** | A model that takes speech as input and makes speech as output, with no text step. [14] |
| **Cascaded architecture** | A voice pipeline with separate speech-to-text, language-model, and text-to-speech stages. Each stage has readable inputs and outputs. [14] |
| **Language model (LLM)** | A model that predicts the next token. Modern TTS teachers often build on one. [14, 15] |
| **Streaming** | Processing input or delivering output in chunks, as soon as each chunk is ready. [14] |

### The conversation loop

| Term | Meaning |
|---|---|
| **Voice activity detection (VAD)** | Detects when speech is present in an audio signal. [15] |
| **Endpointing** | Decides when a speech segment or user turn ends, so processing can advance. [15] |
| **Semantic turn detection** | Uses meaning and context to judge whether the speaker has finished a turn. [15] |
| **Turn-taking** | Coordinates who speaks, who listens, and when conversational turns change. [15] |
| **Barge-in** | A user interrupts the agent's speech and takes over the turn. [15] |
| **False interruption** | The agent wrongly treats noise or a listening acknowledgement as an interruption. [15] |
| **Interruption latency** | Time from the start of a user interruption to the agent's audio stopping. [15] |
| **Half-duplex** | Listening and speaking happen in separate turns. [14, 15] |
| **Full-duplex** | The system listens to incoming speech while it generates outgoing speech. [14, 15] |
| **Speaker diarization** | Labels which speaker spoke when in a recording or transcript. [15] |
| **Interim transcript** | A provisional live transcript that can change as more audio arrives. [15] |
| **Final transcript** | A transcript segment that the recogniser has marked as complete. [15] |
| **Backchanneling** | Brief acknowledgements such as "mm-hmm" that signal attention without taking a turn. [15] |
| **Acoustic echo cancellation (AEC)** | Removes the device's own playback from its microphone signal. [15] |
| **Noise suppression** | Reduces unwanted background sound in an audio signal. [15] |
| **Voice isolation** | Emphasises the intended speaker and suppresses competing voices and background noise. [15] |

### The model's turn

| Term | Meaning |
|---|---|
| **Tool calling / Function calling** | The model requests an external function or API action, such as checking availability. [15] |
| **RAG** | Retrieval-augmented generation: retrieves information to help generate a response. [15] |
| **Context window** | The maximum tokens a model can consider, including input and generated output. [15] |
| **Guardrails** | Rules and checks that constrain what an agent can say or do. [15] |

### Audio

| Term | Meaning |
|---|---|
| **Audio codec** | Encodes and decodes audio for storage or transmission. Codec language models are a TTS design this course does not cover. |

### Speed and latency

| Term | Meaning |
|---|---|
| **Real-time factor (RTF)** | Processing time divided by audio duration. Below 1 means faster than real time. The experiment register reports an RTF for the corpus generator on an A10G (0.732) and an L4 (0.958). [16] |
| **End-to-end response latency** | Time from the end of the user's speech to the start of the agent's audible reply. [16] |
| **Time to first token (TTFT)** | Time from a language-model request until its first output token arrives. [16] |
| **Time to first audio (TTFA)** | Time from a TTS request until its first audio reaches the client. [16] |
| **P50 / P95 / P99** | Latency thresholds met by 50%, 95% and 99% of responses. P50 is the median. [16] |

### Quality and evaluation

| Term | Meaning |
|---|---|
| **Semantic WER** | A WER variant that counts only the errors that change meaning. Plain WER is blind to harakat; a semantic variant is one answer to that. [16] |
| **Entity accuracy** | How often key details, such as names, dates and numbers, come out correctly. The digit checks of lesson 9 measure one kind. [16] |
| **Task success rate** | The share of conversations that meet a predefined task-completion criterion. [16] |
| **Repeatable reliability (pass^k)** | The share of scenarios that pass all k repeated runs; pass^3 requires all three. [16] |
| **Handoff** | Transfers a conversation to a human or another agent, ideally with its context. [16] |
| **Hallucination** | Generated content that is false or not supported by the evidence. A wrong word from the teacher is one; screening catches it as WER (lesson 8). [15, 16] |
