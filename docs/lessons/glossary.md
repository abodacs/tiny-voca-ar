# Glossary

One name for each concept. The lessons use only these names. The number in brackets is the lesson that explains it.

| Term | Meaning |
|---|---|
| **Adversarial loss** | The student's loss in the GAN: it wants the critics to say "real" on its audio. [5] |
| **Aligner** | The speech recogniser that finds where each phoneme starts. Used only to label data. [8] |
| **Annotation** | The phonemes of a clip and the duration of each one in frames. Written by `tiny_voca.annotate`. [2, 8] |
| **Batch** | The group of clips used in one step. Limited by a frame budget (`--batch-frames`). [4] |
| **Branch** | A new run that starts from an old run's weights with `--init-from`. [4] |
| **Cepstrum** | A short list of numbers that describes a filter's shape. The model predicts one per frame. [3] |
| **Checkpoint** | A saved copy of the model. `last.pt` (full), `inference.pt` (model only), `step-*.pt` (kept). [4] |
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
| **Validation** | Clips kept out of training to measure overfitting. [4] |
| **Voice slot** | One of the two voice names in the config, `F2` or `M2`. Only `M2` is trained in v1. [11] |
| **Voicing** | Whether the vocal folds vibrate in a frame. [1] |
| **WER** | Word error rate of Whisper's transcript against the text. Blind to harakat. [9] |
| **Warm-up** | The first 1,000 steps, where the LR rises from 0. [4] |
