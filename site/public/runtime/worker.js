// Runs the phonemizer (the Arabic front end, through Pyodide) and the model (ONNX Runtime Web)
// off the main thread. Messages in: {type: "load"} and {type: "speak", id, text,
// voice, speed}. Messages out: status, ready, sentence (with its audio, as soon as
// it is made), done (with the whole clip), cancelled, error (plain: true when the
// message is meant for the reader as it is).

// Self-hosted runtime: no first-load network, no third-party CDN.
const PYODIDE = "/runtime/vendor/pyodide/";
const ORT = "/runtime/vendor/ort/";

importScripts(PYODIDE + "pyodide.js", ORT + "ort.wasm.min.js");

let pyodide, phonemize, session, config;
let vocos, vocosConfig, vocosKernels;
let activeController = null;
let activeId = null;

// Raised when the served text front end does not match the one the model was trained with.
class FrontendMismatch extends Error {}

// Raised when the page cancels a synthesis. The run stops between utterances.
class Cancelled extends Error {}

function check(signal) {
  if (signal.aborted) throw new Cancelled();
}

// A resolved-promise chain can starve the worker's message queue. A macrotask
// between clauses lets a "cancel" message reach this worker.
const yieldToEvents = () => new Promise((resolve) => setTimeout(resolve, 0));

const status = (text, progress) => postMessage({ type: "status", text, progress });

// Bump when the files under assets/ change, so browsers fetch them again.
const VERSION = "ar-5";

// Audiobook chunking. The model config allows 3000 frames at 24 kHz / hop 256 = 32 s,
// and Python's speak_text rejects any utterance over that ceiling. The browser has no
// such check: 500 phonemes were measured at 35.02 s. Keep each call near 25 s instead,
// and put a short pause between calls so long narration does not run on without breath.
const MAX_PHONES = 360;
const PAUSE_SECONDS = 0.2;
const PARAGRAPH_PAUSE_SECONDS = 0.6;
// Past this, do not hold the whole clip: 6 minutes is about 34 MB as float32.
// Long narration is streamed clause by clause instead of kept for a WAV blob.
const MAX_FULL_SECONDS = 360;

// Downloaded files are kept in the browser's cache storage: a second visit starts without the network.
async function download(url, label) {
  const key = `${url}?v=${VERSION}`;
  let store = null;
  try {
    store = await caches.open("tiny-voca-" + VERSION);
    const hit = await store.match(key);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch (error) { store = null; }
  const bytes = await fetchBytes(key, label);
  if (store) store.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

async function fetchBytes(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    status(label, received / total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function loadPhonemizer(expectedFingerprint) {
  status("Loading the phonemizer");
  pyodide = await loadPyodide({ indexURL: PYODIDE });
  // The front end is one Python file with no dependencies: the same tiny_voca/text.py that training used.
  const source = await download("assets/text.py", "Loading the phonemizer");
  status("Starting the phonemizer");
  pyodide.FS.mkdirTree("/frontend");
  pyodide.FS.writeFile("/frontend/arabic_frontend.py", source);
  pyodide.runPython(`
import json, sys
sys.path.insert(0, "/frontend")
import arabic_frontend as frontend

def phonemize_json(text):
    try:
        result = frontend.phonemize(text)
    except frontend.NothingToPronounce:
        # Nothing to pronounce (another script, a face, signs only) is no failure: "null", and the sentence is skipped.
        return "null"
    return json.dumps({"ids": list(result.ids), "stress": list(result.stress), "text": " ".join(result.symbols)})

phonemize_json("مَرْحَبًا.")
`);
  phonemize = pyodide.globals.get("phonemize_json");
  // The model was trained on one exact front end: refuse a stale phonemizer, whose symbol ids
  // would look plausible and read as the wrong words.
  const fingerprint = pyodide.runPython("frontend.frontend_fingerprint()");
  if (fingerprint !== expectedFingerprint) throw new FrontendMismatch();
}

async function loadModel() {
  const bytes = await download("assets/model.onnx", "Loading the model");
  status("Starting the model");
  ort.env.wasm.wasmPaths = ORT;
  // Threads need SharedArrayBuffer, which only a cross-origin isolated page has (COOP and COEP in _headers).
  // Without isolation the model runs on this worker's own thread, as before.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

// The two-stage chain: the TTS waveform goes through a Vocos post-filter. The
// ONNX graph takes the waveform plus fixed STFT/ISTFT kernels, so the kernels
// stay out of the int8 weights and out of the model file.
function stftKernels(nFft = 1024) {
  const bins = nFft / 2 + 1;
  const window = new Float32Array(nFft);
  for (let n = 0; n < nFft; n++) window[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / nFft);
  const analysisReal = new Float32Array(bins * nFft);
  const analysisImaginary = new Float32Array(bins * nFft);
  const synthesis = new Float32Array(2 * bins * nFft);
  for (let k = 0; k < bins; k++) {
    const scale = (k === 0 || k === bins - 1 ? 1 : 2) / nFft;
    for (let n = 0; n < nFft; n++) {
      const angle = 2 * Math.PI * k * n / nFft;
      const cos = Math.cos(angle), sin = Math.sin(angle);
      analysisReal[k * nFft + n] = window[n] * cos;
      analysisImaginary[k * nFft + n] = -window[n] * sin;
      synthesis[k * nFft + n] = scale * cos * window[n];
      synthesis[(k + bins) * nFft + n] = -scale * sin * window[n];
    }
  }
  return {
    a_real: new ort.Tensor("float32", analysisReal, [bins, 1, nFft]),
    a_imag: new ort.Tensor("float32", analysisImaginary, [bins, 1, nFft]),
    synth: new ort.Tensor("float32", synthesis, [2 * bins, 1, nFft]),
  };
}

async function loadVocos() {
  const response = await fetch("assets/vocos.json");
  if (!response.ok) return false;
  vocosConfig = await response.json();
  status("Loading the sound filter");
  const bytes = await download(vocosConfig.file, "Loading the sound filter");
  status("Starting the sound filter");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  vocosKernels = stftKernels(vocosConfig.n_fft ?? 1024);
  vocos = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  return true;
}

async function filterAudio(audio) {
  if (!vocos) return { audio, time: 0 };
  const started = performance.now();
  const output = await vocos.run({
    audio: new ort.Tensor("float32", audio, [1, audio.length]),
    ...vocosKernels,
  });
  const filtered = output[vocos.outputNames[0]].data;
  // The centred STFT can return a few samples more or fewer than the input. Keep
  // the input length: the clause pause is added after this stage.
  const heard = new Float32Array(audio.length);
  heard.set(filtered.subarray(0, Math.min(filtered.length, audio.length)));
  return { audio: heard, time: performance.now() - started };
}

const ABBREVIATIONS = /(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$/i;

// Sentences, without breaking after titles, initials or inside numbers.
// tiny_voca.infer.sentences in the Python package splits the same way; keep the two alike.
function sentences(text) {
  const parts = [];
  let current = "";
  for (const piece of text.replace(/\s+/g, " ").trim().split(/(?<=[.!?…؟]["')\]»]?)\s+(?=["'(\[«]?[A-Z0-9\u0621-\u064A\u0660-\u0669])/)) {
    current = current ? current + " " + piece : piece;
    if (!ABBREVIATIONS.test(current)) { parts.push(current); current = ""; }
  }
  if (current) parts.push(current);
  return parts.filter((part) => /[\p{L}\p{N}]/u.test(part));
}

// Paragraph chunking. Intl.Segmenter has no "paragraph" granularity in browsers
// (RangeError on the current engines), so try it and fall back to blank lines.
function paragraphs(text) {
  try {
    const segmenter = new Intl.Segmenter("ar", { granularity: "paragraph" });
    const parts = Array.from(segmenter.segment(text), (part) => part.segment.trim()).filter(Boolean);
    if (parts.length > 1) return parts;
  } catch (error) { /* not implemented here: use the blank-line rule below */ }
  return text.split(/\n\s*\n+/u).map((part) => part.trim()).filter(Boolean);
}

// Clause chunking: split a sentence at Arabic and Latin clause marks, keeping the mark with its clause.
// Smaller utterances start playback sooner and let AbortController stop a run between clauses.
function clauses(sentence) {
  const parts = [];
  let part = "";
  for (const ch of sentence) {
    part += ch;
    if (/[،؛:,;:—]/.test(ch)) {
      if (/[\p{L}\p{N}]/u.test(part)) parts.push(part.trim());
      part = "";
    }
  }
  if (part.trim() && /[\p{L}\p{N}]/u.test(part)) parts.push(part.trim());
  return parts.length ? parts : [sentence];
}

// A full stop is added when the text ends without a mark: before a final mark the voice lengthens the last
// syllable and lets the sound fall, without one the audio breaks off. A face or another sign after the last word
// is no mark ("see you :)"), a comma or a colon is one. tiny_voca.infer.finished does the same; keep the two alike.
function finished(text) {
  const body = text.replace(/\s+$/, "");
  if (!body) return text;
  const last = body.split(/\s+/).pop();
  const marked = /[\p{L}\p{N}]/u.test(last) ? /[.!?…,;:؟،؛]["'”’)\]»]*$/.test(last) : /[.!?…؟]/.test(last) || /^[,;:،؛]$/.test(last);
  return marked ? text : body + ".";
}

// One utterance holds at most MAX_PHONES; longer sentences are cut at commas, then by words.
// A sentence with nothing to pronounce gives no utterance.
function fit(sentence) {
  const result = JSON.parse(phonemize(sentence));
  if (!result) return [];
  if (result.ids.length <= MAX_PHONES) return [result];
  const pieces = sentence.split(/(?<=[,;:—،؛])\s+/);
  if (pieces.length > 1) return pieces.flatMap(fit);
  const words = sentence.split(" ");
  if (words.length < 2) return [];
  const half = Math.ceil(words.length / 2);
  return [...fit(words.slice(0, half).join(" ")), ...fit(words.slice(half).join(" "))];
}

async function synthesize(phones, voice, speed) {
  const count = phones.ids.length;
  const integers = (values) => new ort.Tensor("int64", BigInt64Array.from(values.map(BigInt)), [1, count]);
  const scalar = (value) => new ort.Tensor("float32", Float32Array.from([value]), [1]);
  const output = await session.run({
    tokens: integers(phones.ids), stress: integers(phones.stress),
    voice: new ort.Tensor("int64", BigInt64Array.from([BigInt(voice)]), [1]),
    speed: scalar(speed), pitch_shift: scalar(0), pitch_range: scalar(1),
  });
  return filterAudio(output.audio.data);
}

// The model sometimes peaks above 1.0, which would clip in the 16-bit file. Scale the whole clip down then.
const PEAK = 0.99;
function limitPeak(samples) {
  let loudest = 0;
  for (let i = 0; i < samples.length; i++) loudest = Math.max(loudest, Math.abs(samples[i]));
  if (loudest > PEAK) for (let i = 0; i < samples.length; i++) samples[i] *= PEAK / loudest;
}

// Shown when no sentence of a text could be read. tiny_voca.infer.speak_text says the same.
const ARABIC_ONLY = "tiny-voca-ar only reads Arabic for now.";

async function speak({ id, text, voice, speed, signal }) {
  try {
    const started = performance.now();
    // Keep paragraph membership on each clause so only the last one of a paragraph
    // gets the longer pause. finished() is applied per paragraph so each ends with a mark.
    const units = [];
    for (const para of paragraphs(text)) {
      const parts = sentences(finished(para)).flatMap(clauses);
      parts.forEach((part, index) => units.push({ text: part, paragraphEnd: index === parts.length - 1 }));
    }
    const utterances = [];
    let phonemeTime = 0;
    for (const unit of units) {
      check(signal);
      const mark = performance.now();
      const fitted = fit(unit.text);
      phonemeTime += performance.now() - mark;
      fitted.forEach((phones, index) => utterances.push({
        phones, paragraphEnd: unit.paragraphEnd && index === fitted.length - 1,
      }));
    }
    const chunks = [];
    let modelTime = 0;
    let vocosTime = 0;
    let totalSamples = 0;
    let keepFull = true;
    for (let index = 0; index < utterances.length; index++) {
      check(signal);
      const { phones, paragraphEnd } = utterances[index];
      let mark = performance.now();
      const { audio, time } = await synthesize(phones, voice, speed);
      check(signal);
      modelTime += performance.now() - mark;
      vocosTime += time;
      // A breath between clauses, a longer one between paragraphs. The last call has no tail.
      const last = index === utterances.length - 1;
      const gap = last ? 0 : paragraphEnd ? PARAGRAPH_PAUSE_SECONDS : PAUSE_SECONDS;
      const silence = Math.round(config.sample_rate * gap);
      const piece = silence ? new Float32Array(audio.length + silence) : audio;
      if (silence) piece.set(audio);
      totalSamples += piece.length;
      // Stop buffering after the ceiling. The clauses already posted keep playing;
      // only the final WAV and waveform are dropped for long narration.
      if (totalSamples > config.sample_rate * MAX_FULL_SECONDS) keepFull = false;
      if (keepFull) chunks.push(piece);
      // The page plays this clause at once, before the whole clip is known: a copy, kept below full scale by itself.
      const heard = piece.slice();
      limitPeak(heard);
      postMessage({ type: "sentence", id, index, total: utterances.length, phonemes: phones.text, audio: heard,
                    sampleRate: config.sample_rate }, [heard.buffer]);
      await yieldToEvents();
    }
    if (!totalSamples) {
      postMessage({ type: "error", id, message: ARABIC_ONLY, plain: true });
      return;
    }
    if (!keepFull) {
      // Long narration: no full WAV in memory. The streamed clauses are the result.
      postMessage({ type: "done", id, sampleRate: config.sample_rate, phonemeTime, modelTime, vocosTime,
                    totalTime: performance.now() - started, streamOnly: true,
                    seconds: totalSamples / config.sample_rate });
      return;
    }
    const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const audio = new Float32Array(length);
    let offset = 0;
    for (const chunk of chunks) { audio.set(chunk, offset); offset += chunk.length; }
    limitPeak(audio);
    postMessage({ type: "done", id, audio, sampleRate: config.sample_rate, phonemeTime, modelTime, vocosTime,
                  totalTime: performance.now() - started });
  } finally {
    if (activeId === id) { activeController = null; activeId = null; }
  }
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      try {
        config = await (await fetch("assets/config.json")).json();
        const withVocos = data.vocos !== false;
        await Promise.all([loadPhonemizer(config.frontend_fingerprint), loadModel(), withVocos ? loadVocos() : Promise.resolve(false)]);
      } catch (error) {
        if (error instanceof FrontendMismatch) {
          postMessage({ type: "error", message: "The text front end does not match this model — the site build is out of date.", plain: true });
          return;
        }
        throw error;
      }
      postMessage({ type: "ready", voices: config.voices, sampleRate: config.sample_rate, vocos: Boolean(vocos) });
    } else if (data.type === "speak") {
      const controller = new AbortController();
      activeController = controller;
      activeId = data.id;
      // Do not await here: a pending await would queue the "cancel" message until the whole clip is done.
      void speak({ ...data, signal: controller.signal }).catch((error) => {
        if (error instanceof Cancelled) {
          postMessage({ type: "cancelled", id: data.id });
        } else {
          postMessage({ type: "error", id: data.id, message: String(error && error.message || error) });
        }
      });
    } else if (data.type === "cancel") {
      if (data.id === activeId) activeController?.abort();
    }
  } catch (error) {
    postMessage({ type: "error", id: data.id, message: String(error && error.message || error) });
  }
};
