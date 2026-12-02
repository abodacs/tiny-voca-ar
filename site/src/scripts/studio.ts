import type { LivePlayer, WorkerMessage } from "../types";
import { attachSeek, el } from "./dom";

const createLivePlayer = window.livePlayer;

const text = el<HTMLTextAreaElement>("text");
const speak = el<HTMLButtonElement>("speak");
const cancel = el<HTMLButtonElement>("cancel");
const status = el<HTMLParagraphElement>("status");
const bar = el<HTMLDivElement>("bar");
const result = el<HTMLElement>("result");
const audio = el<HTMLAudioElement>("audio");
const wave = el<HTMLDivElement>("wave");
const speed = el<HTMLInputElement>("speed");
const speedValue = el<HTMLOutputElement>("speed-value");
const phonemesNode = el<HTMLPreElement>("phonemes");
const presets = el<HTMLDivElement>("presets");
const echoMode = el<HTMLInputElement>("echo-mode");
const echoOutput = el<HTMLElement>("echo-output");

let ready = false;
let loading = false;
// The model may load before speak is pressed (warmUp). Until the first press, its progress stays off screen.
let pressed = false;
let busy = false;
let loadFailed = false;
let request = 0;
let rate = 24000;
let url: string | null = null;
let live: LivePlayer | null = null;
let phonemes: string[] = [];
let bareSpoken = false;
let pendingSpeak: { text: string; voice: number; speed: number } | null = null;
let worker: Worker | null = null;
let echoing = false;
let echoController: AbortController | null = null;

const prefilled = new URLSearchParams(window.location.search).get("text");
if (prefilled && text) text.value = prefilled;
// A/B switch for the post-filter: ?novocos runs the old single-stage model.
const noVocos = new URLSearchParams(window.location.search).has("novocos");

/** رسائل العامل تصل إنجليزية؛ تُعرَض عربيةً عند المستخدم. */
const STATUS_AR: Record<string, string> = {
  "Ready.": "جاهز.",
  "Done.": "تم.",
  "Working…": "جارٍ العمل…",
  "Starting the model": "جارٍ تشغيل النموذج",
  "Loading the model": "جارٍ تحميل النموذج",
  "Loading the phonemizer": "جارٍ تحميل المُحوِّل الصوتي",
  "Loading the sound filter": "جارٍ تحميل مرشّح الصوت",
  "Starting the sound filter": "جارٍ تشغيل مرشّح الصوت",
  "Speaking…": "يقرأ الآن…",
  "Could not start the model. Reload the page to try again.": "تعذّر تشغيل النموذج. أعد تحميل الصفحة وحاول مجدداً.",
  "Synthesis failed. Reload the page and speak again.": "فشل التخليق. أعد تحميل الصفحة ثم اضغط نُطِقْ.",
  "The text front end does not match this model — the site build is out of date.": "مُحوِّل النص لا يطابق هذا النموذج — نسخة الموقع قديمة.",
  "tiny-voca-ar only reads Arabic for now.": "يقرأ هذا النموذج العربية فقط حالياً.",
};

function translateStatus(message: string): string {
  const sentence = message.match(/^Speaking sentence (\d+) of (\d+)$/);
  if (sentence) return `يقرأ الجملة ${sentence[1]} من ${sentence[2]}`;
  return STATUS_AR[message] ?? message;
}

function setStatus(message: string, progress: number | null = null, tone: "error" | null = null) {
  if (status) {
    status.textContent = message;
    status.classList.toggle("error", tone === "error");
  }
  if (bar) {
    bar.hidden = progress === null;
    const fill = bar.firstElementChild as HTMLElement | null;
    if (fill && progress !== null) fill.style.transform = `scaleX(${Math.round(progress * 100) / 100})`;
  }
}

function update() {
  if (!speak || !text) return;
  const playing = live !== null && live.playing;
  speak.textContent = playing ? "إيقاف" : "نُطِقْ";
  speak.disabled = !playing && (busy || loadFailed || text.value.trim().length === 0);
  if (cancel) cancel.disabled = !busy;
}

function wav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const label = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i));
  };
  label(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); label(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  label(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i += 1) {
    view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function drawWave(samples: Float32Array) {
  if (!wave) return;
  wave.replaceChildren();
  const bars = Math.max(24, Math.min(240, Math.floor((wave.clientWidth || 640) / 5)));
  const span = Math.max(1, Math.floor(samples.length / bars));
  for (let i = 0; i < bars; i += 1) {
    let peak = 0;
    const start = i * span;
    for (let j = start; j < Math.min(start + span, samples.length); j += 1) {
      peak = Math.max(peak, Math.abs(samples[j]));
    }
    const bar = document.createElement("i");
    bar.style.height = `${Math.max(4, Math.min(48, peak * 64))}px`;
    wave.append(bar);
  }
}

function value(id: string, content: string) {
  const node = el(id);
  if (node) node.textContent = content;
}

function ensureWorker(): Worker {
  if (worker) return worker;
  worker = new Worker("/runtime/worker.js");
  worker.onmessage = ({ data }: MessageEvent<WorkerMessage>) => {
    if (data.type === "status") {
      if (pressed) setStatus(translateStatus(data.text), data.progress ?? null);
    } else if (data.type === "ready") {
      ready = true;
      loading = false;
      rate = data.sampleRate;
      if (pressed) setStatus(translateStatus("Ready."));
      update();
      if (pendingSpeak) {
        const req = pendingSpeak;
        pendingSpeak = null;
        worker?.postMessage({ type: "speak", id: request, ...req });
      }
    } else if (data.type === "sentence" && data.id === request) {
      phonemes.push(data.phonemes);
      if (live) live.add(data.audio, data.sampleRate);
      setStatus(translateStatus(`Speaking sentence ${data.index + 1} of ${data.total}`), (data.index + 1) / data.total);
    } else if (data.type === "done" && data.id === request) {
      busy = false;
      update();
      // Long narration has no full WAV: the page already played the streamed clauses.
      const long = data.streamOnly === true;
      const seconds = long ? (data.seconds ?? 0) : (data.audio?.length ?? 0) / data.sampleRate;
      const played = live?.end() ?? false;
      if (!long && data.audio) {
        if (url) URL.revokeObjectURL(url);
        url = URL.createObjectURL(wav(data.audio, data.sampleRate));
        if (audio) audio.src = url;
        if (!played && audio) void audio.play().catch(() => undefined);
        drawWave(data.audio);
      } else if (audio) {
        audio.removeAttribute("src");
      }
      value("m-audio", long ? `${(seconds / 60).toFixed(1)} دقيقة` : `${seconds.toFixed(1)} ث`);
      value("m-time", `${(data.totalTime / 1000).toFixed(2)} ث`);
      value("m-speed", long ? "—" : `${(seconds / (data.totalTime / 1000)).toFixed(1)}×`);
      // Read by the browser RTF test; harmless in normal use.
      (window as Window & { __tinyVocaStats?: Record<string, number> }).__tinyVocaStats = {
        seconds, modelTime: data.modelTime, vocosTime: data.vocosTime ?? 0,
        phonemeTime: data.phonemeTime, totalTime: data.totalTime,
      };
      value("m-phonemes", `${Math.round(data.phonemeTime)} ms`);
      if (phonemesNode) phonemesNode.textContent = phonemes.join("\n");
      if (result) result.hidden = false;
      setStatus(long
        ? `تمّ البثّ الطويل: ${(seconds / 60).toFixed(1)} دقيقة.`
        : bareSpoken
          ? "تم. النص العارى قد يُقرأ خطأً — النموذج يقرأ التشكيل كما كُتب."
          : translateStatus("Done."));
    } else if (data.type === "cancelled" && data.id === request) {
      busy = false;
      live?.stop();
      update();
      setStatus("أُلغيَ النطق.");
    } else if (data.type === "error") {
      busy = false;
      live?.stop();
      if (!ready) {
        loadFailed = true;
        loading = false;
        setStatus(data.plain ? translateStatus(data.message) : translateStatus("Could not start the model. Reload the page to try again."), null, "error");
      } else {
        setStatus(data.plain ? translateStatus(data.message) : translateStatus("Synthesis failed. Reload the page and speak again."), null, "error");
      }
      update();
    }
  };
  worker.onerror = () => {
    if (!ready) loadFailed = true;
    loading = false;
    busy = false;
    setStatus(translateStatus("Could not start the model. Reload the page to try again."), null, "error");
    update();
  };
  return worker;
}

/** Start the model download (about 30 MB) once. Called on a speak press, or earlier on a sign of intent. */
function warmUp() {
  if (ready || loading || loadFailed) return;
  loading = true;
  ensureWorker().postMessage({ type: "load", vocos: !noVocos });
}

// Character-echo test: stream the input one character at a time with browser APIs only.
// No model, no network. AbortController stops it between characters.
async function echoText(text: string) {
  echoing = true;
  const controller = new AbortController();
  echoController = controller;
  const signal = controller.signal;
  if (echoOutput) { echoOutput.hidden = false; echoOutput.replaceChildren(); }
  let count = 0;
  for (const char of text) {
    if (signal.aborted) break;
    await new Promise<void>((resolve) => {
      if (signal.aborted) { resolve(); return; }
      const timer = window.setTimeout(done, 40);
      function done() { clearTimeout(timer); signal.removeEventListener("abort", done); resolve(); }
      signal.addEventListener("abort", done, { once: true });
    });
    if (signal.aborted) break;
    echoOutput?.append(document.createTextNode(char));
    count += 1;
  }
  if (echoController === controller) {
    echoController = null;
    echoing = false;
    busy = false;
    update();
    setStatus(signal.aborted ? `أُلغيَ صدى الحروف بعد ${count} حرفًا.` : `تمّ صدى الحروف: ${count} حرفًا.`);
  }
}

function listen() {
  const Context = window.AudioContext ?? window.webkitAudioContext;
  if (!live && Context && createLivePlayer) {
    let context: AudioContext | null = null;
    try { context = new Context({ sampleRate: rate }); } catch { try { context = new Context(); } catch { context = null; } }
    if (context) live = createLivePlayer(context, update);
  }
  audio?.pause();
  live?.begin();
}

speak?.addEventListener("click", () => {
  if (live?.playing) { live.stop(); return; }
  if (!text) return;
  const spoken = text.value;
  if (echoMode?.checked) {
    busy = true;
    update();
    void echoText(spoken);
    return;
  }
  const arabicLetters = /[\u0600-\u06FF]/.test(spoken);
  const harakat = /[\u064B-\u0650\u0652\u0670]/.test(spoken);
  const bare = arabicLetters && !harakat;
  const strict = document.querySelector<HTMLInputElement>('input[name="tashkeel"]:checked')?.value !== "allow";
  if (bare && strict) {
    setStatus("لا تشكيل في النص. النموذج يقرأ التشكيل كما كُتب ويُخطئ في النص العارى — الصق نصًّا مُشكَّلًا، أو افتح حالة من السجل، أو اجعل التشكيل «اختياريًّا».", null, "error");
    update();
    return;
  }
  bareSpoken = bare;
  busy = true;
  phonemes = [];
  request += 1;
  listen();
  update();
  const checked = document.querySelector<HTMLInputElement>('input[name="voice"]:checked');
  const req = { text: text.value, voice: Number(checked?.value ?? 0), speed: Number(speed?.value ?? 1) };
  pressed = true;
  if (!ready) {
    pendingSpeak = req;
    setStatus("جارٍ تحميل النموذج — يحدث مرة واحدة فقط…", 0);
    warmUp();
  } else {
    setStatus(bare ? "يقرأ النص العارى وقد يُخطئ…" : "يقرأ الآن…", 0);
    ensureWorker().postMessage({ type: "speak", id: request, ...req });
  }
});

cancel?.addEventListener("click", () => {
  if (echoing) {
    echoController?.abort();
    return;
  }
  if (pendingSpeak) {
    // Still loading the model: drop the request; the load itself cannot be aborted.
    pendingSpeak = null;
    busy = false;
    setStatus("أُلغيَ النطق.");
    update();
    return;
  }
  worker?.postMessage({ type: "cancel", id: request });
  live?.stop();
  if (cancel) cancel.disabled = true;
  setStatus("جارٍ الإلغاء…");
});

text?.addEventListener("input", update);

// Intent: a pointer on speak, focus on it, or the first edit of the text. A page view alone never loads the model.
function intent() {
  if (!echoMode?.checked) warmUp();
}
speak?.addEventListener("pointerenter", intent);
speak?.addEventListener("focus", intent);
text?.addEventListener("input", intent, { once: true });
text?.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !speak?.disabled) speak?.click();
});

/* شريط التقدّم يملأ عبر transform لا width: خاصية على وحدة المعالجة الرسومية. */
function syncSlider() {
  if (!speed) return;
  speed.style.setProperty("--control-value", speed.value);
}
speed?.addEventListener("input", () => {
  if (speedValue) speedValue.textContent = Number(speed.value).toFixed(2);
  syncSlider();
});
syncSlider();

presets?.querySelectorAll<HTMLButtonElement>("button").forEach((button) => {
  button.addEventListener("click", () => {
    if (text) text.value = button.dataset.text ?? "";
    text?.focus();
    update();
  });
});
attachSeek(wave, audio);
update();
