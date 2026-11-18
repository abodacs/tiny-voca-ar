import type { LivePlayer, WorkerMessage } from "../types";
import { attachSeek, el } from "./dom";

const createLivePlayer = window.livePlayer;

const text = el<HTMLTextAreaElement>("text");
const speak = el<HTMLButtonElement>("speak");
const status = el<HTMLParagraphElement>("status");
const bar = el<HTMLDivElement>("bar");
const result = el<HTMLElement>("result");
const audio = el<HTMLAudioElement>("audio");
const wave = el<HTMLDivElement>("wave");
const speed = el<HTMLInputElement>("speed");
const speedValue = el<HTMLOutputElement>("speed-value");
const phonemesNode = el<HTMLPreElement>("phonemes");
const presets = el<HTMLDivElement>("presets");

let ready = false;
let busy = false;
let request = 0;
let rate = 24000;
let url: string | null = null;
let live: LivePlayer | null = null;
let phonemes: string[] = [];
let bareSpoken = false;
const worker = new Worker("/runtime/worker.js");

const prefilled = new URLSearchParams(window.location.search).get("text");
if (prefilled && text) text.value = prefilled;

function setStatus(message: string, progress: number | null = null, tone: "error" | null = null) {
  if (status) {
    status.textContent = message;
    status.classList.toggle("error", tone === "error");
  }
  if (bar) {
    bar.hidden = progress === null;
    const fill = bar.firstElementChild as HTMLElement | null;
    if (fill && progress !== null) fill.style.width = `${Math.round(progress * 100)}%`;
  }
}

function update() {
  if (!speak || !text) return;
  const playing = live !== null && live.playing;
  speak.textContent = playing ? "Stop" : "Speak";
  speak.disabled = !playing && (!ready || busy || text.value.trim().length === 0);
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

worker.onmessage = ({ data }: MessageEvent<WorkerMessage>) => {
  if (data.type === "status") {
    setStatus(data.text, data.progress ?? null);
  } else if (data.type === "ready") {
    ready = true;
    rate = data.sampleRate;
    setStatus("Ready.");
    update();
  } else if (data.type === "sentence" && data.id === request) {
    phonemes.push(data.phonemes);
    if (live) live.add(data.audio, data.sampleRate);
    setStatus(`Speaking sentence ${data.index + 1} of ${data.total}`, (data.index + 1) / data.total);
  } else if (data.type === "done" && data.id === request) {
    busy = false;
    update();
    const seconds = data.audio.length / data.sampleRate;
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(wav(data.audio, data.sampleRate));
    if (audio) audio.src = url;
    if ((!live || !live.end()) && audio) void audio.play().catch(() => undefined);
    value("m-audio", `${seconds.toFixed(1)} s`);
    value("m-time", `${(data.totalTime / 1000).toFixed(2)} s`);
    value("m-speed", `${(seconds / (data.totalTime / 1000)).toFixed(1)}× real time`);
    value("m-phonemes", `${Math.round(data.phonemeTime)} ms`);
    if (phonemesNode) phonemesNode.textContent = phonemes.join("\n");
    if (result) result.hidden = false;
    drawWave(data.audio);
    setStatus(bareSpoken ? "Done. Bare text may be misread — the model reads diacritics as written." : "Done.");
  } else if (data.type === "error") {
    busy = false;
    live?.stop();
    setStatus(data.plain ? data.message : "Synthesis failed. Reload the page and speak again.", null, "error");
    update();
  }
};

worker.onerror = () => setStatus("Could not start the model. Reload the page to try again.", null, "error");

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
  const arabicLetters = /[\u0600-\u06FF]/.test(spoken);
  const harakat = /[\u064B-\u0650\u0652\u0670]/.test(spoken);
  const bare = arabicLetters && !harakat;
  const strict = document.querySelector<HTMLInputElement>('input[name="tashkeel"]:checked')?.value !== "allow";
  if (bare && strict) {
    setStatus("No tashkeel found. The model reads diacritics as written and misreads bare text — paste fully vocalised Arabic, load a case from the register, or set Tashkeel to Allow bare.", null, "error");
    update();
    return;
  }
  bareSpoken = bare;
  busy = true;
  phonemes = [];
  request += 1;
  listen();
  update();
  setStatus(bare ? "Speaking bare text — it may be misread…" : "Speaking…", 0);
  const checked = document.querySelector<HTMLInputElement>('input[name="voice"]:checked');
  worker.postMessage({ type: "speak", id: request, text: text.value, voice: Number(checked?.value ?? 1), speed: Number(speed?.value ?? 1) });
});

text?.addEventListener("input", update);
text?.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !speak?.disabled) speak?.click();
});

/* The slider fill reads --control-value; min/max live as CSS defaults. */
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

worker.postMessage({ type: "load" });
