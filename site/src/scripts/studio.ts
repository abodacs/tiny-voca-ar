import type { WorkerMessage } from "../types";

interface LivePlayer {
  readonly playing: boolean;
  begin(): void;
  add(samples: Float32Array, rate: number): void;
  end(): boolean;
  stop(): void;
}

const createLivePlayer = (window as unknown as { livePlayer?: (context: AudioContext, changed?: () => void) => LivePlayer }).livePlayer;

function el<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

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
const worker = new Worker("/runtime/worker.js");

const prefilled = new URLSearchParams(window.location.search).get("text");
if (prefilled && text) text.value = prefilled;

function setStatus(message: string, progress: number | null = null) {
  if (status) status.textContent = message;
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
  const bars = 48;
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

worker.onmessage = ({ data }: MessageEvent<WorkerMessage>) => {
  if (data.type === "status") {
    setStatus(data.text ?? "Working…", data.progress ?? null);
  } else if (data.type === "ready") {
    ready = true;
    rate = data.sampleRate ?? rate;
    setStatus("Ready.");
    update();
  } else if (data.type === "sentence" && data.id === request) {
    if (data.phonemes) phonemes.push(data.phonemes);
    if (live && data.audio) live.add(data.audio, data.sampleRate ?? rate);
    setStatus(`Speaking sentence ${(data.index ?? 0) + 1} of ${data.total ?? 1}`, ((data.index ?? 0) + 1) / (data.total ?? 1));
  } else if (data.type === "done" && data.id === request) {
    busy = false;
    update();
    const samples = data.audio;
    if (!samples) return;
    const seconds = samples.length / (data.sampleRate ?? rate);
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(wav(samples, data.sampleRate ?? rate));
    if (audio) audio.src = url;
    if ((!live || !live.end()) && audio) void audio.play().catch(() => undefined);
    const total = data.totalTime ?? 1;
    const value = (id: string, content: string) => { const node = el(id); if (node) node.textContent = content; };
    value("m-audio", `${seconds.toFixed(1)} s`);
    value("m-time", `${(total / 1000).toFixed(2)} s`);
    value("m-speed", `${(seconds / (total / 1000)).toFixed(1)}× real time`);
    value("m-phonemes", `${Math.round(data.phonemeTime ?? 0)} ms`);
    if (phonemesNode) phonemesNode.textContent = phonemes.join("\n");
    if (result) result.hidden = false;
    drawWave(samples);
    setStatus("Done.");
  } else if (data.type === "error") {
    busy = false;
    live?.stop();
    setStatus(data.plain ? data.message ?? "" : `Error: ${data.message ?? "unknown"}`);
    update();
  }
};

worker.onerror = (event) => setStatus(`Could not start: ${event.message}`);

function listen() {
  const Context = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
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
  busy = true;
  phonemes = [];
  request += 1;
  listen();
  update();
  setStatus("Speaking…", 0);
  const checked = document.querySelector<HTMLInputElement>('input[name="voice"]:checked');
  worker.postMessage({ type: "speak", id: request, text: text.value, voice: Number(checked?.value ?? 1), speed: Number(speed?.value ?? 1) });
});

text?.addEventListener("input", update);
text?.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !speak?.disabled) speak?.click();
});
speed?.addEventListener("input", () => {
  if (speedValue) speedValue.textContent = Number(speed.value).toFixed(2);
});
presets?.querySelectorAll<HTMLButtonElement>("button").forEach((button) => {
  button.addEventListener("click", () => {
    if (text) text.value = button.dataset.text ?? "";
    text?.focus();
    update();
  });
});
wave?.addEventListener("click", (event) => {
  if (!audio || !audio.duration || !wave) return;
  const box = wave.getBoundingClientRect();
  audio.currentTime = ((event.clientX - box.left) / box.width) * audio.duration;
});
wave?.addEventListener("keydown", (event) => {
  if (!audio || !audio.duration) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    audio.currentTime = Math.max(0, Math.min(audio.duration, audio.currentTime + (event.key === "ArrowRight" ? 5 : -5)));
  }
});

worker.postMessage({ type: "load" });
