// Drive the built site in headless Chromium: the page's own worker (Pyodide front end + ONNX Runtime Web)
// reads every case in every voice. Writes <out>/<voice>/<set>/<id>.wav (PCM 16-bit, unedited samples)
// and <out>/browser.json (load time, per-clip timings, the UI check).
//   cd site && npm i --no-save playwright-core && npx playwright-core install chromium   (once)
//   python3 proof/cases.py > /tmp/cases.json && node proof/site_proof.mjs http://127.0.0.1:4321/ /tmp/cases.json /tmp/site-proof
//   bash proof/score_site_proof.sh /tmp/site-proof local
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const [base, casesFile, out] = process.argv.slice(2);
const cases = JSON.parse(fs.readFileSync(casesFile, "utf8"));
// CHROME overrides the browser; else the Chromium build playwright-core expects; else the newest one installed.
function findChrome() {
  if (process.env.CHROME) return process.env.CHROME;
  if (fs.existsSync(chromium.executablePath())) return chromium.executablePath();
  const root = path.join(process.env.HOME ?? "", ".cache/ms-playwright");
  const builds = fs.existsSync(root) ? fs.readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.split("-")[1]) - Number(a.split("-")[1])) : [];
  for (const build of builds) {
    const candidate = path.join(root, build, "chrome-linux64/chrome");
    if (fs.existsSync(candidate)) return candidate;
  }
  return chromium.executablePath();
}
const chrome = findChrome();

function wav(samples, rate) {
  const data = Buffer.alloc(samples.length * 2);
  for (let i = 0; i < samples.length; i++) data.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32767))), i * 2);
  const head = Buffer.alloc(44);
  head.write("RIFF", 0); head.writeUInt32LE(36 + data.length, 4); head.write("WAVE", 8); head.write("fmt ", 12);
  head.writeUInt32LE(16, 16); head.writeUInt16LE(1, 20); head.writeUInt16LE(1, 22); head.writeUInt32LE(rate, 24);
  head.writeUInt32LE(rate * 2, 28); head.writeUInt16LE(2, 32); head.writeUInt16LE(16, 34); head.write("data", 36);
  head.writeUInt32LE(data.length, 40);
  return Buffer.concat([head, data]);
}

const browser = await chromium.launch({ executablePath: chrome, headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });
const page = await browser.newPage();
const consoleErrors = [];
page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text()); });
page.on("pageerror", (e) => consoleErrors.push(String(e)));

// Wrap Worker before the page's scripts run: keep a handle and record every message it posts.
await page.addInitScript(() => {
  const Native = window.Worker;
  window.__msgs = [];
  window.Worker = class extends Native {
    constructor(...args) {
      super(...args);
      window.__worker = this;
      this.addEventListener("message", ({ data }) => window.__msgs.push(data));
    }
  };
});

const started = Date.now();
await page.goto(base, { waitUntil: "load" });
// The page starts its worker on the first press of the speak button, as a visitor would.
const defaultVoice = await page.$eval('input[name="voice"]:checked', (input) => input.parentElement.textContent.trim());
await page.fill("#text", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.");
await page.click("#speak");
await page.waitForFunction(() => window.__msgs.some((m) => m.type === "ready" || (m.type === "error" && m.id === undefined)),
                           null, { timeout: 300000 });
const ready = await page.evaluate(() => window.__msgs.find((m) => m.type === "ready" || m.type === "error"));
if (ready.type !== "ready") throw new Error("worker failed to load: " + ready.message);
const loadSeconds = (Date.now() - started) / 1000;
const radios = await page.$$eval('input[name="voice"]', (inputs) =>
  inputs.map((input) => ({ value: input.value, label: input.parentElement.textContent.trim(), checked: input.checked })));
console.log(JSON.stringify({ ready: ready.voices, loadSeconds, radios, defaultVoice }));
// Let the first, queued request finish before the checks below.
await page.waitForFunction(() => window.__msgs.some((m) => m.type === "done" || (m.type === "error" && m.id !== undefined)), null, { timeout: 120000 });
const firstDone = await page.evaluate(() => window.__msgs.find((m) => m.type === "done" || m.type === "error"));
await collect(firstDone.id);

// Collect one clip: the full clip from "done", or its streamed clauses when the page streams only.
async function collect(id) {
  await page.waitForFunction((id) => window.__msgs.some((m) => m.id === id && ["done", "error", "cancelled"].includes(m.type)),
                             id, { timeout: 300000 });
  return page.evaluate((id) => {
    const mine = window.__msgs.filter((m) => m.id === id);
    const end = mine.find((m) => ["done", "error", "cancelled"].includes(m.type));
    if (end.type !== "done") return { error: end.message || end.type };
    let audio = end.audio;
    if (!audio) {
      const parts = mine.filter((m) => m.type === "sentence").sort((a, b) => a.index - b.index).map((m) => m.audio);
      audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
      let at = 0; for (const p of parts) { audio.set(p, at); at += p.length; }
    }
    window.__msgs = window.__msgs.filter((m) => m.id !== id);
    return { audio: Array.from(audio), rate: end.sampleRate, modelTime: end.modelTime, totalTime: end.totalTime };
  }, id);
}

// 1. The page itself: pick each voice radio, press the speak button, wait for the page's own clip.
const ui = [];
const uiText = "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.";
for (const radio of radios) {
  // While a clip plays, the button reads "إيقاف" (stop) and a press stops playback: stop first, as a user would.
  if ((await page.textContent("#speak")).trim() !== "نُطِقْ") await page.click("#speak");
  await page.waitForFunction(() => document.querySelector("#speak").textContent.trim() === "نُطِقْ", null, { timeout: 30000 });
  await page.check(`input[name="voice"][value="${radio.value}"]`, { force: true });
  await page.fill("#text", uiText);
  const before = await page.evaluate(() => window.__msgs.length);
  await page.click("#speak");
  await page.waitForFunction((n) => window.__msgs.slice(n).some((m) => m.type === "done" || m.type === "error"), before, { timeout: 120000 });
  const done = await page.evaluate((n) => window.__msgs.slice(n).find((m) => m.type === "done" || m.type === "error"), before);
  const clip = await collect(done.id);
  const dir = path.join(out, "ui"); fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${radio.label}.wav`), wav(clip.audio, clip.rate));
  ui.push({ voice: radio.label, ok: done.type === "done", seconds: clip.audio.length / clip.rate });
}

// 2. Every case in every voice, through the same worker the page uses.
const clips = [];
let next = 900000;
for (const [voiceIndex, voice] of ready.voices.entries()) {
  for (const item of cases) {
    const id = next++;
    await page.evaluate(({ id, text, voice }) => window.__worker.postMessage({ type: "speak", id, text, voice, speed: 1 }),
                        { id, text: item.text, voice: voiceIndex });
    const clip = await collect(id);
    if (clip.error) { clips.push({ voice, set: item.set, id: item.id, error: clip.error }); continue; }
    const dir = path.join(out, voice, item.set); fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, `${item.id}.wav`), wav(clip.audio, clip.rate));
    clips.push({ voice, set: item.set, id: item.id, seconds: clip.audio.length / clip.rate,
                 modelMs: clip.modelTime, totalMs: clip.totalTime });
  }
}

const crossOriginIsolated = await page.evaluate(() => window.crossOriginIsolated);
fs.writeFileSync(path.join(out, "browser.json"), JSON.stringify({ base, loadSeconds, voices: ready.voices, radios, defaultVoice, ui,
  crossOriginIsolated, consoleErrors, clips }, null, 1));
console.log(JSON.stringify({ ui, clips: clips.length, errors: clips.filter((c) => c.error).length, consoleErrors: consoleErrors.length }));
await browser.close();
