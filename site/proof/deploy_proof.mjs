// Prove a built or deployed site serves the pinned models and runs both stages.
//
//   node proof/deploy_proof.mjs <base-url> <out-dir>
//
// Checks the served bytes (sha256 and size from expected-assets.json), the worker
// VERSION, then drives the page's own worker: ready.vocos, both voices, a non-empty
// clip with vocosTime > 0, ?novocos off, the case player, and a clean console.
import { chromium } from "playwright-core";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const [baseArg, out] = process.argv.slice(2);
if (!baseArg || !out) throw new Error("usage: node proof/deploy_proof.mjs <base-url> <out-dir>");
const base = baseArg.replace(/\/$/, "");
const here = path.dirname(fileURLToPath(import.meta.url));
const expected = JSON.parse(fs.readFileSync(path.join(here, "expected-assets.json"), "utf8"));
const text = "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.";
const problems = [];
const result = { base, checkedAt: new Date().toISOString(), assets: {}, worker: {}, browser: {}, cases: {}, problems };

function fail(message) {
  problems.push(message);
}

function wav(samples, rate) {
  const data = Buffer.alloc(samples.length * 2);
  for (let i = 0; i < samples.length; i++) {
    data.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32767))), i * 2);
  }
  const head = Buffer.alloc(44);
  head.write("RIFF", 0); head.writeUInt32LE(36 + data.length, 4); head.write("WAVE", 8); head.write("fmt ", 12);
  head.writeUInt32LE(16, 16); head.writeUInt16LE(1, 20); head.writeUInt16LE(1, 22); head.writeUInt32LE(rate, 24);
  head.writeUInt32LE(rate * 2, 28); head.writeUInt16LE(2, 32); head.writeUInt16LE(16, 34); head.write("data", 36);
  head.writeUInt32LE(data.length, 40);
  return Buffer.concat([head, data]);
}

// Assets: fetch and hash the exact bytes the browser receives.
for (const [urlPath, want] of Object.entries(expected.assets)) {
  const response = await fetch(`${base}${urlPath}?proof=${Date.now()}`, { headers: { "cache-control": "no-cache" } });
  const bytes = Buffer.from(await response.arrayBuffer());
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const type = response.headers.get("content-type") ?? "";
  const htmlFallback = want.binary && type.includes("text/html");
  result.assets[urlPath] = { status: response.status, bytes: bytes.length, sha256, type, htmlFallback };
  if (response.status !== 200) fail(`${urlPath}: HTTP ${response.status}`);
  if (htmlFallback) fail(`${urlPath}: served HTML instead of the binary`);
  if (bytes.length !== want.bytes) fail(`${urlPath}: ${bytes.length} bytes, expected ${want.bytes}`);
  if (sha256 !== want.sha256) fail(`${urlPath}: sha256 ${sha256}, expected ${want.sha256}`);
}

const workerResponse = await fetch(`${base}/runtime/worker.js?proof=${Date.now()}`, { headers: { "cache-control": "no-cache" } });
const workerSource = await workerResponse.text();
const version = workerSource.match(/const VERSION = "([^"]+)"/)?.[1] ?? null;
result.worker = { status: workerResponse.status, version, expected: expected.workerVersion };
if (workerResponse.status !== 200) fail(`worker.js: HTTP ${workerResponse.status}`);
if (version !== expected.workerVersion) fail(`worker.js: VERSION ${version}, expected ${expected.workerVersion}`);

// Browser: the page's own worker, both voices, with and without the filter.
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

const browser = await chromium.launch({ executablePath: findChrome(), headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });
fs.mkdirSync(out, { recursive: true });

async function runPage(url) {
  const context = await browser.newContext();
  const page = await context.newPage();
  const consoleErrors = [];
  const networkErrors = [];
  page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text().slice(0, 300)); });
  page.on("pageerror", (e) => consoleErrors.push(String(e).slice(0, 300)));
  page.on("response", (r) => {
    if (r.status() >= 400 && new URL(r.url()).origin === new URL(base).origin) networkErrors.push(`${r.status()} ${r.url()}`);
  });
  page.on("requestfailed", (r) => {
    // A media element's preload is aborted when the page or browser closes; not a server failure.
    if ((r.failure()?.errorText ?? "").includes("ERR_ABORTED")) return;
    if (new URL(r.url()).origin === new URL(base).origin) networkErrors.push(`failed ${r.url()} ${r.failure()?.errorText ?? ""}`);
  });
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
  await page.goto(url, { waitUntil: "load" });
  await page.fill("#text", text);
  await page.click("#speak");
  await page.waitForFunction(() => window.__msgs.some((m) => m.type === "ready" || (m.type === "error" && m.id === undefined)),
                             null, { timeout: 300000 });
  const ready = await page.evaluate(() => window.__msgs.find((m) => m.type === "ready" || (m.type === "error" && m.id === undefined)));
  if (ready.type !== "ready") {
    fail(`${url}: worker failed: ${ready.message}`);
    await context.close();
    return { ready, consoleErrors, networkErrors, loadSeconds: (Date.now() - started) / 1000 };
  }
  await page.waitForFunction(() => window.__msgs.some((m) => (m.type === "done" || m.type === "error") && m.id !== undefined),
                             null, { timeout: 300000 });
  const first = await page.evaluate(() => window.__msgs.find((m) => (m.type === "done" || m.type === "error") && m.id !== undefined));
  const clip = await page.evaluate(() => {
    const end = window.__msgs.find((m) => m.type === "done" && m.id !== undefined);
    if (!end) return null;
    return { id: end.id, rate: end.sampleRate, seconds: end.audio.length / end.sampleRate, modelTime: end.modelTime,
             vocosTime: end.vocosTime ?? 0, phonemeTime: end.phonemeTime, totalTime: end.totalTime,
             audio: Array.from(end.audio) };
  });
  const loadSeconds = (Date.now() - started) / 1000;
  const crossOriginIsolated = await page.evaluate(() => window.crossOriginIsolated);
  return { ready, done: first, clip, loadSeconds, crossOriginIsolated, consoleErrors, networkErrors, page, context };
}

const filteredPage = await runPage(base);
result.browser = {
  loadSeconds: filteredPage.loadSeconds,
  crossOriginIsolated: filteredPage.crossOriginIsolated,
  voices: filteredPage.ready?.voices ?? null,
  vocos: filteredPage.ready?.vocos ?? null,
  consoleErrors: filteredPage.consoleErrors,
  networkErrors: filteredPage.networkErrors,
};
if (filteredPage.ready?.type !== "ready") {
  fail(`page: worker did not become ready`);
} else {
  if (filteredPage.ready.vocos !== true) fail(`page: ready.vocos is ${filteredPage.ready.vocos}, expected true`);
  for (const voice of ["7001", "7003"]) if (!filteredPage.ready.voices.includes(voice)) fail(`page: voices missing ${voice}`);
}
if (!filteredPage.clip) {
  fail(`page: no finished clip for the default voice`);
} else {
  const clip = filteredPage.clip;
  result.browser.clip = { seconds: clip.seconds, modelTime: clip.modelTime, vocosTime: clip.vocosTime, totalTime: clip.totalTime };
  if (clip.seconds < 0.5) fail(`page: clip is only ${clip.seconds.toFixed(2)} s`);
  if (!(clip.vocosTime > 0)) fail(`page: vocosTime is ${clip.vocosTime}, expected > 0`);
  fs.writeFileSync(path.join(out, "studio-7003.wav"), wav(clip.audio, clip.rate));
}
for (const error of filteredPage.consoleErrors) fail(`console: ${error}`);
for (const error of filteredPage.networkErrors) fail(`network: ${error}`);
if (filteredPage.crossOriginIsolated !== true) fail(`page: crossOriginIsolated is ${filteredPage.crossOriginIsolated}`);

// The other voice, driven through the same worker.
if (filteredPage.page) {
  const id = 900001;
  await filteredPage.page.evaluate(([text, id]) => window.__worker.postMessage({ type: "speak", id, text, voice: 0, speed: 1 }), [text, id]);
  await filteredPage.page.waitForFunction((id) => window.__msgs.some((m) => m.id === id && ["done", "error"].includes(m.type)), id, { timeout: 120000 });
  const other = await filteredPage.page.evaluate((id) => {
    const end = window.__msgs.find((m) => m.id === id && ["done", "error"].includes(m.type));
    if (end.type !== "done") return { error: end.message ?? end.type };
    return { rate: end.sampleRate, seconds: end.audio.length / end.sampleRate, vocosTime: end.vocosTime ?? 0, audio: Array.from(end.audio) };
  }, id);
  result.browser.otherVoice = { seconds: other.seconds, vocosTime: other.vocosTime, error: other.error ?? null };
  if (other.error) fail(`page: 7001 failed: ${other.error}`);
  else {
    if (other.seconds < 0.5) fail(`page: 7001 clip is only ${other.seconds.toFixed(2)} s`);
    if (!(other.vocosTime > 0)) fail(`page: 7001 vocosTime is ${other.vocosTime}, expected > 0`);
    fs.writeFileSync(path.join(out, "studio-7001.wav"), wav(other.audio, other.rate));
  }
  await filteredPage.page.screenshot({ path: path.join(out, "studio.png"), fullPage: true });
}

// The filter can be turned off from the URL; that path must not run it.
const dryPage = await runPage(`${base}/?novocos`);
result.browser.novocos = { vocos: dryPage.ready?.vocos ?? null, vocosTime: dryPage.clip?.vocosTime ?? null };
if (dryPage.ready?.vocos !== false) fail(`?novocos: ready.vocos is ${dryPage.ready?.vocos}, expected false`);
if (dryPage.clip && dryPage.clip.vocosTime !== 0) fail(`?novocos: vocosTime is ${dryPage.clip.vocosTime}, expected 0`);
if (dryPage.consoleErrors.length) for (const error of dryPage.consoleErrors) fail(`console (?novocos): ${error}`);

// The case register's first clip must play.
if (filteredPage.page) {
  await filteredPage.page.goto(`${base}/cases/`, { waitUntil: "load" });
  const source = await filteredPage.page.getAttribute("#detail-audio", "src");
  const url = new URL(source, base).href;
  const response = await fetch(url);
  const bytes = (await response.arrayBuffer()).byteLength;
  const type = response.headers.get("content-type") ?? "";
  result.cases = { source: url, status: response.status, bytes, type };
  if (response.status !== 200) fail(`cases: ${url} HTTP ${response.status}`);
  if (bytes < 1000) fail(`cases: ${url} is only ${bytes} bytes`);
  if (type.includes("text/html")) fail(`cases: ${url} served HTML`);
  await filteredPage.page.screenshot({ path: path.join(out, "cases.png"), fullPage: true });
}

await browser.close();
fs.writeFileSync(path.join(out, "proof.json"), JSON.stringify(result, null, 1) + "\n");
console.log(JSON.stringify({ base, problems, browser: result.browser, worker: result.worker, cases: result.cases }, null, 1));
if (problems.length) process.exit(1);
