// Browser real-time factor for the two-stage chain: TTS ONNX, then the Vocos ONNX
// post-filter, both in the page's own worker. The worker reports the model time and
// the filter time separately in every "done" message.
//
//   node site/proof/rtf_vocos.mjs http://127.0.0.1:4321 /tmp/rtf 'نص عربي'
//
// It loads the page twice (plain, then ?novocos) and talks to the worker directly:
// the button turns into a stop control while audio plays, so it drives
// postMessage instead. The worker is the code under test.
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const [base, out, ...extra] = process.argv.slice(2);
if (!base) throw new Error("usage: node site/proof/rtf_vocos.mjs <url> <out-dir> [text...]");
const texts = extra.length ? extra : ["مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ."];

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

const browser = await chromium.launch({ executablePath: findChrome(), headless: true });
const rows = [];
for (const filtered of [false, true]) {
  const context = await browser.newContext();
  const page = await context.newPage();
  const errors = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text().slice(0, 300)); });
  page.on("pageerror", (e) => errors.push(String(e).slice(0, 300)));
  // Keep the worker handle and every message it posts.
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
  await page.goto(filtered ? base : `${base}?novocos`, { waitUntil: "load" });
  // One button press starts the worker, as a visitor does. The text is one clause.
  await page.fill("#text", texts[0]);
  await page.click("#speak");
  await page.waitForFunction(() => window.__msgs.some((m) => m.type === "ready" || (m.type === "error" && m.id === undefined)),
                             null, { timeout: 600000 });
  const ready = await page.evaluate(() => window.__msgs.find((m) => m.type === "ready"));
  if (!ready) throw new Error(`worker did not become ready: ${errors.join(" | ")}`);
  rows.push({ vocos: filtered, loadSeconds: (Date.now() - started) / 1000, note: "load" });
  // The press that queued before ready already ran; wait for its "done".
  await page.waitForFunction(() => window.__msgs.some((m) => m.type === "done" || m.type === "error"),
                             null, { timeout: 600000 });

  let id = 1000;
  for (const text of texts) {
    id += 1;
    // Send "speak" as the page would. The worker phonemizes the text itself, so
    // the measured time is the same path a visitor's press takes.
    await page.evaluate(([text, id]) => {
      window.__worker.postMessage({ type: "speak", id, text, voice: 0, speed: 1 });
    }, [text, id]);
    await page.waitForFunction((id) => window.__msgs.some((m) => m.id === id && ["done", "error", "cancelled"].includes(m.type)),
                               id, { timeout: 600000 });
    const message = await page.evaluate((id) => window.__msgs.find((m) => m.id === id && ["done", "error", "cancelled"].includes(m.type)), id);
    if (message.type !== "done") throw new Error(`speak ${id} failed: ${message.type} ${message.message ?? ""}`);
    const seconds = message.audio ? message.audio.length / message.sampleRate : message.seconds;
    const row = {
      vocos: filtered, ready: ready.vocos === true,
      seconds, modelTime: message.modelTime, vocosTime: message.vocosTime ?? 0,
      phonemeTime: message.phonemeTime, totalTime: message.totalTime,
      rtf: seconds / (message.totalTime / 1000),
      synthesisRate: seconds / (message.modelTime / 1000),
    };
    rows.push(row);
    console.log(JSON.stringify(row));
  }
  if (errors.length) console.log(JSON.stringify({ vocos: filtered, pageErrors: errors.slice(0, 3) }));
  await context.close();
}
await browser.close();
if (out) {
  fs.mkdirSync(out, { recursive: true });
  fs.writeFileSync(path.join(out, "rtf_vocos.json"), JSON.stringify(rows, null, 1));
  console.log(`wrote ${path.join(out, "rtf_vocos.json")}`);
}
