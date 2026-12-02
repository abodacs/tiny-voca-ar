// Verify a listening page really plays: each <audio> loads and decodes, and Chromium
// reports a real duration. Prints per-file status and the page's own errors.
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const [url] = process.argv.slice(2);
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
const page = await browser.newPage();
const errors = [];
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text().slice(0, 200)); });
page.on("pageerror", (e) => errors.push("pageerror " + String(e).slice(0, 200)));
page.on("requestfailed", (r) => errors.push("failed " + r.url() + " " + (r.failure()?.errorText ?? "")));
await page.goto(url, { waitUntil: "load" });

const report = await page.evaluate(async () => {
  const players = [...document.querySelectorAll("audio")];
  const rows = [];
  for (const a of players) {
    const row = { src: a.getAttribute("src") };
    try {
      a.load();
      await new Promise((resolve, reject) => {
        if (a.readyState >= 1 && a.duration) return resolve();
        a.addEventListener("loadedmetadata", () => resolve(), { once: true });
        a.addEventListener("error", () => reject(new Error(a.error ? `code ${a.error.code}` : "error")), { once: true });
        setTimeout(() => reject(new Error("timeout")), 15000);
      });
      row.duration = Math.round(a.duration * 100) / 100;
      // Can it actually produce sound? Play a moment and read currentTime moving.
      a.muted = true;
      try { await a.play(); await new Promise((r) => setTimeout(r, 250)); row.playable = a.currentTime > 0; a.pause(); }
      catch (e) { row.playable = false; row.playError = String(e).slice(0, 80); }
    } catch (e) {
      row.error = String(e).slice(0, 120);
    }
    rows.push(row);
  }
  return rows;
});

const bad = report.filter((r) => r.error || r.playable === false);
console.log(JSON.stringify({ clips: report.length, ok: report.length - bad.length, bad: bad.slice(0, 5), errors: errors.slice(0, 5) }, null, 1));
await browser.close();
if (bad.length) process.exitCode = 1;
