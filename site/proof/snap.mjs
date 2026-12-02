// Screenshots and load metrics of the built site, for the optimization loop (proof/guard.sh).
//   node proof/snap.mjs <base url> <out dir>
// Writes <out>/shots/<page>-<viewport>.png (full page, after fonts load, reduced motion) and <out>/metrics.json:
// per page and viewport, a cold load (empty cache) and a warm reload: requests, bytes over the wire, FCP, LCP, CLS,
// and long-task time; plus a studio smoke run per voice (press speak, wait for the clip) with time to first audio.
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const [base, out] = process.argv.slice(2);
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
const PAGES = [
  ["studio", "/"],
  ["cases", "/cases/"],
  ["case-detail", "/cases/?case=7001-h05-2&voice=7001"],
];
const VIEWPORTS = { desktop: { width: 1366, height: 900 }, mobile: { width: 390, height: 844 } };
fs.mkdirSync(path.join(out, "shots"), { recursive: true });

const browser = await chromium.launch({ executablePath: chrome, headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });

// Web-vitals observers, installed before any page script.
const VITALS = () => {
  window.__vitals = { lcp: 0, cls: 0, longTasks: 0 };
  new PerformanceObserver((list) => { for (const e of list.getEntries()) window.__vitals.lcp = e.startTime; })
    .observe({ type: "largest-contentful-paint", buffered: true });
  new PerformanceObserver((list) => { for (const e of list.getEntries()) if (!e.hadRecentInput) window.__vitals.cls += e.value; })
    .observe({ type: "layout-shift", buffered: true });
  new PerformanceObserver((list) => { for (const e of list.getEntries()) window.__vitals.longTasks += Math.max(0, e.duration - 50); })
    .observe({ type: "longtask", buffered: true });
};

async function load(context, url) {
  const page = await context.newPage();
  await page.addInitScript(VITALS);
  const cdp = await context.newCDPSession(page);
  await cdp.send("Network.enable");
  const net = { requests: 0, bytes: 0, cached: 0, revalidated: 0 };
  cdp.on("Network.responseReceived", ({ response }) => {
    net.requests += 1;
    if (response.fromDiskCache || response.fromMemoryCache) net.cached += 1;
    if (response.status === 304) net.revalidated += 1;
  });
  cdp.on("Network.loadingFinished", ({ encodedDataLength }) => { net.bytes += encodedDataLength; });
  await page.goto(url, { waitUntil: "networkidle" });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(500);
  const vitals = await page.evaluate(() => ({
    ...window.__vitals,
    fcp: performance.getEntriesByName("first-contentful-paint")[0]?.startTime ?? null,
    domContentLoaded: performance.getEntriesByType("navigation")[0]?.domContentLoadedEventEnd ?? null,
    load: performance.getEntriesByType("navigation")[0]?.loadEventEnd ?? null,
  }));
  return { page, net, vitals };
}

const metrics = { base, pages: {}, studio: {} };
for (const [vpName, viewport] of Object.entries(VIEWPORTS)) {
  for (const [name, route] of PAGES) {
    const context = await browser.newContext({ viewport, reducedMotion: "reduce", colorScheme: "dark", locale: "ar" });
    const cold = await load(context, base + route);
    await cold.page.screenshot({ path: path.join(out, "shots", `${name}-${vpName}.png`), fullPage: true, animations: "disabled" });
    await cold.page.close();
    const warm = await load(context, base + route);          // same context: the browser cache is warm
    await warm.page.close();
    await context.close();
    metrics.pages[`${name}-${vpName}`] = { cold: { ...cold.net, ...cold.vitals }, warm: { ...warm.net, ...warm.vitals } };
  }
}

// Studio smoke: a cold visitor presses speak once per voice; time from the press to the first audio of the clip.
const context = await browser.newContext({ viewport: VIEWPORTS.desktop, reducedMotion: "reduce" });
const page = await context.newPage();
await page.addInitScript(() => {
  const Native = window.Worker; window.__msgs = [];
  window.Worker = class extends Native { constructor(...a) { super(...a); this.addEventListener("message", ({ data }) => window.__msgs.push({ type: data.type, id: data.id, t: performance.now(), n: data.audio?.length ?? null })); } };
});
// Playwright reports the worker's downloads too (CDP on the page target does not).
let studioBytes = 0;
const sizes = [];
context.on("requestfinished", (request) => sizes.push(request.sizes().then((s) => { studioBytes += s.responseBodySize + s.responseHeadersSize; })));
await page.goto(base + "/", { waitUntil: "networkidle" });
await Promise.all(sizes.splice(0));
const pageBytes = studioBytes;
const radios = await page.$$eval('input[name="voice"]', (inputs) => inputs.map((i) => ({ value: i.value, label: i.parentElement.textContent.trim() })));
for (const radio of radios) {
  if ((await page.textContent("#speak")).trim() !== "نُطِقْ") await page.click("#speak");
  await page.waitForFunction(() => document.querySelector("#speak").textContent.trim() === "نُطِقْ", null, { timeout: 30000 });
  await page.check(`input[name="voice"][value="${radio.value}"]`, { force: true });
  await page.fill("#text", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.");
  const pressed = await page.evaluate(() => performance.now());
  const before = await page.evaluate(() => window.__msgs.length);
  await page.click("#speak");
  await page.waitForFunction((n) => window.__msgs.slice(n).some((m) => m.type === "done" || m.type === "error"), before, { timeout: 180000 });
  const run = await page.evaluate(({ n, pressed }) => {
    const mine = window.__msgs.slice(n);
    const first = mine.find((m) => m.type === "sentence");
    const end = mine.find((m) => m.type === "done" || m.type === "error");
    return { ok: end.type === "done" && (end.n ?? 0) > 0, firstAudioMs: first ? first.t - pressed : null, doneMs: end.t - pressed };
  }, { n: before, pressed });
  metrics.studio[radio.label] = run;
}
await Promise.all(sizes.splice(0));
metrics.studio.modelLoadBytes = studioBytes - pageBytes;
metrics.studio.crossOriginIsolated = await page.evaluate(() => window.crossOriginIsolated);
await context.close();
await browser.close();
fs.writeFileSync(path.join(out, "metrics.json"), JSON.stringify(metrics, null, 1));
console.log(JSON.stringify({ shots: fs.readdirSync(path.join(out, "shots")).length, studio: metrics.studio }));
