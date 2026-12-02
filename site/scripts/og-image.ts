// Renders the social preview card (src/og.ts) into the build output, in Chromium: SVG renderers such as Satori
// shape Arabic badly, and the card must use the site's own fonts. Serves dist/ on a free local port, opens a card
// page that exists only in this server (so it never ships), screenshots it at 1200x630, and compresses the PNG.
// Without a browser it leaves dist alone: the committed copy in public/ (copied into dist by Astro) ships instead.
//   node scripts/og-image.ts [dist dir]      (the build runs it through the integration in scripts/images.ts)
// To refresh the committed fallback after a design change: build, then copy dist/og.png to public/og.png.
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { OG_IMAGE, TAGLINE } from "../src/og.ts";

type Log = { info(message: string): void; warn(message: string): void };
const SITE = fileURLToPath(new URL("..", import.meta.url));
// Build tools load through Node's own require, when the build reaches them: Astro closes the Vite module runner
// that loaded astro.config before astro:build:done, so a dynamic import() fails there.
export const buildRequire = createRequire(import.meta.url);
export type SharpFn = typeof import("sharp").default;
const CARD = "/__og-card.html";
const TYPES: Record<string, string> = { ".woff2": "font/woff2", ".css": "text/css", ".svg": "image/svg+xml", ".html": "text/html; charset=utf-8" };

// CHROME overrides the browser; else the Chromium build playwright-core expects; else the newest one installed.
// Same order as proof/snap.mjs, but no browser at all is a normal case here (it returns null).
export function findChrome(expected: string): string | null {
  if (process.env.CHROME) return fs.existsSync(process.env.CHROME) ? process.env.CHROME : null;
  if (fs.existsSync(expected)) return expected;
  const root = path.join(process.env.HOME ?? "", ".cache/ms-playwright");
  const builds = fs.existsSync(root) ? fs.readdirSync(root).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.split("-")[1]) - Number(a.split("-")[1])) : [];
  for (const build of builds) {
    const candidate = path.join(root, build, "chrome-linux64/chrome");
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

// The site's palette and font faces, read from its stylesheet so the card cannot drift from the site.
export function siteTheme(css: string) {
  const colour = (name: string) => {
    const match = new RegExp(`--color-${name}:\\s*(#[0-9a-fA-F]{3,8})`).exec(css);
    if (!match) throw new Error(`global.css has no --color-${name}`);
    return match[1];
  };
  return {
    bg: colour("bg"), panel: colour("panel"), ink: colour("ink"), muted: colour("muted"), line: colour("line"), accent: colour("accent"),
    fontFaces: (css.match(/@font-face\s*\{[^}]*\}/g) ?? []).join("\n"),
  };
}

export function cardHtml(theme: ReturnType<typeof siteTheme>): string {
  const { bg, panel, ink, muted, line, accent, fontFaces } = theme;
  // The favicon's mark (layouts/SiteLayout.astro), drawn large.
  const mark = `<svg viewBox="0 0 32 32" width="112" height="112" aria-hidden="true"><rect width="32" height="32" rx="7" fill="${panel}"/>`
    + `<path d="M8 13v6M12 9v14M16 12v8M20 7v18M24 13v6" stroke="${accent}" stroke-width="2.4" stroke-linecap="round"/></svg>`;
  return `<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>
${fontFaces}
html, body { margin: 0; width: ${OG_IMAGE.width}px; height: ${OG_IMAGE.height}px; background: ${bg}; color: ${ink}; }
body { box-sizing: border-box; padding: 80px 80px 84px; display: flex; flex-direction: column; justify-content: space-between;
  font-family: "Thmanyah Serif Text", serif; -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
  border-block-end: 6px solid ${accent}; }
svg { display: block; }
.brand { margin: 0; font-size: 136px; font-weight: 500; line-height: 1; letter-spacing: -0.03em; }
.brand span span { color: ${accent}; }
.tagline { margin: 34px 0 0; padding-top: 30px; border-top: 2px solid ${line}; font-size: 32px; line-height: 1.5; color: ${muted}; white-space: nowrap; }
</style></head><body>
${mark}
<div><p class="brand"><span dir="ltr" translate="no">tiny-voca-ar<span>.</span></span></p><p class="tagline">${TAGLINE}</p></div>
</body></html>`;
}

// Serves dist/ plus the card page, which lives only in this server.
function serve(dist: string, card: string): Promise<http.Server> {
  const root = path.resolve(dist);
  const server = http.createServer((request, response) => {
    const url = new URL(request.url ?? "/", "http://localhost");
    if (url.pathname === CARD) return void response.writeHead(200, { "content-type": TYPES[".html"] }).end(card);
    const file = path.resolve(root, `.${decodeURIComponent(url.pathname)}`);
    if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) return void response.writeHead(404).end();
    response.writeHead(200, { "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" });
    fs.createReadStream(file).pipe(response);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

// Returns the written file's path and sizes, or null when no browser could render the card (the fallback ships).
export async function renderOgImage(dist: string, log: Log = console): Promise<{ file: string; rawBytes: number; bytes: number } | null> {
  let chromium: typeof import("playwright-core").chromium, sharp: SharpFn;
  try {
    ({ chromium } = buildRequire("playwright-core") as typeof import("playwright-core"));
    sharp = buildRequire("sharp") as SharpFn;
  } catch (error) {
    log.warn(`og image: playwright-core or sharp did not load (${error instanceof Error ? error.message : String(error)}); shipping the committed public/og.png`);
    return null;
  }
  const chrome = findChrome(chromium.executablePath());
  if (!chrome) {
    log.warn("og image: no Chromium found (set CHROME to one); shipping the committed public/og.png");
    return null;
  }
  const card = cardHtml(siteTheme(fs.readFileSync(path.join(SITE, "src/styles/global.css"), "utf8")));
  const server = await serve(dist, card);
  let shot: Buffer;
  try {
    const browser = await chromium.launch({ executablePath: chrome, headless: true });
    try {
      const page = await browser.newPage({ viewport: { width: OG_IMAGE.width, height: OG_IMAGE.height }, deviceScaleFactor: 1 });
      await page.goto(`http://127.0.0.1:${(server.address() as AddressInfo).port}${CARD}`, { waitUntil: "networkidle" });
      const fonts = await page.evaluate(async () => {
        await document.fonts.ready;
        return [...document.fonts].filter((face) => face.status === "loaded").map((face) => `${face.family} ${face.weight}`);
      });
      if (!fonts.some((face) => face.includes("Thmanyah Serif Text"))) throw new Error(`the card's font did not load (${fonts.join(", ") || "none"})`);
      const overflow = await page.evaluate(() => [...document.querySelectorAll("p")].filter((p) => p.scrollWidth > p.clientWidth).map((p) => `${p.className} ${p.scrollWidth}px > ${p.clientWidth}px`));
      if (overflow.length) throw new Error(`a line of the card overflows its box: ${overflow.join(", ")}`);
      shot = await page.screenshot({ type: "png", animations: "disabled" });
    } finally {
      await browser.close();
    }
  } catch (error) {
    log.warn(`og image: Chromium could not render the card (${error instanceof Error ? error.message : String(error)}); shipping the committed public/og.png`);
    return null;
  } finally {
    server.closeAllConnections();
    server.close();
  }
  // A flat dark card with text: a 64-colour palette PNG keeps the text edges clean (no JPEG ringing) and small.
  const png = await sharp(shot).png({ palette: true, colours: 64, dither: 0.5, effort: 10, compressionLevel: 9 }).toBuffer();
  const file = path.join(dist, OG_IMAGE.path);
  fs.writeFileSync(file, png);
  log.info(`og image: rendered ${OG_IMAGE.path} ${OG_IMAGE.width}x${OG_IMAGE.height}, ${shot.length} -> ${png.length} bytes`);
  if (png.length > OG_IMAGE.maxBytes) log.warn(`og image: ${png.length} bytes is over the ${OG_IMAGE.maxBytes}-byte budget (src/og.ts)`);
  return { file, rawBytes: shot.length, bytes: png.length };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await renderOgImage(path.resolve(process.argv[2] ?? path.join(SITE, "dist")));
}
