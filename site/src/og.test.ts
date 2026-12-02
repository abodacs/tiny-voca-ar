/// <reference types="node" />
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { experimental_AstroContainer as AstroContainer } from "astro/container";
import { describe, expect, it } from "vitest";
import config from "../astro.config.mts";
import { cardHtml, siteTheme } from "../scripts/og-image.ts";
import { OG_IMAGE, TAGLINE } from "./og";

type Component = Parameters<AstroContainer["renderToString"]>[0];
// Typed as a plain string: the type-aware linter cannot resolve .astro files (Vite can).
const { default: SiteLayout } = (await import("./layouts/SiteLayout.astro" as string)) as { default: Component };
const site = (path: string) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const title = "tiny-voca-ar — سجل الحالات";
const description = "حالات نطق عربية موثَّقة بصوت حقيقي.";

async function head(url: string) {
  const container = await AstroContainer.create({ astroConfig: { site: config.site } });
  const html = await container.renderToString(SiteLayout, { props: { title, description }, request: new Request(url) });
  const meta = Object.fromEntries([...html.matchAll(/<meta (?:property|name)="([^"]+)" content="([^"]*)"/g)].map((m) => [m[1], m[2]]));
  return { meta, canonical: /<link rel="canonical" href="([^"]+)"/.exec(html)?.[1] };
}

describe("social preview tags", () => {
  it("point at the card with an absolute URL on the configured site", async () => {
    const { meta, canonical } = await head("http://localhost:4321/cases/?case=7001-h05-2&voice=7001");
    const image = new URL(OG_IMAGE.path, config.site).href;
    expect(config.site).toMatch(/^https:\/\//);
    expect(image).toBe("https://tiny-voca-ar-site.pages.dev/og.png");
    expect(meta["og:image"]).toBe(image);
    expect(meta["twitter:image"]).toBe(image);
    expect(meta["og:image:width"]).toBe("1200");
    expect(meta["og:image:height"]).toBe("630");
    expect(meta["og:image:type"]).toBe("image/png");
    expect(meta["og:image:alt"]).toMatch(/[؀-ۿ]/);
    // The query string (a shared case) is not part of the canonical page.
    expect(canonical).toBe(new URL("/cases/", config.site).href);
    expect(meta["og:url"]).toBe(canonical);
  });

  it("describe the page in Arabic as a large-image card", async () => {
    const { meta } = await head("http://localhost:4321/");
    expect(meta).toMatchObject({
      "og:type": "website",
      "og:site_name": "tiny-voca-ar",
      "og:title": title,
      "og:description": description,
      "og:locale": "ar_AR",
      "twitter:card": "summary_large_image",
      "twitter:title": title,
      "twitter:description": description,
    });
  });
});

describe("social preview card", () => {
  it("has a committed fallback: a 1200x630 PNG under the size budget", () => {
    const png = readFileSync(site(`public${OG_IMAGE.path}`));
    expect(png.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([OG_IMAGE.width, OG_IMAGE.height]);
    expect(png.length).toBeLessThan(OG_IMAGE.maxBytes);
  });

  it("repeats the site's own tagline, colours, and fonts", () => {
    expect(readFileSync(site("src/layouts/SiteLayout.astro"), "utf8")).toContain(TAGLINE);
    const theme = siteTheme(readFileSync(site("src/styles/global.css"), "utf8"));
    expect(theme).toMatchObject({ bg: "#141310", ink: "#ece6da", accent: "#e0703f" });
    const html = cardHtml(theme);
    expect(html).toContain(TAGLINE);
    expect(html).toContain("/fonts/thmanyahseriftext-Regular.woff2");
  });

  it("lets crawlers read every page", () => {
    expect(readFileSync(site("public/robots.txt"), "utf8")).toBe("User-agent: *\nAllow: /\n");
  });
});
