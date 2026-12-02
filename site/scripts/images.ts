// Astro integration: after the build, render the social preview card (scripts/og-image.ts), then re-encode every
// raster image in the build output with sharp and keep a result only when it is smaller. It reads and writes
// dist/ only, never the source files, so a repeat build starts from the same originals (no loss build to build).
// PNG is re-encoded losslessly; JPEG, WebP, and AVIF are re-encoded lossily at the settings below.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { AstroIntegration, AstroIntegrationLogger } from "astro";
import type { Sharp } from "sharp";
import { buildRequire, renderOgImage, type SharpFn } from "./og-image.ts";

const EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".avif"]);
// The pinned Pyodide and ONNX Runtime builds ship as they are (their files must match their build).
const SKIP_DIRS = ["runtime/vendor"];

function* walk(dir: string): Generator<string> {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* walk(full);
    else if (EXTENSIONS.has(path.extname(entry.name).toLowerCase())) yield full;
  }
}

// One re-encode per format. null: leave the file as it is (sharp would drop something it holds).
async function encode(sharp: SharpFn, file: string, input: Buffer): Promise<Buffer | null> {
  const ext = path.extname(file).toLowerCase();
  if (ext === ".png") {
    // libvips reads only the first frame of an animated PNG, and 16-bit PNGs would come back as 8-bit.
    if (input.includes("acTL")) return null;
    const image = sharp(input);
    if ((await image.metadata()).depth !== "uchar") return null;
    return image.png({ compressionLevel: 9, effort: 10, adaptiveFiltering: true, palette: false }).toBuffer();
  }
  const animated: Sharp = sharp(input, { animated: true }).autoOrient();
  if (ext === ".webp") {
    // A lossless WebP (VP8L) stays lossless.
    return input.includes("VP8L") ? animated.webp({ lossless: true, effort: 6 }).toBuffer() : animated.webp({ quality: 80, effort: 6, smartSubsample: true }).toBuffer();
  }
  if (ext === ".avif") return animated.avif({ quality: 55, effort: 6 }).toBuffer();
  return sharp(input).autoOrient().jpeg({ mozjpeg: true, quality: 80 }).toBuffer();
}

export async function compressImages(dist: string, log: Pick<AstroIntegrationLogger, "info" | "warn">) {
  let sharp: SharpFn;
  try {
    sharp = buildRequire("sharp") as SharpFn;
  } catch (error) {
    log.warn(`images: sharp did not load (${error instanceof Error ? error.message : String(error)}); images ship uncompressed`);
    return { files: 0, kept: 0, before: 0, after: 0 };
  }
  const skip = SKIP_DIRS.map((dir) => path.join(dist, dir) + path.sep);
  const total = { files: 0, kept: 0, before: 0, after: 0 };
  for (const file of walk(dist)) {
    if (skip.some((dir) => file.startsWith(dir))) continue;
    const input = fs.readFileSync(file);
    let output: Buffer | null = null;
    try {
      output = await encode(sharp, file, input);
    } catch (error) {
      log.warn(`images: ${path.relative(dist, file)} left as it is (${error instanceof Error ? error.message : String(error)})`);
    }
    total.files += 1;
    total.before += input.length;
    const name = path.relative(dist, file);
    if (output && output.length < input.length) {
      fs.writeFileSync(file, output);
      total.kept += 1;
      total.after += output.length;
      log.info(`images: ${name} ${input.length} -> ${output.length} bytes (-${(100 * (1 - output.length / input.length)).toFixed(1)}%)`);
    } else {
      total.after += input.length;
      log.info(`images: ${name} ${input.length} bytes, already smallest`);
    }
  }
  log.info(`images: ${total.files} file(s), ${total.kept} re-encoded smaller, ${total.before} -> ${total.after} bytes (saved ${total.before - total.after})`);
  return total;
}

export default function images(): AstroIntegration {
  return {
    name: "tiny-voca-images",
    hooks: {
      "astro:build:done": async ({ dir, logger }) => {
        const dist = fileURLToPath(dir);
        await renderOgImage(dist, logger);
        await compressImages(dist, logger);
      },
    },
  };
}
