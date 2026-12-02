// Fill the browser runtime files from the release before the site build.
//
// The ONNX weights are release assets, not source files: they are gitignored,
// so a clone has none of them. This step downloads the three files the worker
// needs from the pinned v0.2.1 release, checks sha256 and size, and only then
// writes them into public/runtime/assets/ for `astro build` to copy.
//
//   npm run fetch:assets          # fetch what is missing or wrong
//   npm run fetch:assets -- --check   # verify only, no network
//   npm run fetch:assets -- --force   # refetch even when the file is valid
//
// TINY_VOCA_SKIP_ASSETS=1 skips the network; the build then fails if a file is
// missing or wrong. The model and the Vocos filter are served by this site;
// the case recordings are generated separately (scripts/export_site_cases.py).
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const REPO = "abdullah/tiny-voca-ar-v2";
const REVISION = "v0.2.1";
const TIMEOUT_MS = 180_000;

// vocos.onnx is first: it is the file the deployed post-filter needs.
const FILES = [
  {
    source: "onnx/vocos.onnx",
    target: "public/runtime/assets/vocos.onnx",
    bytes: 16_655_451,
    sha256: "417f2413163d666b23a89dd73b1829a34ac316fb524a02cc6a4120660a40e6eb",
  },
  {
    source: "onnx/model.onnx",
    target: "public/runtime/assets/model.onnx",
    bytes: 21_388_681,
    sha256: "3f065f5ed0d2f7b932dea86dba3de111ad5b1d24b29b3ab34b138fa9c72d6d89",
  },
  {
    source: "onnx/model.json",
    target: "public/runtime/assets/config.json",
    bytes: 1_772,
    sha256: "86de9a2824292c3f932b17bc099fe8e2b4e304071aec568a8d59009da8af7834",
  },
];

const args = new Set(process.argv.slice(2));
const checkOnly = args.has("--check");
const force = args.has("--force");
const offline = process.env.TINY_VOCA_SKIP_ASSETS === "1";

const digest = (buffer) => createHash("sha256").update(buffer).digest("hex");
const valid = (file, spec) => {
  try {
    const buffer = readFileSync(file);
    return buffer.length === spec.bytes && digest(buffer) === spec.sha256;
  } catch {
    return false;
  }
};
const sizeLabel = (bytes) => (bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${(bytes / 1e3).toFixed(1)} kB`);
const manual = (spec) =>
  `  hf download ${REPO} ${spec.source} --revision ${REVISION} --local-dir /tmp/tiny-voca-assets\n` +
  `  cp /tmp/tiny-voca-assets/${spec.source} site/${spec.target}`;

async function download(spec) {
  const url = `https://huggingface.co/${REPO}/resolve/${REVISION}/${spec.source}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(url, {
      redirect: "follow",
      signal: controller.signal,
      headers: { accept: "application/octet-stream" },
    });
    if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
    const buffer = Buffer.from(await response.arrayBuffer());
    if (buffer.length !== spec.bytes) {
      throw new Error(`${spec.source}: got ${buffer.length} bytes, expected ${spec.bytes}`);
    }
    const actual = digest(buffer);
    if (actual !== spec.sha256) {
      throw new Error(`${spec.source}: sha256 ${actual}, expected ${spec.sha256}`);
    }
    const target = path.join(ROOT, spec.target);
    mkdirSync(path.dirname(target), { recursive: true });
    const temporary = `${target}.${process.pid}.tmp`;
    writeFileSync(temporary, buffer);
    renameSync(temporary, target);
    return buffer.length;
  } finally {
    clearTimeout(timer);
  }
}

if (typeof fetch !== "function") {
  console.error("fetch-assets: Node 20 or newer is required (global fetch is missing)");
  process.exit(1);
}

const problems = [];
for (const spec of FILES) {
  const target = path.join(ROOT, spec.target);
  const name = path.basename(spec.target);
  if (!force && valid(target, spec)) {
    console.log(`fetch-assets: ${name} present (${sizeLabel(spec.bytes)}, sha256 ${spec.sha256.slice(0, 8)}…)`);
    continue;
  }
  if (checkOnly || offline) {
    problems.push(`${spec.target}: ${existsSync(target) ? "wrong sha256 or size" : "missing"}${checkOnly ? "" : " (TINY_VOCA_SKIP_ASSETS=1)"}`);
    continue;
  }
  console.log(`fetch-assets: ${name} fetching ${REVISION} (${sizeLabel(spec.bytes)})…`);
  try {
    const bytes = await download(spec);
    console.log(`fetch-assets: ${name} wrote ${sizeLabel(bytes)} (sha256 ${spec.sha256.slice(0, 8)}…)`);
  } catch (error) {
    problems.push(`${spec.target}: ${error.message}`);
  }
}

if (problems.length) {
  console.error("fetch-assets: cannot complete the build:");
  for (const problem of problems) console.error(`  ${problem}`);
  console.error("Fetch a file by hand, then build again:");
  for (const spec of FILES) if (problems.some((problem) => problem.startsWith(spec.target))) console.error(manual(spec));
  process.exit(1);
}
