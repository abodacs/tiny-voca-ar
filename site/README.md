# tiny-voca-ar site

Static Astro 7 + TypeScript site for the Arabic TTS case register and local synthesis studio.

## Build

```sh
cd site
npm install
npm run check
npm run build
```

Output: `site/dist/`. Deploy on Cloudflare Pages with root directory `site`, build command `npm run build`, output directory `dist`.

## Data and assets

The source of truth is the Python project. Regenerate the case manifest and audio before a build:

```sh
/home/abdullah/miniconda3/bin/python3 scripts/export_site_cases.py
```

Copy the browser runtime and self-hosted assets once:

```sh
mkdir -p site/public/runtime/assets site/public/fonts
cp web/public/worker.js web/public/player.js site/public/runtime/
cp web/public/assets/text.py site/public/runtime/assets/
# model + config come from the release repo (step 79,955, v0.1.0):
# hf download abdullah/tiny-voca-ar onnx/model.onnx onnx/model.json --local-dir /tmp/hf-model
cp /tmp/hf-model/onnx/model.onnx site/public/runtime/assets/model.onnx
cp /tmp/hf-model/onnx/model.json site/public/runtime/assets/config.json
# Thmanyah typeface (licensed font family, woff2): see the licence PDF in the font folder
cp "$THMANYAH/thmanyahsans/woff2/"{Regular,Medium,Bold}.woff2 site/public/fonts/  # as thmanyahsans-*.woff2
cp "$THMANYAH/thmanyahseriftext/woff2/"{Regular,Bold}.woff2 site/public/fonts/    # as thmanyahseriftext-*.woff2
cp "$THMANYAH/thmanyahserifdisplay/woff2/"{Regular,Bold}.woff2 site/public/fonts/ # as thmanyahserifdisplay-*.woff2
```

Audio and the ONNX model are build assets, not source files. The site performs inference in the browser; no text is sent to a server.
