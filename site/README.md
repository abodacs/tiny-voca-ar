# tiny-voca-ar site

Static Astro 7 + TypeScript site for the Arabic TTS case register and local synthesis studio.

## Build

```sh
cd site
npm install
npm run check
npm run build
```

`npm run build` runs `scripts/fetch-assets.mjs` first. It fills the runtime files from
`abdullah/tiny-voca-ar-v2` at `v0.2.1` when missing, and checks sha256: `onnx/vocos.onnx`,
`onnx/model.onnx`, `onnx/model.json`. A second build skips them. For an offline build, fetch
them once or set `TINY_VOCA_SKIP_ASSETS=1`; the build fails if a file is missing or wrong.

Output: `site/dist/`. Deploy on Cloudflare Pages with root directory `site`, build command `npm run build`, output directory `dist`.

## Data and assets

The source of truth is the Python project. Regenerate the case manifest and audio (both voices of the released checkpoint) before a build:

```sh
python3 scripts/export_site_cases.py
```

The front end and the fonts are tracked source files. The model, its config and the post-filter
are release assets: the build fetches them. Manual fallback:

```sh
mkdir -p site/public/runtime/assets site/public/fonts
# The front end must be the exact file that trained the model: the worker refuses a fingerprint mismatch.
cp src/tiny_voca/text.py site/public/runtime/assets/text.py
# The build fills these three from the release; copy them by hand only when needed:
hf download abdullah/tiny-voca-ar-v2 onnx/model.onnx onnx/model.json onnx/vocos.onnx --revision v0.2.1 --local-dir /tmp/hf-model
cp /tmp/hf-model/onnx/model.onnx site/public/runtime/assets/model.onnx
cp /tmp/hf-model/onnx/model.json site/public/runtime/assets/config.json
cp /tmp/hf-model/onnx/vocos.onnx site/public/runtime/assets/vocos.onnx
# Thmanyah typeface (licensed font family, woff2): see the licence PDF in the font folder
cp "$THMANYAH/thmanyahsans/woff2/"{Regular,Medium,Bold}.woff2 site/public/fonts/  # as thmanyahsans-*.woff2
cp "$THMANYAH/thmanyahseriftext/woff2/"{Regular,Bold}.woff2 site/public/fonts/    # as thmanyahseriftext-*.woff2
cp "$THMANYAH/thmanyahserifdisplay/woff2/"{Regular,Bold}.woff2 site/public/fonts/ # as thmanyahserifdisplay-*.woff2
```

Audio and the ONNX files are build assets, not source files. The site performs inference in the browser; no text is sent to a server.
