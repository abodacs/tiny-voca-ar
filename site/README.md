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

Copy the browser runtime and self-hosted fonts once:

```sh
mkdir -p site/public/runtime/assets site/public/fonts
cp web/public/worker.js web/public/player.js site/public/runtime/
cp web/public/assets/text.py web/public/assets/config.json web/public/assets/model.onnx site/public/runtime/assets/
cp /usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf site/public/fonts/
cp /usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf site/public/fonts/
```

Audio and the ONNX model are build assets, not source files. The site performs inference in the browser; no text is sent to a server.
