# Oxlint tsrs backend evaluation (2026-11-18)

Project: `site/` (Astro 7.4.12, TypeScript, npm). Lint config: `.oxlintrc.json`, unchanged between both runs (SHA-256 `d73fd8630536ffe09324026eb6299f5234ba7d632747929d21584d93663d1300`). Rules kept intact:

```json
{
  "options": { "typeAware": true, "typeCheck": true },
  "plugins": ["typescript", "unicorn", "oxc"],
  "rules": {
    "typescript/no-floating-promises": "error",
    "typescript/no-unsafe-assignment": "warn",
    "typescript/no-explicit-any": "error",
    "typescript/await-thenable": "error",
    "eslint/no-unused-vars": ["error", { "argsIgnorePattern": "^_" }],
    "eqeqeq": "error"
  }
}
```

Command, identical for both backends:

```sh
/usr/bin/time -f '%e %M' ./node_modules/.bin/oxlint --type-aware --type-check --format json
```

## Diagnostics

Both backends report **43 diagnostics**, with byte-for-byte identical file, code, message, and offset sets (0 only-baseline, 0 only-tsrs).

| Code | Count |
|---|---:|
| `typescript/no-unsafe-assignment` (warn) | 39 |
| `eslint/no-unused-vars` (error) | 3 |
| `eslint/no-useless-escape` (warn) | 1 |

All diagnostics are in vendored browser-runtime files: `public/runtime/worker.js` (38) and `public/runtime/player.js` (5). These files were copied unchanged from `web/public/`; the Astro pages and TypeScript source produce none. No fixes were applied — the evaluation was a drop-in backend swap.

## Performance — five warm runs each

| Backend | Median wall time | Median peak memory |
|---|---:|---:|
| `oxlint-tsgolint@latest` (baseline) | 0.19 s | 147,812 KiB (144.3 MiB) |
| `tsrs@0.25.0-ts7.1.0-beta` | 0.15 s | 76,136 KiB (74.4 MiB) |

Raw runs (seconds, KiB):

- tsgolint: `0.18/147936`, `0.19/147724`, `0.19/147812`, `0.19/147724`, `0.20/148104`
- tsrs: `0.17/76272`, `0.16/76344`, `0.15/76080`, `0.15/76072`, `0.14/76136`

A first cold baseline run measured 0.22 s / 124,752 KiB; it was excluded from the median as an outlier. The small codebase is dominated by process start-up, so the article's 5–7× speedups are not expected here.

## Result

The switch helped: **~1.27× faster** (median) and **48.5% lower peak memory**, with identical diagnostics. `tsrs` is installed as the type-aware backend and `oxlint-tsgolint` was removed. The project script is `npm run lint`.

## Validation after the switch

- `npm run lint` — exits 1 with the same 43 pre-existing vendored-runtime diagnostics (expected, unchanged).
- `npm run check` — 0 errors, 0 warnings, 0 hints.
- `npm run build` — 2 pages built, static output in `dist/`.
