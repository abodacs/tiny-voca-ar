# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Astro 7.4.12 with TypeScript. Static output deployed on Cloudflare Pages. The case catalog is the main page; local synthesis lives on a separate `/studio` page. Inference runs in the browser through a Web Worker with ONNX Runtime and a local Pyodide phonemizer.

## Users

Primary: reviewers and testers, including the project owner, inspecting Arabic TTS cases, real audio, and measured evidence. Secondary: external clients in a gated review mode, after human sign-off. Both audiences read Arabic and need to judge whether the diacritics are read correctly.

## Product Purpose

tiny-voca-ar is a 4.5M-parameter Arabic text-to-speech model with two voices. The site lets a reviewer inspect every verified case, hear recorded output, and synthesize custom fully vocalised Arabic text locally. Success: a reviewer finds a case quickly, hears the real output, reads the evidence, and can try their own text without sending it anywhere.

## Positioning

It reads the tashkeel as written: correctness of diacritics comes before voice quality, generality, and size. The model runs locally in the browser; nothing typed leaves the device.

## Operating Context

A static site served from Cloudflare Pages. On first visit the browser downloads the model and runtime from the same origin. After that, synthesis runs entirely in the browser. The review catalog shows real recorded clips and measured WER, vowel, and digit results. The `/studio` page accepts ready-text presets or custom Arabic text, a voice selection that follows the
shipped checkpoint, and speed control.

## Capabilities and Constraints

- Read fully vocalised Modern Standard Arabic; do not guess missing vowels.
- The checkpoint's voices (v0.1.0: F2 and M2; corpus v2: 7001 and 7003), speed and tashkeel controls,
  Speak/Stop, live waveform, phoneme view.
- Ready-text presets and custom text entry; Ctrl/Cmd+Enter to synthesize.
- Show only verified cases. Hijri, IBAN, and counted-noun gender cases stay hidden until they have real student audio and eval results.
- No cloud inference, no telemetry, no invented audio, no mock dashboard.
- No client-facing quality claim before H4 human listening sign-off.
- E12 front-end rules exist in code and tests, but are not yet verified on the student model.
- TypeScript throughout the site; strict checks must pass before release.

## Brand Commitments

Name: tiny-voca-ar. Licence: Apache-2.0 for code and weights. Keep the existing promise verbatim: "This page runs in your browser: nothing you type leaves your device." Arabic-only input; text must carry its tashkeel.

## Evidence on Hand

- `src/tiny_voca/evalset.py`: 43 Arabic eval cases across short, medium, long, numbers, phone, date, order_id, question, arabic, and code_switch.
- `src/tiny_voca/harakat.py`: 92 H3 minimal-pair cases.
- `work/evals/student-v1-30k/results.jsonl` and FLACs: measured student output at step 30k.
- `work/evals/silma/` and `work/evals/silma-asc48/`: teacher output on the same cases.
- `work/h3-v1-30k/`: 92 H3 clips, all passing at step 30k.
- `docs/experiments.md`: experiment register, gates, and measured claims.
- E12 tests in `tests/test_numbers.py`: front-end rules only, no student audio or eval results yet.

## Product Principles

1. Correct harakat outranks voice quality, generality, and size.
2. Real audio and measured evidence only; never fabricate a passing result.
3. All user input stays on the device.
4. A wrong or unverified case is hidden, not softened.
5. The front end and the site must agree: no tashkeel, no promise.

## Accessibility & Inclusion

Arabic RTL layout. WCAG-aware: semantic HTML, labels, visible focus, keyboard operation, `aria-live` status, reduced-motion support, adequate contrast, tabular numerals for evidence, and no zoom blocking.
