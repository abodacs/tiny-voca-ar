---
name: tiny-voca-ar site
description: Dark editorial site for a 4.5M-parameter Arabic TTS model — catalog, evidence, and in-browser synthesis
colors:
  bg: "#141310"
  panel: "#1d1b18"
  panel-2: "#262219"
  ink: "#ece6da"
  muted: "#9a9284"
  line: "#35312a"
  accent: "#e0703f"
  accent-ink: "#141310"
  ok: "#7fbf8c"
typography:
  hero:
    fontFamily: "Thmanyah Serif Text, serif"
    fontSize: "clamp(3.25rem, 7vw, 4.6rem)"
    fontWeight: 400
    lineHeight: 0.95
    letterSpacing: "-0.045em"
  brand:
    fontFamily: "Thmanyah Serif Text, serif"
    fontSize: "2.6rem"
    fontWeight: 500
    lineHeight: 1
    letterSpacing: "-0.03em"
  reading:
    fontFamily: "Thmanyah Serif Text, Noto Naskh Arabic, serif"
    fontSize: "clamp(1.5rem, 2.4vw, 2rem)"
    fontWeight: 400
    lineHeight: 1.9
  section:
    fontFamily: "Thmanyah Serif Text, serif"
    fontSize: "1.375rem"
    fontWeight: 500
    lineHeight: 1.25
  body:
    fontFamily: "Thmanyah Sans, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.65
  card:
    fontFamily: "Thmanyah Serif Text, serif"
    fontSize: "0.9375rem"
    fontWeight: 400
    lineHeight: 1.5
  small:
    fontFamily: "Thmanyah Sans, system-ui, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.5
  mono:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "0.8125rem"
    fontWeight: 400
rounded:
  sm: "6px"
  md: "9px"
  lg: "12px"
  panel: "14px"
  pill: "999px"
spacing:
  xs: "0.4rem"
  sm: "0.8rem"
  md: "1.4rem"
  lg: "2.4rem"
  xl: "3rem"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.accent-ink}"
    typography: "{typography.small}"
    rounded: "10px"
    padding: "11px 22px"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "10px"
    padding: "11px 18px"
  chip:
    backgroundColor: "transparent"
    textColor: "{colors.muted}"
    rounded: "{rounded.pill}"
    padding: "5px 13px"
  panel:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
---

# Design System: tiny-voca-ar site

## Overview

**Creative North Star: "The Speaker's Desk"** — a warm-dark desk where vocalised Arabic is read aloud in front of you, one panel at a time.

The site is the pinned translation of the upstream tiny-voca demo into RTL Arabic with the Thmanyah typeface family: a near-black warm ground, one rounded working panel, a single coral accent that always means "press me or live", and Thmanyah serif for every word the model will read. Density is low; the panel is the page; evidence is set in quiet monospace columns. There is no light mode: the dark rendition *is* the world (Abdullah's pinned reference). Surfaces are flat; depth comes from one panel edge and hover tints, never from shadows. **Key Characteristics:**
- One coral accent, spent only on primary actions, the slider fill, the waveform, the opened case number, and live status.
- Thmanyah serif text carries every Arabic reading surface; UI copy stays in Thmanyah sans; measured values in mono.
- One rounded panel (14px) with a hairline border per page; everything else sits directly on the ground.
- Status is named in words (VERIFIED / NEEDS REVIEW) with `--ok` and `--muted` text — never colour alone.
- RTL-first: every rule written with logical properties; the slider fill and chevrons flip with direction.

## Colors

A warm near-black neutral ramp with one saturated coral and one quiet status green; the ground does all the separating.

### Primary
- **Ember Coral** (#e0703f): the only saturated hue. Speak button, Load in Studio, speed-slider fill, waveform bars, the opened case number, live status text, focus rings, text selection. Rationale: coral is a verb, not a decoration — it marks anything the visitor can press or anything currently alive.

### Tertiary (status)
- **Verified Sage** (#7fbf8c): VERIFIED status text only. Never decoration; paired with the word itself.

### Neutral
- **Warm Black** (#141310): page ground.
- **Panel Umber** (#1d1b18): the working panel; #262219 (Panel Umber Active) for selected list rows and the active segmented voice.
- **Vellum** (#ece6da): all primary text, serif Arabic at reading size, mono values.
- **Ash** (#9a9284): secondary text, labels, placeholders, unselected states.
- **Hairline** (#35312a): all borders, rules, slider track, scrollbar thumb.

### Named Rules
**The Coral Budget Rule.** Coral (#e0703f) appears only on the primary action, the slider fill, the waveform, the opened case number, and live status. If a coral element is neither pressable nor currently live, it is wrong.

## Typography

Two families: **Thmanyah Sans** for all body copy and UI, **Thmanyah Serif Text** for every heading, the reading surface, and the wordmark. A system mono is reserved for the phoneme token stream, which is code-like output rather than prose. All faces self-hosted woff2, `font-display: swap`.

**Character:** a native Arabic serif for everything the model reads or headlines, and a humanist sans for controls and running copy. The pairing is deliberate: serif carries meaning, sans carries operation.

### Scale

One scale, defined as tokens in `global.css`. Sizes below the hero are the whole body vocabulary; anything outside this list is a bug.

| Step | Token | Size | Leading | Used by |
| --- | --- | --- | --- | --- |
| Hero | `--text-hero` | `clamp(3.25rem, 7vw, 4.6rem)` | 0.95 | opened case number |
| Brand | `--text-brand` | 2.6rem | 1.0 | wordmark (exempt from body scale) |
| Reading | `--text-reading` | `clamp(1.5rem, 2.4vw, 2rem)` | 1.9 | vocalised Arabic, studio and case |
| Section | `--text-heading` | 1.375rem | 1.25 | section headings, facts figures |
| Body | `--text-body` | 1rem | 1.65 | prose, tips, footer, pair words |
| Card | `--text-card` | body − 1px | 1.5 | case titles, evidence values |
| Button | `--text-button` | body − 1px | 1.4 | both button styles |
| Small | `--text-sm` | 0.8125rem | 1.5 | labels, ids, meta, filters |

Card and button steps are computed from `--text-body`, so the one-step-under relation holds by construction. Nothing renders below 13px.

### Weights

Only 400 and 500 ship. Body copy is 400; headings, buttons, and facts figures are 500. There is no 700 in use, and headings are never italic: an oblique on the Arabic faces severs the joins.

### Tracking

Negative tracking tightens as type grows, and applies to Latin runs only (`--tracking-hero`, `--tracking-brand`, `--tracking-heading`). Arabic keeps `letter-spacing: 0` everywhere; tracking on Arabic splits joined letters.

### Named Rules
**The Arabic-Is-Not-Tracked Rule.** Any `letter-spacing` on Arabic text is a defect, not a preference.
**The Measured-Sans Rule.** Measured values use sans with `font-variant-numeric: tabular-nums`. Monospace is only for the phoneme token stream.

## Layout## Layout

Two templates, one 68rem container. The studio is a single centred column (max 46rem content) in the upstream composition: masthead → panel → result → facts → footer. The register is a two-pane grid (1fr list / 1.55fr article) under a sticky filter row. Spacing rhythm: gaps inside a group stay under 1.75rem; space between page sections is one step, 4.5rem, so separation always exceeds interior spacing. Breakpoint 900px collapses the register to one column (list capped at 18rem); 700px stacks the facts and evidence to two columns and makes the primary action full-width. The filter row sticks to the top on the register only.

## Imagery

**No photographs.** Both pages are working surfaces: a synthesis studio and a case register. Photographs would compete with the controls and the measured evidence, and neither page has a story moment that pictures would carry. The site's material is the Arabic itself: the reading surface, the waveform, and the measured numbers are the imagery.

The waveform is drawn, not photographed: real amplitude peaks in the studio, per-case seeded bars in the register. No stock imagery, no generated illustration, no decorative icons. If a photographic surface is ever added, it must show the subject's real world (speech, mouths, studio equipment) and sit outside the working panels.

## Elevation & Depth

Flat by doctrine. Depth is carried by one panel background step (#1d1b18 on #141310) and a hairline border (#35312a); hover states tint rows to panel colour. No box-shadows anywhere; no glow, no blur, no gradients (the slider fill is a hard two-stop linear-gradient serving as a progress bar, not decoration).

### Named Rules
**The Flat-Panel Rule.** A surface either sits on the ground as a bordered panel or is a row inside it; nothing floats, nothing casts a shadow.

## Shapes

Rounded but disciplined: 14px on the working panel, 12px on boxed side sections, 9–10px on controls, 6px on list rows, 999px on chips. Form language is rectangles with softened corners; the waveform's 3px bars carry 1px rounding so the band reads as a stamped strip, not a comb.

## Components

### Buttons
- **Shape:** 10px radius, sans 500 at the small step.
- **Primary:** coral #e0703f with ground-dark text #141310, padding 11px 22px; hover brightens via `filter: brightness(1.08)`; `:active` scales to 0.97 over 160ms ease-out.
- **Secondary:** text-only `.link-button` with an underline, used for copy-link; never a second bordered button beside the primary.
- **Disabled:** 0.45 opacity, default cursor; Speak is disabled until the model reports ready and whenever the textarea is empty.

### Chips
- **Style:** transparent, 1px hairline border, ash text, pill radius, 5px 13px.
- **State:** hover brings text to vellum and border to ash; minimal-pair word chips set serif text at 1.1rem for the Arabic word itself.

### Cards / Containers
- **Corner Style:** 14px panel, 12px boxed side sections.
- **Background:** panel umber on warm black.
- **Shadow Strategy:** none — see Elevation.
- **Border:** 1px hairline #35312a.
- **Internal Padding:** 1.1rem 1.2rem.

### Inputs / Fields
- **Style:** panel background, 1px hairline border, 9px radius, sans 0.9rem; search placeholder in Arabic.
- **Focus:** border shifts to coral (filters) or 2px coral outline offset 2px (textarea inherits none; panel focus rings come from the global `:focus-visible`).
- **Disabled / Error:** status line under the controls turns coral (#e0703f) for errors via `.status.error`; Speak disabled state as above.

### Range slider (signature)
- Native `input[type="range"]`, `appearance: none`; track 6px hairline→coral fill via a two-stop gradient whose direction flips `to left` under `html[dir="rtl"]`; thumb 16px coral circle; fill position synced by JS custom properties (`--control-value/--attr-min/--attr-max`) with a `calc()` fallback so Safari renders it; visible coral focus outline.

### Waveform band (signature)
- 3px bars, 2px gaps, coral at 0.85 opacity, every 4th bar ash at 0.45; height 3.2rem (register) / 3rem (studio); bar count scales to container width (`floor(width/5)`). It is a seek slider (`role="slider"`, click and arrow keys, `aria-valuenow` updated from `timeupdate`). Studio bars are real amplitude peaks; register bars are per-case seeded decoration.

### Navigation
- Text links in sans 500 0.9rem, ash; current page carries vellum text with a 2px coral underline bar; hover eases to vellum over 150ms.

## Do's and Don'ts

### Do:
- **Do** write every directional rule with logical properties (`inset-inline-start`, `border-inline-end`, `margin-inline-start`); the page is RTL-first.
- **Do** set measured values in mono with `tabular-nums`, inside `direction: ltr` evidence blocks.
- **Do** keep UI copy in English and reading copy in Arabic (Thmanyah serif); give Latin strings their own direction (`unicode-bidi: plaintext` or `dir="ltr"`) so punctuation stays put.
- **Do** reserve coral for the Coral Budget Rule; status words travel with `--ok`/`--muted` text.
- **Do** theme the browser surfaces: selection (coral/ground), thin scrollbars in hairline, `color-scheme: dark`, dark native audio player.

### Don't:
- **Don't** add shadows, glass, gradients, or glow; the panel edge is the depth system.
- **Don't** use stamp boxes, kickers, or eyebrow labels; state is named in plain mono words.
- **Don't** introduce a second accent hue or a light theme; the world is dark-only by pinned decision.
- **Don't** draw the waveform in canvas or as SVG illustration; it is a strip of styled bars that doubles as the seek control.
- **Don't** send Arabic without tashkeel to the model; the studio blocks it with a coral status error naming the recovery.
