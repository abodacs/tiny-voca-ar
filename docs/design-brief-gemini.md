# Frontend design brief (Gemini)

The standing brief for frontend work on this project. It is the frontend-design
direction the site is held to, plus the typographic rules the site now follows.
`DESIGN.md` records what the site does today; this file records what any new page
must do.

## 1. Commit to a tailored visual direction

-   Honor explicit style requests; otherwise derive the aesthetic from the
    subject's real materials, environment, and audience.
-   Explore colors beyond beige and dark neon. This project already has a
    direction: warm near-black ground, one coral accent, Thmanyah Arabic faces.
    New work inherits it rather than inventing a second world.
-   Keep desktop navigation on one compact line, with the wordmark clearly
    stronger than the menu links.
-   Define theme tokens once. This project's live in `site/src/styles/global.css`
    under `@theme`.

## 2. Match the opening screen to the format

-   Working surfaces open directly into the work: no full-screen marketing hero
    above a studio, a register, a dashboard, or a document. This site is a studio
    and a register, so it opens into the panel and the case list.
-   When a page does earn a hero, let the headline and the lead visual command
    the full width. Do not use the 50/50 split template.
-   Keep hero copy to one or two short lines and one clear primary action.

## 3. Type: the rules this site is held to

These come from the site's own review pass. Follow them on every page.

1.  **Use a small, consistent type scale.** One scale, defined as tokens. Sizes
    outside the scale are a bug.
2.  **Make card titles smaller than section headings.** Hierarchy is a job, not
    a decoration: section heading above card title above card meta.
3.  **Use 400 for body text and 400 or 500 for headings.** No 700 in use. Do not
    fake a heavier weight on a face that does not ship it.
4.  **Keep headings upright. Skip italics.** An oblique on Arabic severs joins
    and reads as a rendering fault.
5.  **Size card text 1px smaller than similar text outside.** Derive it
    (`calc(var(--text-body) - 1px)`) so the relation cannot drift.
6.  **Size button text 1px smaller than nearby text.** Same derivation.
7.  **Tighten letter spacing as type gets bigger.** Latin runs only. Arabic keeps
    `letter-spacing: 0` without exception.
8.  **Use tight line height for large headings.** Around 0.95 to 1.25 depending
    on size; body leading is for running text.
9.  **Leave breathing room between sections.** Space between sections stays
    larger than any space inside one.
10. **Balance wrapped headings. Avoid lone words on the last line.** `balance`
    for short lines, `pretty` for prose.
11. **Cut decorative labels, badges, and redundant buttons.** No eyebrow labels
    above headings; flag only the exception, not the normal state; at most one
    bordered CTA per view, with secondary actions as text.
12. **Use one sans serif for body text and one family for all headings.** Two
    families total. Numeric values use the sans with tabular figures; monospace
    only for code-like output such as a token stream.
13. **Favor high-quality, real photos.** Favored, not required: on working
    surfaces where photographs would compete with controls, use none. This site
    uses none, by decision (`DESIGN.md`, Imagery). If a photo is ever added, it
    shows the subject's real world, never stock or generated filler.

## 4. UI and copy patterns to avoid

-   No pre-heading eyebrows, decorative chips, or hero spec strips.
-   No button walls. Use a segmented control, tabs, or a select when the visitor
    is choosing between modes.
-   No decorative numbering or fake telemetry.
-   Direct, customer-facing copy. No filler, no fourth-wall comments about the
    design, no em-dashes in generated copy.

## 5. Before delivery

1.  Audit the work against every rule above.
2.  Render it: capture desktop and `390x844` mobile, both pages, top and
    scrolled. Check for horizontal overflow, clipped words, text collisions, and
    a last line holding a single word.
3.  Measure rather than assume: read the computed font sizes and line heights in
    the browser, and confirm the number of families actually rendering is two.
