---
name: ClearScore model report
description: A case study set as a credit-bureau report written about the model itself.
colors:
  form-paper: "#fbfaf6"
  sheet-white: "#ffffff"
  form-ink: "#1d4e5f"
  form-line: "#c9d5d9"
  form-tint: "#e8eef0"
  typed-ink: "#1b1b1b"
  ink-secondary: "#474747"
  ink-tertiary: "#5e5e5e"
  adverse-red: "#b3261e"
  highlighter: "#f2e39a"
  series-model: "#00789a"
  series-comparison: "#b8650f"
  seq-light: "#4a98b0"
  seq-mid: "#00789a"
  seq-deep: "#004a60"
typography:
  display:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "clamp(36px, 3.6vw, 52px)"
    fontWeight: 800
    lineHeight: 1.06
    letterSpacing: "-0.015em"
  claim:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "clamp(24px, 2.1vw, 30px)"
    fontWeight: 800
    lineHeight: 1.2
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.6
  lede:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 400
    lineHeight: 1.6
  form-label:
    fontFamily: "Archivo Narrow, sans-serif"
    fontSize: "11.5px"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "0.12em"
  band:
    fontFamily: "Archivo Narrow, sans-serif"
    fontSize: "14px"
    fontWeight: 700
    letterSpacing: "0.14em"
  typed-data:
    fontFamily: "Courier Prime, ui-monospace, monospace"
    fontSize: "15px"
    fontWeight: 400
    fontFeature: "tnum"
  typed-figure:
    fontFamily: "Courier Prime, ui-monospace, monospace"
    fontSize: "clamp(44px, 4vw, 58px)"
    fontWeight: 700
    lineHeight: 1
rounded:
  mark: "2px"
  bar-end: "3px"
spacing:
  gutter: "clamp(20px, 4vw, 56px)"
  section: "clamp(88px, 11vw, 144px)"
  spine: "188px"
  cell-x: "14px"
components:
  section-band:
    backgroundColor: "{colors.form-ink}"
    textColor: "{colors.form-paper}"
    typography: "{typography.band}"
    padding: "9px 14px"
  sheet:
    backgroundColor: "{colors.sheet-white}"
    textColor: "{colors.typed-ink}"
  form-row-input:
    textColor: "{colors.typed-ink}"
    typography: "{typography.typed-data}"
    padding: "8px 0 6px"
  tab-active:
    backgroundColor: "{colors.typed-ink}"
    textColor: "{colors.form-paper}"
    typography: "{typography.form-label}"
    padding: "11px 8px"
  button-outline:
    textColor: "{colors.form-ink}"
    typography: "{typography.form-label}"
    padding: "5px 10px"
  button-outline-hover:
    backgroundColor: "{colors.form-ink}"
    textColor: "{colors.form-paper}"
  stamp:
    textColor: "{colors.typed-ink}"
    padding: "4px 12px 3px"
  stamp-adverse:
    textColor: "{colors.adverse-red}"
---

# Design System: ClearScore model report

## Overview
**Creative North Star: "The model's own credit report"**

The page is a pre-printed bureau form, and the model is its subject. Everything that belongs to the *form* (rules, section bands, field labels, section numbers) is printed in one teal form ink; everything that belongs to the *evidence* (figures, field values, file numbers) is typed in black in a typewriter face. Reading text sits in a calm sans column inside that frame, so the world owns the masthead, spine, bands and exhibits but never the paragraphs.

It refuses the standard portfolio case study: no dark hero, no row of big-number stat cards, no gradients or glass. Credibility comes from the apparatus a report already has: file numbers, sources under every exhibit, numbered sections and stamped decisions.

**Key Characteristics:**
- Form ink vs. typed ink is the core distinction.
- A numbered section spine is the only ornament.
- One highlighted takeaway line per exhibit.
- State is shown as a printed mark and a word, never colour alone.
- Every drawn mark's size is data.

## Colors
One form ink on off-white form paper, black typed data, and two reserved accents.

### Primary
- **Form Ink** (#1d4e5f): every pre-printed element: rules, section bands, labels, section numbers, outline buttons, focus rings.
- **Form Line** (#c9d5d9) and **Form Tint** (#e8eef0): hairlines inside forms; hover and focus fills.

### Neutral
- **Form Paper** (#fbfaf6): the page ground. **Sheet White** (#ffffff): the live report sheet and tooltips.
- **Typed Ink** (#1b1b1b): typed data and reading text. **Ink Secondary / Tertiary** (#474747 / #5e5e5e): notes, sources, axis text.

### Tertiary
- **Adverse Red** (#b3261e): adverse flags only (REJECT stamps, missed defaults, offline status).
- **Highlighter** (#f2e39a): the one takeaway line per exhibit, and text selection.

### Chart series
- **Model** (#00789a) and **Comparison** (#b8650f): the two categorical slots, validated on Form Paper (dataviz validator: all checks pass). Always paired with a second encoding (circle vs. square, solid vs. dashed).
- **Sequential** (#4a98b0 → #00789a → #004a60): magnitude (bureau score levels), all ≥ 3:1 on Form Paper, always direct-labelled.

### Named Rules
**The Two Inks Rule.** If it would be pre-printed on a blank form, it is Form Ink; if it would be typed in, it is Typed Ink. Never swap them.
**The Reserved Red Rule.** Adverse Red marks adverse outcomes and nothing else, not decoration, not series 3.

## Typography
**Body:** Public Sans, a plain, sturdy civic sans for all reading text and claims.
**Form labels:** Archivo Narrow 700, uppercase, tracked 0.10–0.14em: the pre-printed field names and section bands.
**Typed data:** Courier Prime with tabular figures, only for data, values, file numbers and figures, never for running text or headings.

### Hierarchy
- **Display** (800, clamp(36–52px), 1.06, −0.015em): the single H1.
- **Claim** (800, clamp(24–30px), 1.2): each section's one-sentence claim, set as a lead paragraph under the band.
- **Lede** (400, 19px, 1.6, ≤62ch) and **Body** (400, 17px, 1.6, ≤62ch).
- **Band** (Archivo Narrow 700, 14px, 0.14em, uppercase), the section heading itself.
- **Label** (Archivo Narrow 700, 11.5px, 0.12em, uppercase).
- **Typed figure** (Courier Prime 700, clamp(44–58px)): the default probability.

## Layout
Masthead strip across the top (brand + four typed fields, 3px Form Ink rule beneath). Below it, a 188px sticky section spine and the report column. The first viewport pairs the summary (≤620px) with the live report sheet. Sections are separated by a uniform clamp(88–144px) gap, never by dividers. Section bodies run prose (≤520px) beside the exhibit, or stack when the exhibit is the interaction. Breakpoints: 1180px (sheet and exhibits stack), 900px (spine hidden, masthead two-up), 520px (charts keep a 520px minimum and scroll sideways).

## Elevation & Depth
Flat. Depth comes from rules and reverse-printed bands, not shadows. The one shadow is the tooltip: `0 6px 18px -6px rgba(29, 78, 95, 0.35)`.

## Shapes
Square forms with 1–3px rules. Radii only on data marks: 2px on segments, 3px on bar ends. Stamps are rotated −2°, with a 3px border in currentColor. Hatching (135°, Form Ink or Adverse Red) is the second encoding for "lowers risk" and "missed / flagged".

## Components
- **Section band:** reverse-printed Form Ink strip holding the section number (typed) and name (band type), with the source on the right.
- **Report sheet:** white sheet, 1.5px Form Ink border; preset tabs (active = Typed Ink fill); form rows with a label cell and a dashed-underline typed input (solid on hover, 2px plus Form Tint on focus, an "edited" note after the label); result cells; tier meter; factor list; status line (LIVE / SCORING / STORED / OFFLINE).
- **Stamp:** decision word in a bordered, rotated box; Adverse Red for LIKELY REJECT and REJECT; a 420ms press-in (ease-out expo, slight blur) whenever the decision changes, off under reduced motion.
- **Outline button:** Form Ink border and text, filled Form Ink on hover, 40% opacity when disabled.
- **Exhibit:** caption rule with label and typed note, the chart, one highlighted takeaway, a typed source line, and a "Show the numbers" disclosure holding a ledger table.
- **Ledger table:** Form Ink header rule, hairline rows, typed tabular cells.

## Do's and Don'ts
### Do:
- **Do** put a source line and one highlighted takeaway under every exhibit.
- **Do** compute every number on the page from `web/public/results.json` (written by `export_showcase.py`) or the live API.
- **Do** pair every colour encoding with a shape, dash, hatch or word.
- **Do** run `node scripts/validate_palette.js` (dataviz skill) before adding a chart colour.

### Don't:
- **Don't** put a label above a heading; the band *is* the heading.
- **Don't** set running text or headings in Courier Prime.
- **Don't** use Adverse Red for anything but adverse outcomes.
- **Don't** add big-number stat cards, gradients, glass or drop shadows on content.
