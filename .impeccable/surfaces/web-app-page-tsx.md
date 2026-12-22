---
version: 1
slug: "web-app-page-tsx"
primary_target: "web/app/page.tsx"
related_targets: []
---

# Surface brief: ClearScore case-study site (web/)

Scope: single long-form page at `/` in `web/` (Next.js), localhost, shared via Cloudflare Tunnel.
Mode: Read (reviewer understands and judges the work), with one live interactive scorer.
Audience: hiring managers / recruiters for ML roles; presented live 1280–1920px, then read alone incl. phones.
Job: leave convinced the model is rigorous and the numbers are real.
Proof: metrics.json + export from held-out set (n=61,503); live /score via local FastAPI.
Constraints: every number real; offline state when API is down; data labelled Kaggle Home Credit, rebranded.
Open decisions: fairness group audit and before/after-fix line deferred until after the demo.

## Direction contract

THESIS: The model gets the credit report it writes for others: a pre-printed bureau form whose sections are filled in with the model's own evidence. Refuses the dark-hero, three-stat-card portfolio case study.

OWN-WORLD: Off-white form paper #fbfaf6, form ink teal #1d4e5f for every pre-printed rule, band, label and section number; data "typed in" black in Courier Prime; condensed caps labels in Archivo Narrow; reading column in Public Sans. One red #b3261e reserved for adverse flags only. Hairline and 1.5–3px form rules, reverse-printed section bands, rubber-stamp decision marks.

STORY: Reader sees what the model claims (calibrated probabilities), pulls a live report on a real held-out applicant, then walks the evidence sections 02–08: calibration, ranking, threshold trade-off, loan-amount monotonicity, drivers, fairness, method and limitations; leaves with the repo link.

FIRST VIEWPORT: Full-width report header strip (brand, subject, file no., held-out file, report date) over three columns: numbered section spine (left, 170px), summary column with H1 "A credit model that says what it means by 8%." plus three typed-in facts, and the live "Pull a report" sheet (right) with preset tabs, typed fields, probability, stamp, tier meter and top factors. Primary action: the preset tabs/score in the sheet.

FORM: Credit-bureau file printout (pre-printed form + typed data), my grounded candidate 7 of 7, seed:21a5c01d8413386a. Raises: one highlighted takeaway per exhibit (zine); state as printed mark and word, never colour alone (cutting bench); numbered section spine is the only ornament (Coptic binding); every mark's size is data (Labanotation); decisive uniform section gaps (cloud quarry). Signature interaction: the threshold explorer, dragging a cutoff and watching the typed-in confusion matrix and stamp counts re-print.

FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
