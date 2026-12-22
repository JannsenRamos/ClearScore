# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Next.js (App Router) + TypeScript in `web/`, run on localhost only. It talks to the
existing FastAPI backend (`app.py`, run from the project's `.venv`) through a
Next.js rewrite at `/api/*`, so a single port can be shared through a Cloudflare
Tunnel from the owner's PC. Not deployed to any host. The Streamlit demo stays
separately deployed on the Hugging Face Space and is not replaced.

## Users

Hiring managers and recruiters evaluating the author for ML / data-science roles.
They see it two ways: presented live by the author over screen-share (laptop or
projector, 1280–1920px wide), and afterwards on their own through a shared link,
including on phones. Their job: judge whether the author builds models rigorously
and communicates results honestly.

## Product Purpose

A case study of ClearScore, a calibrated LightGBM credit-default model trained on
the Kaggle "Home Credit Default Risk" data. The site shows off the model and its
validated results: live scoring with SHAP explanations, calibration, ranking
quality, the decision-threshold trade-off, and the monotonicity fix. Success: a
reviewer leaves convinced the work is rigorous and the numbers are real.

## Positioning

Not "a model with a high AUC". The claims are about trustworthiness: probabilities
that are calibrated on a genuinely held-out set, a decision threshold derived from
data, a found-and-fixed behavioural defect (bigger loan scoring as safer) with a
regression test, protected attributes removed with the cost measured, and stated
limitations.

## Operating Context

Shown during job-application conversations and portfolio reviews, alongside the
GitHub repo (github.com/JannsenRamos/ClearScore) and the README, which hold the
full method. A short launch video exists in `brag-output/`.

## Capabilities and Constraints

- Live scoring requires FastAPI running locally; the site must still present its
  results if the API is down (show a clear offline state for live scoring).
- All results numbers come from real model output on the held-out test set
  (n = 61,503, default rate 8.07%), via `metrics.json` and an export script. Never
  invent or approximate numbers.
- Risk tiers: Low < 8%, Medium 8–15.96%, High 15.96–25%, Very High ≥ 25%
  (APPROVE / REVIEW / LIKELY REJECT / REJECT).
- Gender and family status are not model inputs.
- Undecided / later: fairness audit by group and a before/after-fix comparison
  (raw data exists locally; planned after the demo).

## Brand Commitments

Name: ClearScore. The data is Kaggle "Home Credit Default Risk", "rebranded for this
project" — the site must say so plainly and not imply a real company or real
customers.

## Evidence on Hand

- `metrics.json`: AUC 0.7771, Brier 0.0666 (raw 0.1812), ECE 0.0037 (raw 0.3085),
  threshold metrics and confusion matrices.
- Held-out artifacts: `clearscore_X_test.parquet`, `clearscore_y_test.parquet`,
  model pickles — chart data is derived from these.
- README "Model Validation" section: the 5-round monotonicity fix story, limitations.
- No testimonials, users, or deployment claims exist; do not fabricate any.

## Product Principles

1. Every number is real and traceable to the held-out set.
2. Show the trade-offs and limitations, not just the wins.
3. Explain decisions in plain language first, technical detail second.
4. Works presented live and read alone.
