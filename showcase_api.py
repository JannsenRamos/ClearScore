"""
API for the case-study site (web/). Serves everything app.py serves, plus:

    POST /showcase/score   {"row_id": int, "overrides": {...}}

which scores a real held-out applicant, optionally with edited fields (see
showcase_core.EDITABLE), and returns probability, tier and per-feature
effects in percentage points.

Run from the project's pinned environment:
    .venv\\Scripts\\python.exe -m uvicorn showcase_api:app --port 8000
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import pandas as pd
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

import app as core
from showcase_core import ShowcaseScorer

app = core.app

_scorer: Optional[ShowcaseScorer] = None
_lock = threading.Lock()

# Light rate limit: this runs SHAP on the owner's PC and may be shared publicly.
_RATE = 30  # requests per minute per client
_hits: dict[str, deque] = {}


class ShowcaseRequest(BaseModel):
    row_id: int
    overrides: dict[str, Optional[float]] = Field(default_factory=dict)


def _get_scorer() -> ShowcaseScorer:
    global _scorer
    with _lock:
        if _scorer is None:
            if core.calibrated_model is None:
                raise HTTPException(status_code=503, detail="Models not loaded.")
            X_test = pd.read_parquet("clearscore_X_test.parquet")
            _scorer = ShowcaseScorer(core.lgbm_model, core.calibrated_model,
                                     core.shap_explainer, X_test, encoders=core.encoders)
        return _scorer


@app.post("/showcase/score")
async def showcase_score(req: ShowcaseRequest, request: Request):
    client = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    now = time.monotonic()
    q = _hits.setdefault(client, deque())
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= _RATE:
        raise HTTPException(status_code=429, detail="Too many requests. Wait a minute and try again.")
    q.append(now)

    scorer = _get_scorer()
    if req.row_id not in scorer.X_test.index:
        raise HTTPException(status_code=404, detail="Unknown applicant.")
    result = scorer.score_row(req.row_id, req.overrides)
    result["model_version"] = core.model_version
    return result
