"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { results, type Fields, type Preset, type ScoreResult } from "../lib/results";
import TierMeter from "./TierMeter";

type EditKey = "income" | "loan" | "bureau2" | "bureau3" | "age_years" | "years_employed";

const EDITS: { key: EditKey; label: string; unit: string; step: number; min: number; max: number; digits: number }[] = [
  { key: "income", label: "Income", unit: "per year", step: 1000, min: 10000, max: 5000000, digits: 0 },
  { key: "loan", label: "Loan requested", unit: "", step: 1000, min: 20000, max: 5000000, digits: 0 },
  { key: "bureau2", label: "Bureau score 2", unit: "0 = worst, 1 = best", step: 0.01, min: 0, max: 1, digits: 2 },
  { key: "bureau3", label: "Bureau score 3", unit: "0 = worst, 1 = best", step: 0.01, min: 0, max: 1, digits: 2 },
  { key: "age_years", label: "Age", unit: "years", step: 1, min: 18, max: 75, digits: 0 },
  { key: "years_employed", label: "Time at job", unit: "years", step: 0.5, min: 0, max: 50, digits: 1 },
];

const TIER_NOTE: Record<string, string> = {
  Low: "Low tier: approved automatically.",
  Medium: "Medium tier: a person reviews it, the model doesn't decide.",
  High: "High tier: likely rejected, after review.",
  "Very High": "Very high tier: rejected.",
};

type Status = "stored" | "scoring" | "live" | "offline" | "limited";

const fmt = (v: number | null | undefined, digits: number) =>
  v === null || v === undefined ? "" : digits === 0 ? String(Math.round(v)) : v.toFixed(digits);

function toInputs(f: Fields) {
  return Object.fromEntries(EDITS.map((e) => [e.key, fmt(f[e.key], e.digits)])) as Record<EditKey, string>;
}

export default function Scorer() {
  const presets = results.presets;
  const [presetKey, setPresetKey] = useState(presets[1].key);
  const preset = presets.find((p) => p.key === presetKey) as Preset;
  const [inputs, setInputs] = useState(() => toInputs(preset.fields));
  const [result, setResult] = useState<ScoreResult>(preset);
  const [status, setStatus] = useState<Status>("stored");
  const [ms, setMs] = useState<number | null>(null);
  const reqId = useRef(0);

  const base = useMemo(() => toInputs(preset.fields), [preset]);
  const overrides = useMemo(() => {
    const o: Partial<Record<EditKey, number>> = {};
    for (const e of EDITS) {
      if (inputs[e.key] !== base[e.key] && inputs[e.key].trim() !== "" && !Number.isNaN(Number(inputs[e.key]))) {
        o[e.key] = Number(inputs[e.key]);
      }
    }
    return o;
  }, [inputs, base]);
  const edited = Object.keys(overrides).length > 0;

  // Score live whenever the applicant or the edits change (debounced).
  useEffect(() => {
    const id = ++reqId.current;
    const t = setTimeout(async () => {
      setStatus("scoring");
      const t0 = performance.now();
      try {
        const res = await fetch("/api/showcase/score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ row_id: preset.row_id, overrides }),
        });
        if (id !== reqId.current) return;
        if (res.status === 429) { setStatus("limited"); return; }
        if (!res.ok) throw new Error(String(res.status));
        const data = (await res.json()) as ScoreResult;
        if (id !== reqId.current) return;
        setResult(data);
        setMs(Math.round(performance.now() - t0));
        setStatus("live");
      } catch {
        if (id !== reqId.current) return;
        setStatus("offline");
        if (!edited) setResult(preset);
      }
    }, edited ? 380 : 0);
    return () => clearTimeout(t);
  }, [preset, overrides, edited]);

  function choose(p: Preset) {
    setPresetKey(p.key);
    setInputs(toInputs(p.fields));
    setResult(p);
    setStatus("stored");
  }

  const stale = edited && status !== "live" && status !== "scoring";
  const prob = result.probability;
  const adverse = result.recommendation === "REJECT" || result.recommendation === "LIKELY REJECT";
  // Shared scale so bar length is comparable across factors; at least 10 points wide each way.
  const maxPts = Math.max(10, ...result.factors.map((f) => Math.abs(f.points)));

  return (
    <section className="sheet" id="score" aria-labelledby="score-h">
      <h2 className="band" id="score-h"><span className="no">01</span>Pull a report<span className="src">real held-out applicants</span></h2>
      <div className="tabs" role="group" aria-label="Choose a sample applicant">
        {presets.map((p) => (
          <button key={p.key} type="button" aria-pressed={p.key === presetKey} onClick={() => choose(p)}>{p.label}</button>
        ))}
      </div>
      <div className="fileline">
        <span>Held-out file <span className="typed">#{preset.row_id}</span></span>
        <span>{edited ? "Edited — no real outcome" : <>Outcome on file: <strong>{preset.outcome}</strong></>}</span>
      </div>

      {EDITS.map((e) => (
        <label key={e.key} className={`row${overrides[e.key] !== undefined ? " edited" : ""}`}>
          <span className="lbl">{e.label}</span>
          <span className="val">
            <input
              type="number" inputMode="decimal" step={e.step} min={e.min} max={e.max}
              value={inputs[e.key]}
              placeholder="not on file"
              onChange={(ev) => setInputs((s) => ({ ...s, [e.key]: ev.target.value }))}
            />
            {e.unit && <span className="unit">{e.unit}</span>}
          </span>
        </label>
      ))}
      <div className="row"><span className="lbl">Loan annuity</span><span className="val ro">{result.fields.repayment ? Math.round(result.fields.repayment).toLocaleString("en-US") : "—"}<span className="unit">scales with the loan</span></span></div>
      <div className="row"><span className="lbl">Education</span><span className="val ro">{result.fields.education ?? "—"}</span></div>

      <div className="result" aria-live="polite">
        <div>
          <span className="lbl">Default probability</span>
          <div className={`big${stale ? " dim" : ""}`}>{(prob * 100).toFixed(1)}%</div>
        </div>
        <div>
          <span className="lbl">Decision</span><br />
          <span key={`${result.recommendation}-${preset.row_id}`} className={`stamp press${adverse ? " adverse" : ""}`}>{result.recommendation}</span>
          <p className="tierword">{TIER_NOTE[result.tier]}</p>
        </div>
      </div>
      <div className="meter-wrap"><TierMeter probability={prob} /></div>

      <div className="factors">
        <span className="lbl">What moved this score</span>
        <ul>
          {result.factors.map((f) => {
            const w = (Math.min(Math.abs(f.points), maxPts) / maxPts) * 50;
            return (
              <li key={f.feature}>
                <span>{f.label}<span className="fv">{f.display}</span></span>
                <span className="bar" aria-hidden="true"><i className={f.points >= 0 ? "up" : "down"} style={{ width: `${w}%` }} /></span>
                <span className="typed pts">{f.points >= 0 ? "+" : "−"}{Math.abs(f.points).toFixed(1)} pt</span>
              </li>
            );
          })}
        </ul>
        <p className="note">Points: how much each factor adds to (+) or takes off (−) the default probability, in percentage points. Solid bars raise risk; hatched bars lower it.</p>
      </div>

      <div className="status">
        <span className="typed">
          {status === "live" && <>LIVE · scored in {ms} ms</>}
          {status === "scoring" && <>SCORING…</>}
          {status === "stored" && <>STORED RESULT</>}
          {status === "offline" && <span className="off">{edited ? "OFFLINE · edits not scored; start the API" : "OFFLINE · showing stored result"}</span>}
          {status === "limited" && <span className="off">TOO MANY REQUESTS · wait a minute</span>}
        </span>
        <span className="actions">
          <button type="button" className="btn" disabled={!edited} onClick={() => setInputs(base)}>Reset edits</button>
        </span>
      </div>
    </section>
  );
}
