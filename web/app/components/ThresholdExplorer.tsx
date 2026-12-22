"use client";

import { useMemo, useState } from "react";
import Plot, { pathOf } from "./Plot";
import { results, pct, num } from "../lib/results";

export default function ThresholdExplorer() {
  const sweep = results.sweep;
  const { low, medium, high } = results.thresholds;
  const startIdx = useMemo(() => {
    let best = 0;
    sweep.forEach((s, i) => { if (Math.abs(s.t - medium) < Math.abs(sweep[best].t - medium)) best = i; });
    return best;
  }, [sweep, medium]);
  const [i, setI] = useState(startIdx);
  const s = sweep[i];
  const defaulters = s.tp + s.fn;
  const repaid = s.fp + s.tn;
  const flagged = s.tp + s.fp;
  const recall = s.tp / defaulters;
  const precision = flagged ? s.tp / flagged : 0;
  const perCatch = s.tp ? s.fp / s.tp : 0;

  const curve = sweep.map((p, k) => {
    const f = p.tp + p.fp;
    return { t: p.t, recall: p.tp / (p.tp + p.fn), precision: f ? p.tp / f : 0, flagged: f, key: String(k) };
  });
  // Precision is noise once only a handful of applicants are flagged.
  const precCurve = curve.filter((c) => c.flagged >= 200);

  const jump = (t: number) => {
    let best = 0;
    sweep.forEach((p, k) => { if (Math.abs(p.t - t) < Math.abs(sweep[best].t - t)) best = k; });
    setI(best);
  };

  return (
    <div className="explorer">
      <div className="control">
        <label htmlFor="cut" className="lbl">Flag applicants above</label>
        <input id="cut" className="cut" type="range" min={0} max={sweep.length - 1} step={1} value={i}
          onChange={(e) => setI(Number(e.target.value))}
          aria-valuetext={`${(s.t * 100).toFixed(2)} percent`} />
        <span className="typed">{(s.t * 100).toFixed(s.t * 100 % 1 ? 2 : 0)}%</span>
      </div>
      <div className="legend" style={{ justifyContent: "space-between" }}>
        <span style={{ gap: 16, display: "inline-flex", flexWrap: "wrap" }}>
          <span><svg width="22" height="10" aria-hidden="true"><line x1="0" y1="5" x2="22" y2="5" stroke="var(--s1)" strokeWidth="2" /></svg>Defaulters caught</span>
          <span><svg width="22" height="10" aria-hidden="true"><line x1="0" y1="5" x2="22" y2="5" stroke="var(--s2)" strokeWidth="2" strokeDasharray="6 3" /></svg>Flagged who did default</span>
        </span>
        <span style={{ display: "inline-flex", gap: 8 }}>
          <button type="button" className="btn" onClick={() => jump(low)}>8% · low</button>
          <button type="button" className="btn" onClick={() => jump(medium)}>{(medium * 100).toFixed(2)}% · chosen</button>
          <button type="button" className="btn" onClick={() => jump(high)}>25% · high</button>
        </span>
      </div>
      <div className="chart-scroll">
      <Plot
        width={760} height={300} margin={{ top: 22, right: 20, bottom: 46, left: 52 }}
        label="Share of defaulters caught and share of flagged applicants who default, by cutoff"
        x={{ domain: [0, 0.5], ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], format: (v) => `${Math.round(v * 100)}%`, title: "Cutoff" }}
        y={{ domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: (v) => `${Math.round(v * 100)}%`, title: "Share" }}
        hoverPoints={curve.map((c) => ({ x: c.t, y: c.recall, key: c.key }))} snapX
        renderTip={(k) => {
          const c = curve[Number(k)];
          return (<><span className="lbl">Cutoff {(c.t * 100).toFixed(2)}%</span>Caught <span className="typed">{pct(c.recall, 0)}</span>{c.flagged >= 200 && <> · precision <span className="typed">{pct(c.precision, 0)}</span></>}</>);
        }}
      >
        {(sx, sy) => (
          <>
            {[low, medium, high].map((t) => (
              <line key={t} x1={sx(t)} x2={sx(t)} y1={sy(0)} y2={sy(1)} stroke="var(--form-line)" strokeWidth={1} />
            ))}
            <path d={pathOf(curve.map((c) => ({ x: c.t, y: c.recall })), sx, sy)} fill="none" stroke="var(--s1)" strokeWidth={2} />
            <path d={pathOf(precCurve.map((c) => ({ x: c.t, y: c.precision })), sx, sy)} fill="none" stroke="var(--s2)" strokeWidth={2} strokeDasharray="6 3" />
            <line x1={sx(s.t)} x2={sx(s.t)} y1={sy(0)} y2={sy(1)} stroke="var(--ink)" strokeWidth={2} />
            <circle cx={sx(s.t)} cy={sy(recall)} r={5} fill="var(--s1)" stroke="var(--paper)" strokeWidth={2} />
            {flagged >= 200 && <rect x={sx(s.t) - 5} y={sy(precision) - 5} width={10} height={10} fill="var(--s2)" stroke="var(--paper)" strokeWidth={2} />}
          </>
        )}
      </Plot>
      </div>

      <div className="split" aria-live="polite">
        <div className="rowl">
          <span className="lbl">{num(defaulters)} who defaulted</span>
          <div className="track">
            <div className="seg-caught" style={{ flex: s.tp }}><span>{num(s.tp)} caught</span></div>
            <div className="seg-missed" style={{ flex: s.fn }}><span>{num(s.fn)} missed</span></div>
          </div>
        </div>
        <div className="rowl">
          <span className="lbl">{num(repaid)} who repaid</span>
          <div className="track">
            <div className="seg-flagged" style={{ flex: s.fp }}><span>{num(s.fp)} flagged</span></div>
            <div className="seg-cleared" style={{ flex: s.tn }}><span>{num(s.tn)} cleared</span></div>
          </div>
        </div>
      </div>
      <div className="readouts">
        <div><span className="lbl">Flagged</span><span className="typed">{num(flagged)}</span><p>{pct(flagged / (defaulters + repaid))} of applicants</p></div>
        <div><span className="lbl">Recall</span><span className="typed">{pct(recall)}</span><p>of defaulters caught</p></div>
        <div><span className="lbl">Precision</span><span className="typed">{flagged ? pct(precision) : "—"}</span><p>of those flagged default</p></div>
        <div><span className="lbl">False flags</span><span className="typed">{s.tp ? perCatch.toFixed(1) : "—"}</span><p>good payers per default caught</p></div>
      </div>
    </div>
  );
}
