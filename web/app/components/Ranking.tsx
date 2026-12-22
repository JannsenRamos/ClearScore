"use client";

import Plot, { pathOf } from "./Plot";
import { results, pct } from "../lib/results";

const axisPct = (v: number) => `${Math.round(v * 100)}%`;

export function Roc() {
  const pts = results.roc.map((p, i) => ({ x: p.fpr, y: p.tpr, key: String(i) }));
  return (
    <Plot
      width={420} height={360} margin={{ top: 22, right: 16, bottom: 48, left: 52 }}
      label={`ROC curve, area under curve ${results.metrics.auc_calibrated.toFixed(3)}`}
      x={{ domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: axisPct, title: "Repaid but flagged" }}
      y={{ domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: axisPct, title: "Defaulters caught" }}
      hoverPoints={pts} snapX
      renderTip={(k) => {
        const p = results.roc[Number(k)];
        return (<><span className="lbl">At this cutoff</span>Catches <span className="typed">{pct(p.tpr, 0)}</span> of defaulters<br />Flags <span className="typed">{pct(p.fpr, 0)}</span> of good payers</>);
      }}
    >
      {(sx, sy, h) => (
        <>
          <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="var(--ink-3)" strokeWidth={1.5} strokeDasharray="4 3" />
          <text className="dlabel" x={sx(0.62)} y={sy(0.5)} fill="var(--ink-3)" fontSize={12}>Random guessing</text>
          <path d={pathOf(pts, sx, sy)} fill="none" stroke="var(--s1)" strokeWidth={2} />
          {h && <circle cx={sx(pts[Number(h)].x)} cy={sy(pts[Number(h)].y)} r={5} fill="var(--s1)" stroke="var(--paper)" strokeWidth={2} />}
        </>
      )}
    </Plot>
  );
}

export function PrCurve() {
  const pts = results.pr.filter((p) => p.recall > 0.005).map((p, i) => ({ x: p.recall, y: p.precision, key: String(i) }));
  const base = results.default_rate;
  return (
    <Plot
      width={420} height={360} margin={{ top: 22, right: 16, bottom: 48, left: 52 }}
      label="Precision-recall curve"
      x={{ domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: axisPct, title: "Defaulters caught" }}
      y={{ domain: [0, 0.8], ticks: [0, 0.2, 0.4, 0.6, 0.8], format: axisPct, title: "Flagged who did default" }}
      hoverPoints={pts} snapX
      renderTip={(k) => {
        const p = pts[Number(k)];
        return (<><span className="lbl">At this cutoff</span>Catches <span className="typed">{pct(p.x, 0)}</span> of defaulters<br />and <span className="typed">{pct(p.y, 0)}</span> of those flagged default</>);
      }}
    >
      {(sx, sy, h) => (
        <>
          <line x1={sx(0)} y1={sy(base)} x2={sx(1)} y2={sy(base)} stroke="var(--ink-3)" strokeWidth={1.5} strokeDasharray="4 3" />
          <text className="dlabel" x={sx(0.5)} y={sy(base) + 18} textAnchor="middle" fill="var(--ink-3)" fontSize={12}>Base rate {pct(base)}: random flagging</text>
          <path d={pathOf(pts, sx, sy)} fill="none" stroke="var(--s1)" strokeWidth={2} />
          {h && <circle cx={sx(pts[Number(h)].x)} cy={sy(pts[Number(h)].y)} r={5} fill="var(--s1)" stroke="var(--paper)" strokeWidth={2} />}
        </>
      )}
    </Plot>
  );
}
