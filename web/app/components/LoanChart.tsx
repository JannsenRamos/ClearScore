"use client";

import Plot, { pathOf } from "./Plot";
import { results, pct } from "../lib/results";

const COLORS = ["var(--seq-1)", "var(--seq-2)", "var(--seq-3)"];

export default function LoanChart() {
  const { income, series } = results.monotonic;
  const { low, medium, high } = results.thresholds;
  const xs = series[0].points.map((p) => p.loan / income);
  const hover = xs.map((x, k) => ({ x, y: series[1].points[k].p, key: String(k) }));
  return (
    <div className="chart-scroll">
      <Plot
      width={760} height={380} margin={{ top: 24, right: 120, bottom: 48, left: 52 }}
      label="Default probability as the requested loan grows, at three bureau-score levels; every line only rises"
      x={{ domain: [xs[0], xs[xs.length - 1]], ticks: [1, 2, 3, 4, 5, 6, 7, 8], format: (v) => `${v}×`, title: "Loan as a multiple of income" }}
      y={{ domain: [0, 0.3], ticks: [0, 0.1, 0.2, 0.3], format: (v) => `${Math.round(v * 100)}%`, title: "Default probability" }}
      hoverPoints={hover} snapX
      renderTip={(k) => (
        <>
          <span className="lbl">Loan {xs[Number(k)].toFixed(1)}× income</span>
          {series.map((s) => (
            <span key={s.bureau} style={{ display: "block" }}>Bureau {s.bureau.toFixed(2)} → <span className="typed">{pct(s.points[Number(k)].p)}</span></span>
          ))}
        </>
      )}
    >
      {(sx, sy) => (
        <>
          {[{ t: low, n: "Medium tier" }, { t: medium, n: "High tier" }, { t: high, n: "Very high tier" }].map(({ t, n }) => (
            <g key={t}>
              <line x1={sx(xs[0])} x2={sx(xs[xs.length - 1])} y1={sy(t)} y2={sy(t)} stroke="var(--form)" strokeWidth={1} strokeDasharray="2 4" />
              <text x={sx(xs[0]) + 6} y={sy(t) - 6} fontFamily="var(--f-label)" fontWeight={700} fontSize={11} letterSpacing="0.08em" fill="var(--form)">{n.toUpperCase()} FROM {(t * 100).toFixed(t === medium ? 2 : 0)}%</text>
            </g>
          ))}
          {series.map((s, k) => {
            const pts = s.points.map((p, j) => ({ x: xs[j], y: p.p }));
            const last = pts[pts.length - 1];
            return (
              <g key={s.bureau}>
                <path d={pathOf(pts, sx, sy)} fill="none" stroke={COLORS[k]} strokeWidth={2.5} />
                <circle cx={sx(last.x)} cy={sy(last.y)} r={4.5} fill={COLORS[k]} stroke="var(--paper)" strokeWidth={2} />
                <text className="dlabel" x={sx(last.x) + 10} y={sy(last.y) + 4} fill="var(--ink)">Bureau {s.bureau.toFixed(2)}</text>
              </g>
            );
          })}
        </>
      )}
    </Plot>
      </div>
  );
}
