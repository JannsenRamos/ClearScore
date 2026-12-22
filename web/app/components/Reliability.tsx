"use client";

import Plot, { pathOf } from "./Plot";
import { results, pct, num } from "../lib/results";

export default function Reliability() {
  const { raw, calibrated } = results.reliability;
  const hover = [
    ...calibrated.map((b, i) => ({ x: b.pred, y: b.obs, key: `c${i}` })),
    ...raw.map((b, i) => ({ x: b.pred, y: b.obs, key: `r${i}` })),
  ];
  const tip = (key: string) => {
    const isCal = key[0] === "c";
    const b = (isCal ? calibrated : raw)[Number(key.slice(1))];
    return (
      <>
        <span className="lbl">{isCal ? "Calibrated" : "Raw model"} · {num(b.n)} applicants</span>
        Predicted <span className="typed">{pct(b.pred)}</span><br />
        Actually defaulted <span className="typed">{pct(b.obs)}</span>
      </>
    );
  };
  const lastC = calibrated[calibrated.length - 1];
  const lastR = raw[raw.length - 1];
  return (
    <>
      <div className="legend">
        <span><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" fill="var(--s1)" /></svg>Calibrated model</span>
        <span><svg width="14" height="14" aria-hidden="true"><rect x="2" y="2" width="10" height="10" fill="var(--s2)" /></svg>Raw model, before calibration</span>
        <span><svg width="22" height="14" aria-hidden="true"><line x1="0" y1="7" x2="22" y2="7" stroke="var(--ink-3)" strokeDasharray="4 3" strokeWidth="1.5" /></svg>Perfect calibration</span>
      </div>
      <div className="chart-scroll">
      <Plot
        width={640} height={420} label="Predicted versus actual default rate, 20 groups of held-out applicants, raw and calibrated model"
        x={{ domain: [0, 0.9], ticks: [0, 0.2, 0.4, 0.6, 0.8], format: (v) => `${Math.round(v * 100)}%`, title: "Predicted default probability" }}
        y={{ domain: [0, 0.4], ticks: [0, 0.1, 0.2, 0.3, 0.4], format: (v) => `${Math.round(v * 100)}%`, title: "Actually defaulted" }}
        hoverPoints={hover} renderTip={tip}
      >
        {(sx, sy, h) => (
          <>
            <line x1={sx(0)} y1={sy(0)} x2={sx(0.4)} y2={sy(0.4)} stroke="var(--ink-3)" strokeWidth={1.5} strokeDasharray="4 3" />
            <path d={pathOf(raw.map((b) => ({ x: b.pred, y: b.obs })), sx, sy)} fill="none" stroke="var(--s2)" strokeWidth={2} />
            <path d={pathOf(calibrated.map((b) => ({ x: b.pred, y: b.obs })), sx, sy)} fill="none" stroke="var(--s1)" strokeWidth={2} />
            {raw.map((b, i) => (
              <rect key={`r${i}`} x={sx(b.pred) - 5} y={sy(b.obs) - 5} width={10} height={10} fill="var(--s2)"
                stroke="var(--paper)" strokeWidth={2} transform={h === `r${i}` ? `rotate(45 ${sx(b.pred)} ${sy(b.obs)})` : undefined} />
            ))}
            {calibrated.map((b, i) => (
              <circle key={`c${i}`} cx={sx(b.pred)} cy={sy(b.obs)} r={h === `c${i}` ? 7 : 5} fill="var(--s1)" stroke="var(--paper)" strokeWidth={2} />
            ))}
            <text className="dlabel" x={sx(lastC.pred) + 12} y={sy(lastC.obs) + 4} fill="var(--ink)">Calibrated</text>
            <text className="dlabel" x={sx(lastR.pred) - 10} y={sy(lastR.obs) - 14} textAnchor="end" fill="var(--ink)">Raw model</text>
          </>
        )}
      </Plot>
      </div>
    </>
  );
}
