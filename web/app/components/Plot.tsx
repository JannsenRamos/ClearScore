"use client";

import { useRef, useState, type ReactNode } from "react";

export type Scale = (v: number) => number;

export const linear = (d0: number, d1: number, r0: number, r1: number): Scale => (v) =>
  r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

export type PlotProps = {
  width: number;
  height: number;
  margin?: { top: number; right: number; bottom: number; left: number };
  x: { domain: [number, number]; ticks: number[]; format: (v: number) => string; title: string };
  y: { domain: [number, number]; ticks: number[]; format: (v: number) => string; title: string };
  label: string;
  /** Points eligible for hover, in data units, with whatever payload the tooltip needs. */
  hoverPoints?: { x: number; y: number; key: string }[];
  renderTip?: (key: string) => ReactNode;
  /** Crosshair snaps to the nearest x only (line charts) instead of nearest point. */
  snapX?: boolean;
  children: (sx: Scale, sy: Scale, hovered: string | null) => ReactNode;
};

export default function Plot({
  width, height, margin = { top: 16, right: 24, bottom: 48, left: 56 },
  x, y, label, hoverPoints = [], renderTip, snapX = false, children,
}: PlotProps) {
  const sx = linear(x.domain[0], x.domain[1], margin.left, width - margin.right);
  const sy = linear(y.domain[0], y.domain[1], height - margin.bottom, margin.top);
  const svgRef = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<{ key: string; px: number; py: number } | null>(null);

  function onMove(e: React.PointerEvent<SVGSVGElement>) {
    if (!hoverPoints.length || !svgRef.current) return;
    const box = svgRef.current.getBoundingClientRect();
    const k = width / box.width;
    const mx = (e.clientX - box.left) * k;
    const my = (e.clientY - box.top) * k;
    let best = hoverPoints[0];
    let bestD = Infinity;
    for (const p of hoverPoints) {
      const dx = sx(p.x) - mx;
      const dy = snapX ? 0 : sy(p.y) - my;
      const d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = p; }
    }
    if (!snapX && bestD > 40 * 40) { setHover(null); return; }
    setHover({ key: best.key, px: sx(best.x) / k, py: sy(best.y) / k });
  }

  return (
    <div className="chart">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={label}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        <g className="grid">
          {y.ticks.map((t) => (
            <line key={`gy${t}`} x1={margin.left} x2={width - margin.right} y1={sy(t)} y2={sy(t)} />
          ))}
        </g>
        <g className="axis">
          {y.ticks.map((t) => (
            <text key={`ty${t}`} x={margin.left - 10} y={sy(t)} dy="0.32em" textAnchor="end">{y.format(t)}</text>
          ))}
          {x.ticks.map((t) => (
            <text key={`tx${t}`} x={sx(t)} y={height - margin.bottom + 20} textAnchor="middle">{x.format(t)}</text>
          ))}
        </g>
        <line className="base" x1={margin.left} x2={width - margin.right} y1={sy(y.domain[0])} y2={sy(y.domain[0])} />
        <text className="axis-title" x={margin.left} y={height - 8}>{x.title}</text>
        <text className="axis-title" x={margin.left} y={margin.top - 4} transform={`translate(0 -6)`}>{y.title}</text>
        {children(sx, sy, hover?.key ?? null)}
        {hover && snapX && (
          <line x1={sx(hoverPoints.find((p) => p.key === hover.key)!.x)} x2={sx(hoverPoints.find((p) => p.key === hover.key)!.x)}
            y1={margin.top} y2={height - margin.bottom} stroke="var(--form)" strokeWidth={1} strokeDasharray="3 3" />
        )}
      </svg>
      {hover && renderTip && (
        <div className="tip" style={{ left: hover.px, top: hover.py }}>{renderTip(hover.key)}</div>
      )}
    </div>
  );
}

export const pathOf = (pts: { x: number; y: number }[], sx: Scale, sy: Scale) =>
  pts.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
