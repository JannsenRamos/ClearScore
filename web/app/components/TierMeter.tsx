import { results } from "../lib/results";

const MAX = 0.5;

export default function TierMeter({ probability }: { probability: number | null }) {
  const { low, medium, high } = results.thresholds;
  const bands = [
    { name: "Low", from: 0, to: low, fill: "#e3ebee" },
    { name: "Medium", from: low, to: medium, fill: "#c3d3d8" },
    { name: "High", from: medium, to: high, fill: "#9db7bf" },
    { name: "Very high", from: high, to: MAX, fill: "#6f939e" },
  ];
  const W = 460, H = 58, L = 2, R = 2;
  const sx = (v: number) => L + (Math.min(v, MAX) / MAX) * (W - L - R);
  const off = probability !== null && probability > MAX;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" style={{ width: "100%", height: "auto", display: "block" }}
      aria-label={probability === null ? "Risk tier scale" : `Default probability ${(probability * 100).toFixed(1)} percent on the tier scale`}>
      {bands.map((b, i) => (
        <g key={b.name}>
          <rect x={sx(b.from) + (i ? 1 : 0)} y={10} width={sx(b.to) - sx(b.from) - (i ? 1 : 0) - 1} height={16} fill={b.fill} rx={i === 0 ? 3 : i === 3 ? 3 : 0} />
          <text x={sx(b.from) + 4} y={44} fontFamily="var(--f-label)" fontWeight={700} fontSize={11} letterSpacing="0.08em" fill="var(--form)">
            {b.name.toUpperCase()}
          </text>
          {i > 0 && (
            <text x={sx(b.from)} y={56} fontFamily="var(--f-typed)" fontSize={10.5} fill="var(--ink-3)" textAnchor="middle">
              {(b.from * 100).toFixed(b.from === medium ? 2 : 0)}%
            </text>
          )}
        </g>
      ))}
      {probability !== null && (
        <g style={{ transition: "transform 380ms cubic-bezier(0.16,1,0.3,1)", transform: `translateX(${sx(probability)}px)` }}>
          <rect x={-1.5} y={3} width={3} height={30} fill="var(--ink)" />
          {off && <text x={-6} y={8} textAnchor="end" fontFamily="var(--f-typed)" fontSize={11}>off scale</text>}
        </g>
      )}
    </svg>
  );
}
