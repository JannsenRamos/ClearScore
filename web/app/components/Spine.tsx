"use client";

import { useEffect, useState } from "react";

export const SECTIONS = [
  { id: "score", no: "01", name: "Score an applicant" },
  { id: "calibration", no: "02", name: "Calibration" },
  { id: "ranking", no: "03", name: "Ranking" },
  { id: "threshold", no: "04", name: "Threshold" },
  { id: "loan", no: "05", name: "Loan amount" },
  { id: "drivers", no: "06", name: "What drives it" },
  { id: "fairness", no: "07", name: "Fairness" },
  { id: "method", no: "08", name: "Method & limits" },
];

export default function Spine({ footer }: { footer: React.ReactNode }) {
  const [active, setActive] = useState("score");
  useEffect(() => {
    const els = SECTIONS.map((s) => document.getElementById(s.id)).filter(Boolean) as HTMLElement[];
    const io = new IntersectionObserver(
      (entries) => {
        const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (vis[0]) setActive(vis[0].target.id);
      },
      { rootMargin: "-20% 0px -60% 0px" },
    );
    els.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
  return (
    <nav className="spine" aria-label="Report sections">
      <ol>
        {SECTIONS.map((s) => (
          <li key={s.id}>
            <a href={`#${s.id}`} aria-current={active === s.id ? "true" : undefined}><b>{s.no}</b>{s.name}</a>
          </li>
        ))}
      </ol>
      <div className="foot">{footer}</div>
    </nav>
  );
}
