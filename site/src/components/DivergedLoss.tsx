"use client";

import Link from "next/link";
import { useState } from "react";

const STEPS = 40;
const W = 560, H = 200, TOP = 8; // the chart's loss axis runs 0..TOP; a diverging run leaves through the top

/**
 * Gradient descent on a flat direction, 0.04 u^2, and a steep one, w^2/2 + w^4/4, that starts almost solved.
 * u brings the loss down at any rate. Above a rate of 2, w swings wider every step until it really overflows to NaN.
 */
function descend(lr: number) {
  let u = 12, w = 0.02;
  const losses: number[] = [];
  for (let i = 0; i <= STEPS; i++) {
    losses.push(0.04 * u ** 2 + w ** 2 / 2 + w ** 4 / 4);
    u -= lr * 0.08 * u;
    w -= lr * (w + w ** 3);
  }
  return { losses, final: losses[STEPS] };
}

/** The 404 toy: the run starts diverged; lower the learning rate until it converges and the way home appears. */
export function DivergedLoss() {
  const [lr, setLr] = useState(2.6);
  const { losses, final } = descend(lr);
  const diverged = !Number.isFinite(final);
  const converged = final < 0.01;
  const drawn = losses.filter((l) => l < 1e6);
  const points = drawn.map((l, i) => `${(i / STEPS) * W},${H - (l / TOP) * H}`).join(" ");
  return (
    <div className="mt-8">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full border-b border-l border-hairline" role="img" aria-label={diverged ? "Loss curve shooting up to NaN" : "Loss curve going down"}>
        <polyline points={points} fill="none" stroke={diverged ? "#d9412b" : "var(--accent)"} strokeWidth="2.5" strokeLinejoin="round" />
        {diverged && <text x={(drawn.length / STEPS) * W + 4} y="16" fontSize="14" fill="var(--ink)">NaN</text>}
      </svg>
      <label className="mt-4 flex items-center gap-3 text-[14px]">
        learning rate
        <input type="range" min={0.05} max={3} step={0.05} value={lr} onChange={(e) => setLr(+e.target.value)} className="h-6 flex-1 accent-[var(--accent)]" />
        <span className="w-8 text-right text-ink tabular-nums">{lr.toFixed(2)}</span>
      </label>
      <p className="mt-3 flex min-h-9 items-center justify-between gap-4 text-[14px]" aria-live="polite">
        <span className="tabular-nums">
          loss after {STEPS} steps: <span className="text-ink">{diverged ? "NaN" : final.toFixed(3)}</span>
        </span>
        {converged && <Link className="pill" href="/">converged, go home</Link>}
      </p>
    </div>
  );
}
