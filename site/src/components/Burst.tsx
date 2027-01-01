"use client";

import { useEffect, useRef } from "react";

const H = 920; // CSS px tall
const CENTRE = 0.42; // of H: the middle of the pile
// Colours by angle, clockwise from straight up.
const RAYS = [
  [255, 214, 20], [200, 140, 255], [255, 130, 215], [240, 60, 110], [20, 120, 125],
  [225, 25, 25], [20, 105, 95], [70, 65, 190], [255, 120, 120], [245, 105, 40],
];

/** Smooth noise around a circle: `n` fixed random values, blended between neighbours. */
function ring(n: number) {
  const v = Array.from({ length: n }, (_, i) => {
    const s = Math.sin(i * 127.1 + n * 3.7) * 43758.5453;
    return s - Math.floor(s);
  });
  return (turn: number) => {
    const x = turn * n, i = Math.floor(x), f = x - i, t = f * f * (3 - 2 * f);
    return v[i % n] * (1 - t) + v[(i + 1) % n] * t;
  };
}

function paint(canvas: HTMLCanvasElement, white: number) {
  const w = (canvas.width = Math.min(1400, innerWidth));
  canvas.height = H;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, H);
  const wide = ring(22), fine = ring(70);
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < w; i++) {
      const x = ((i / w - 0.5) * innerWidth) / H, y = j / H - CENTRE;
      const r = Math.hypot(x, y);
      const turn = (Math.atan2(x, -y) / (2 * Math.PI) + 1) % 1;
      const k = Math.floor(turn * RAYS.length) % RAYS.length, f = turn * RAYS.length - k, t = f * f * (3 - 2 * f);
      const a = RAYS[k], b = RAYS[(k + 1) % RAYS.length];
      const streak = 0.62 + 0.5 * wide(turn) * (0.5 + 0.7 * fine(turn));
      const reach = 0.36 + 0.36 * wide((turn + 0.37) % 1);
      const core = white * Math.exp(-((r / 0.085) ** 2));
      const light = Math.min(1, Math.exp(-((r / reach) ** 2)) * streak * 1.25 + core * 0.8);
      const grain = (Math.random() + Math.random() - 1) * 0.17; // film grain
      const o = (j * w + i) * 4;
      for (let c = 0; c < 3; c++) img.data[o + c] = Math.min(255, a[c] * (1 - t) + b[c] * t + 255 * core) * (1 + grain);
      img.data[o + 3] = 255 * light * (1 + grain * 0.5);
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Lights out: a burst of club light behind the pile, after the Club Kid poster. The light theme never shows it.
 * `reading` is the dimmer one behind the writing: it stays put while the page scrolls and has no white middle.
 */
export function Burst({ reading = false }: { reading?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    let painted = false;
    const ready = () => {
      if (!painted) paint(canvas, reading ? 0 : 1);
      painted = true;
    };
    // Painted once the page is idle, so the first flip does not wait for it.
    const idle = setTimeout(ready, document.documentElement.dataset.theme === "dark" ? 0 : 1200);
    const flipped = (e: Event) => {
      canvas.classList.remove("burst-go");
      if ((e as CustomEvent<string>).detail !== "dark") return;
      ready();
      void canvas.offsetWidth; // restarts the animation
      canvas.classList.add("burst-go");
    };
    addEventListener("themechange", flipped);
    return () => {
      clearTimeout(idle);
      removeEventListener("themechange", flipped);
    };
  }, [reading]);
  return <canvas ref={ref} className={reading ? "burst burst--reading" : "burst"} aria-hidden />;
}
