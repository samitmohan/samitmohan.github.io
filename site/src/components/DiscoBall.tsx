"use client";

import { useEffect, useRef } from "react";

const TAU = Math.PI * 2;
const ROWS = 11;
const PX = 96; // backing pixels of the ball, scaled down by CSS so its edge comes out smooth
const CAST = 560; // CSS px of the square the light flecks are drawn in
// How far the flecks reach at rest: on narrow screens the ball has page text right under it, so they stay near the bar.
const restReach = () => (innerWidth < 1040 ? 44 : 100);
const RADIUS = 14; // CSS px
const TRAVEL = 30; // CSS px from the light end of the switch to the dark end
const FAST = 5; // rad/s of roll that throws the flecks all the way out
const DECAY = 5;

const hash = (a: number, b: number) => {
  const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return s - Math.floor(s);
};
const isDark = () => document.documentElement.dataset.theme === "dark";
const latOf = (row: number) => ((row + 0.5) / ROWS - 0.5) * Math.PI;
const colsIn = (row: number) => Math.max(3, Math.round(Math.cos(latOf(row)) * ROWS * 2));

// Direction towards each light (x right, y up, z at the viewer), its colour and how tight its highlight is.
const LIGHTS = {
  light: [[-0.35, 0.45, 0.82, 255, 255, 250, 5], [0.3, -0.2, 0.93, 170, 215, 225, 9]],
  dark: [[-0.6, 0.15, 0.78, 255, 70, 180, 9], [0.25, 0.5, 0.83, 255, 250, 240, 14], [0.5, -0.35, 0.79, 90, 140, 255, 9]],
};

/** `dark` runs from 0 to 1, so the lights cross-fade while the ball rolls. */
function drawBall(ctx: CanvasRenderingContext2D, spin: number, dark: number) {
  const img = ctx.createImageData(PX, PX);
  for (let j = 0; j < PX; j++) {
    for (let i = 0; i < PX; i++) {
      const x = ((i + 0.5) / PX) * 2 - 1;
      const y = 1 - ((j + 0.5) / PX) * 2;
      const z2 = 1 - x * x - y * y;
      if (z2 < 0) continue;
      const v = (Math.asin(y) / Math.PI + 0.5) * ROWS;
      const row = Math.min(ROWS - 1, Math.floor(v));
      const cols = colsIn(row);
      const u = (((((Math.atan2(x, Math.sqrt(z2)) - spin) / TAU) % 1) + 1) % 1) * cols;
      const col = Math.floor(u);
      const grout = Math.min(u - col, 1 - u + col, v - row, 1 - v + row) < 0.08;
      // Each mirror is flat: one normal, tilted a little by hand, so the whole tile takes one shade.
      const h = hash(row, col);
      const lat = latOf(row) + (h - 0.5) * 0.35;
      const lon = ((col + 0.5) / cols) * TAU + spin + (hash(col, row) - 0.5) * 0.35;
      const n = [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)];
      const base = dark * (45 + 45 * h) + (1 - dark) * (60 + 120 * h);
      const rgb = [base, base, base * 1.06];
      for (const [lights, share] of [[LIGHTS.light, 1 - dark], [LIGHTS.dark, dark]] as const) {
        if (!share) continue;
        for (const [lx, ly, lz, r, g, b, tight] of lights) {
          const k = Math.max(0, n[0] * lx + n[1] * ly + n[2] * lz) ** tight * (0.35 + 0.65 * h) * share;
          rgb[0] += r * k;
          rgb[1] += g * k;
          rgb[2] += b * k;
        }
      }
      const shade = (grout ? 0.35 : 1) * (0.5 + 0.5 * Math.sqrt(z2));
      img.data.set([rgb[0] * shade, rgb[1] * shade, rgb[2] * shade, 255], (j * PX + i) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
}

/** The ball hangs in front of the page: every mirror facing away from the viewer throws one fleck where its ray lands. */
function drawCast(ctx: CanvasRenderingContext2D, spin: number, dark: boolean, flare: number) {
  const dpr = ctx.canvas.width / CAST;
  ctx.setTransform(dpr, 0, 0, dpr, (CAST / 2) * dpr, (CAST / 2) * dpr);
  ctx.clearRect(-CAST / 2, -CAST / 2, CAST, CAST);
  const rest = restReach();
  const reach = rest + (CAST / 2 - rest) * flare;
  const rows = ROWS * 2;
  for (let row = 0; row < rows; row++) {
    const lat = ((row + 0.5) / rows - 0.5) * Math.PI;
    const cols = Math.max(3, Math.round(Math.cos(lat) * rows * 2));
    for (let col = 0; col < cols; col++) {
      const h = hash(row, col);
      const lon = ((col + h) / cols) * TAU + spin;
      const z = -Math.cos(lat) * Math.cos(lon);
      if (z < 0.05) continue;
      const x = ((Math.cos(lat) * Math.sin(lon)) / z) * 20;
      const y = (-Math.sin(lat) / z) * 20;
      const d = Math.hypot(x, y);
      if (d > reach) continue;
      const a = (1 - d / reach) * (0.35 + 0.65 * h);
      const rgb = !dark ? "255,255,255" : y < -Math.abs(x) * 0.6 ? "225,205,240" : x < 0 ? "235,75,190" : "85,120,255";
      ctx.fillStyle = `rgba(${rgb},${a * (dark ? 0.75 : 0.95)})`;
      ctx.save();
      ctx.rotate(Math.atan2(y, x));
      ctx.fillRect(d, -1.2 - d / 90, 2.5 + d / 14, 2.4 + d / 45);
      ctx.restore();
    }
  }
}

/** A mirror ball that throws flecks around it, rolls when the theme flips and turns while its button is hovered. */
export function DiscoBall() {
  const ball = useRef<HTMLCanvasElement>(null);
  const flecks = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ball.current!;
    const button = canvas.closest("button")!;
    const ctx = canvas.getContext("2d")!;
    const castCtx = flecks.current!.getContext("2d")!;
    const still = matchMedia("(prefers-reduced-motion: reduce)");
    // CSS slides the ball along the switch (Nav.tsx); its turn is read from where it is, so it always rolls, never skids.
    const slider = getComputedStyle(canvas.closest("[data-roll]")!);
    const place = () => parseFloat(slider.translate) || 0;
    let spin = 0.4, vel = 0, hover = 0, raf = 0, last = 0;
    let at = place(), flare = 0, mix = isDark() ? 1 : 0;
    let left = false; // the pointer went, but maybe only because a reveal covers the page
    const draw = () => {
      drawBall(ctx, spin, mix);
      drawCast(castCtx, spin, isDark(), flare);
    };
    const stop = () => {
      hover = 0;
    };
    const frame = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (left && !document.documentElement.dataset.vt) {
        left = false;
        if (!button.matches(":hover")) stop();
      }
      vel = hover + (vel - hover) * Math.exp(-DECAY * dt);
      const was = at;
      at = place();
      const turn = (at - was) / RADIUS;
      spin += vel * dt + turn;
      const speed = dt > 0 ? Math.min(1, Math.abs(turn) / dt / FAST) : 0;
      flare += (speed - flare) * (1 - Math.exp(-12 * dt));
      const dark = isDark();
      mix = dark ? Math.min(1, mix + dt / 0.4) : Math.max(0, mix - dt / 0.4);
      const moving = hover !== 0 || Math.abs(vel) > 0.02 || flare > 0.01 || mix !== (dark ? 1 : 0) || Math.abs(at - (dark ? TRAVEL : 0)) > 0.05;
      if (!moving) vel = flare = 0;
      draw();
      raf = moving ? requestAnimationFrame(frame) : 0;
    };
    // No frames run while the ball is at rest.
    const wake = () => {
      if (still.matches) {
        mix = isDark() ? 1 : 0;
        return draw();
      }
      if (raf) return;
      last = performance.now();
      raf = requestAnimationFrame(frame);
    };
    const flipped = (e: Event) => {
      if (!(e as CustomEvent).detail) return;
      const way = isDark() ? 1 : -1;
      hover = Math.abs(hover) * way; // a hovered ball keeps turning the way it rolled
      draw(); // now, or the reveal opens on the old theme's flecks
      wake();
    };
    const enter = (e: PointerEvent) => {
      if (e.pointerType !== "mouse") return;
      left = false;
      hover = isDark() ? 0.9 : -0.9;
      wake();
    };
    const leave = () => {
      if (document.documentElement.dataset.vt) left = true;
      else stop();
    };
    draw();
    addEventListener("themechange", flipped);
    addEventListener("resize", wake);
    button.addEventListener("pointerenter", enter);
    button.addEventListener("pointerleave", leave);
    return () => {
      cancelAnimationFrame(raf);
      removeEventListener("themechange", flipped);
      removeEventListener("resize", wake);
      button.removeEventListener("pointerenter", enter);
      button.removeEventListener("pointerleave", leave);
    };
  }, []);

  return (
    <span className="relative block size-7" aria-hidden>
      <canvas
        ref={flecks}
        width={CAST * 2}
        height={CAST * 2}
        className="pointer-events-none absolute top-1/2 left-1/2 max-w-none -translate-x-1/2 -translate-y-1/2"
        style={{ width: CAST, height: CAST }}
      />
      <canvas ref={ball} data-ball width={PX} height={PX} className="relative block size-7 rounded-full bg-[radial-gradient(circle_at_35%_30%,#d8d8dc,#55555c)] shadow-[2px_4px_6px_rgba(0,0,0,.35)]" />
    </span>
  );
}
