"use client";

import { asset } from "@/lib/base";
import type { Constraint } from "matter-js";
import { useEffect, useRef, useState } from "react";

export type PilePiece = { src: string; thing: string; w: number; h: number; hull: number[][] };

// Fetched as soon as this file runs, not after the page has come alive: the heap is the first thing on the page.
const matter = typeof window === "undefined" ? undefined : import("matter-js");

/** Column width the piece sizes in pile.json are drawn for; narrower screens scale them down. */
const FULL = 588;

/**
 * Cut-outs of Samit's things in a heap you can throw around (scripts/pile makes them).
 * Every piece collides on its convex outline.
 * A tap without a drag names the thing under the heap.
 */
export function Pile({ pieces }: { pieces: PilePiece[] }) {
  const box = useRef<HTMLDivElement>(null);
  const imgs = useRef<(HTMLImageElement | null)[]>([]);
  const [caption, setCaption] = useState("");

  useEffect(() => {
    const el = box.current!;
    let stop = () => {};
    let dead = false;
    matter!.then((m) => {
      if (!dead) stop = run(m.default, el, imgs.current, pieces, setCaption);
    });
    return () => {
      dead = true;
      stop();
    };
  }, [pieces]);

  return (
    <div>
      <div ref={box} className="relative h-[300px] sm:h-[340px]" role="group" aria-label="Things in a heap. Drag to throw them.">
        {pieces.map((p, i) => (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            key={p.src}
            ref={(n) => {
              imgs.current[i] = n;
            }}
            data-i={i}
            src={asset(p.src)}
            alt={p.thing}
            draggable={false}
            fetchPriority="low" // hidden until the code that moves them is here, so that goes first
            className="absolute top-0 left-0 origin-top-left cursor-grab touch-none select-none active:cursor-grabbing"
            style={{ visibility: "hidden" }}
          />
        ))}
      </div>
      <p aria-live="polite" className="mt-3 min-h-[1.6em] text-center text-[15px] text-[color:var(--muted)] [[data-theme=dark]_&]:text-ink">
        {caption}
      </p>
    </div>
  );
}

function run(
  M: typeof import("matter-js"),
  el: HTMLDivElement,
  imgs: (HTMLImageElement | null)[],
  pieces: PilePiece[],
  setCaption: (s: string) => void,
) {
  const W = el.clientWidth;
  const H = el.clientHeight;
  const s = Math.min(1, W / FULL);
  const engine = M.Engine.create({ enableSleeping: true });
  const wall = { isStatic: true };
  const right = M.Bodies.rectangle(W + 50, H / 2 - 600, 100, H + 1400, wall);
  M.Composite.add(engine.world, [
    M.Bodies.rectangle(W / 2, H + 50, W * 4, 100, wall),
    M.Bodies.rectangle(-50, H / 2 - 600, 100, H + 1400, wall),
    right,
    M.Bodies.rectangle(W / 2, -1300, W * 4, 100, wall),
  ]);

  const bodies = pieces.map((p, i) => {
    const w = p.w * s;
    const h = p.h * s;
    const img = imgs[i]!;
    img.style.width = `${w}px`;
    img.style.height = `${h}px`;
    const verts = p.hull.map(([x, y]) => ({ x: x * w, y: y * h }));
    // fromVertices centres the body on the outline's centroid; the image's top-left sits at -c from there.
    const c = M.Vertices.centre(verts);
    const x = W * (0.12 + 0.76 * ((i * 0.618) % 1));
    const b = M.Bodies.fromVertices(x, -60 - i * 80, [verts], { friction: 0.6, restitution: 0.15, frictionAir: 0.012 });
    M.Body.setAngle(b, (((i * 0.37) % 1) - 0.5) * 1.4);
    M.Composite.add(engine.world, b);
    return { b, c, img };
  });

  const draw = () => {
    for (const { b, c, img } of bodies) {
      img.style.transform = `translate(${b.position.x}px,${b.position.y}px) rotate(${b.angle}rad) translate(${-c.x}px,${-c.y}px)`;
      img.style.visibility = "visible";
    }
  };

  let raf = 0;
  let last = 0;
  let grab: { con: Constraint; i: number; x: number; y: number; t: number } | null = null;
  const tick = (t: number) => {
    // A frame's timestamp can predate the performance.now() that scheduled it; a negative step turns positions into NaN.
    const dt = Math.min(t - last, 1000 / 60);
    if (dt > 0) M.Engine.update(engine, dt);
    last = t;
    draw();
    // Sleeping bodies stop the loop; a grab or a new throw starts it again.
    raf = grab || bodies.some(({ b }) => !b.isSleeping) ? requestAnimationFrame(tick) : 0;
  };
  const wake = () => {
    if (raf) return;
    last = performance.now();
    raf = requestAnimationFrame(tick);
  };

  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    // No drop: settle the heap off screen and draw it once. Dragging still works.
    for (let k = 0; k < 600; k++) M.Engine.update(engine, 1000 / 60);
    draw();
  } else wake();

  // Lights out: the heap jumps and tumbles back down.
  const jump = (e: Event) => {
    if ((e as CustomEvent<string>).detail !== "dark" || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    for (const { b } of bodies) {
      M.Sleeping.set(b, false);
      M.Body.setVelocity(b, { x: (Math.random() - 0.5) * 6, y: -7 - Math.random() * 5 });
      M.Body.setAngularVelocity(b, (Math.random() - 0.5) * 0.25);
    }
    wake();
  };
  window.addEventListener("themechange", jump);

  const at = (e: PointerEvent) => {
    const r = el.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const down = (e: PointerEvent) => {
    const i = Number((e.target as HTMLElement).dataset.i);
    if (Number.isNaN(i)) return;
    const p = at(e);
    const b = bodies[i].b;
    M.Sleeping.set(b, false);
    const con = M.Constraint.create({
      pointA: p,
      bodyB: b,
      pointB: { x: p.x - b.position.x, y: p.y - b.position.y },
      length: 0,
      stiffness: 0.2,
      damping: 0.1,
    });
    M.Composite.add(engine.world, con);
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    grab = { con, i, x: e.clientX, y: e.clientY, t: performance.now() };
    wake();
  };
  const move = (e: PointerEvent) => {
    if (grab) grab.con.pointA = at(e);
  };
  const up = (e: PointerEvent) => {
    if (!grab) return;
    M.Composite.remove(engine.world, grab.con);
    if (Math.hypot(e.clientX - grab.x, e.clientY - grab.y) < 6 && performance.now() - grab.t < 350) setCaption(pieces[grab.i].thing);
    grab = null;
  };
  // Keep the right wall on the box edge when the column changes width.
  const ro = new ResizeObserver(() => M.Body.setPosition(right, { x: el.clientWidth + 50, y: right.position.y }));
  ro.observe(el);

  el.addEventListener("pointerdown", down);
  el.addEventListener("pointermove", move);
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
  return () => {
    cancelAnimationFrame(raf);
    ro.disconnect();
    window.removeEventListener("themechange", jump);
    el.removeEventListener("pointerdown", down);
    el.removeEventListener("pointermove", move);
    el.removeEventListener("pointerup", up);
    el.removeEventListener("pointercancel", up);
  };
}
