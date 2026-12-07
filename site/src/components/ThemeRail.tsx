"use client";

import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { THEME_IDS, THEMES } from "@/content/themes";
import { toggleTheme } from "./ThemeController";
import { useTucked } from "./useTucked";

function setAccent(id: string) {
  const root = document.documentElement;
  if (id === THEMES[0].id) delete root.dataset.accent;
  else root.dataset.accent = id;
  try {
    localStorage.setItem("accent", id);
  } catch {}
  window.dispatchEvent(new CustomEvent("themechange"));
}

const ITEM = 28;
// Crayons wear down: each pick of a colour takes WEAR_STEP px off its stick, up to WEAR_MAX,
// counted in localStorage. The stick slides further into the left edge, so the tip stays sharp.
const WEAR_STEP = 1.5;
const WEAR_MAX = 18;
function readWear(): Record<string, number> {
  try {
    return JSON.parse(localStorage.getItem("crayon-wear") ?? "{}");
  } catch {
    return {};
  }
}
// Phones: the five colours plus the light switch spread over the quarter-wheel
// above and right of a knob in the bottom-left corner.
const SLOTS = THEMES.length + 1;
const CORNER = { r: 108, from: -90, span: 90 };
const at = (i: number) => {
  const a = ((CORNER.from + (CORNER.span * i) / (SLOTS - 1)) * Math.PI) / 180;
  return { x: Math.cos(a) * CORNER.r - ITEM / 2, y: Math.sin(a) * CORNER.r - ITEM / 2 };
};

/** A crayon drawn through the #wax-soft filter (layout.tsx): paper-wrapped body, cone tip pointing right. */
function Crayon({ color, wear = 0 }: { color: string; wear?: number }) {
  // A faint ink edge keeps the black crayon visible on dark paper.
  const edge = { stroke: "color-mix(in srgb, var(--ink) 40%, transparent)", strokeWidth: 0.75 };
  return (
    <svg viewBox="0 0 72 20" className="h-5 w-[72px] overflow-visible" style={{ marginLeft: -wear }} aria-hidden>
      <g filter="url(#wax-soft)">
        <rect x="0" y="2" width="52" height="16" rx="2.5" fill={color} style={edge} />
        <path d="M52 3.5 L58 3.5 L69 8.6 Q71.4 10 69 11.4 L58 16.5 L52 16.5 Z" fill={color} style={edge} />
      </g>
      {/* the paper wrapper: a darker band with a zigzag edge at each end, two stripes across it */}
      <path d="M14 2 L44 2 L46 5 L44 8 L46 11 L44 14 L46 18 L14 18 L12 15 L14 12 L12 9 L14 6 Z" fill="rgba(0,0,0,.16)" />
      <path d="M18 6.5h22M18 13.5h22" stroke="rgba(255,255,255,.45)" strokeWidth="1.2" strokeLinecap="round" />
      {/* shade on the underside of the cone */}
      <path d="M52 10 L70.6 10 Q70.2 11 69 11.4 L58 16.5 L52 16.5 Z" fill="rgba(0,0,0,.18)" />
    </svg>
  );
}

/**
 * The site's colour and light switches. On wide screens a box of crayons pokes
 * out of the left edge, the chosen one pulled furthest out, with the light
 * switch under them. Narrower screens have no gutter for that, so a knob in the
 * bottom-left corner fans the same switches out on tap.
 */
export function ThemeRail() {
  const [accent, setState] = useState<string>(THEMES[0].id);
  const [open, setOpen] = useState(false);
  const [dark, setDark] = useState(false);
  const [wear, setWear] = useState<Record<string, number>>({});
  const [hidden, setHidden] = useState(false);
  const [tucked, setTucked] = useTucked();  // phones: the corner knob drops out of sight while reading down, as the nav does  // the crayon box tucked off the left edge (layout.tsx sets it before paint)
  // ...and while post text or a footer control sits under it, so it never covers either (scripts/mobile.mjs checks).
  const [inWay, setInWay] = useState(false);
  const pathname = usePathname();
  const corner = useRef<HTMLDivElement>(null);
  const sticks = useRef<HTMLDivElement>(null);
  const fanGroup = useRef<HTMLDivElement>(null);
  // The light switch's reveal briefly covers the page with a snapshot; the browser reports that as the
  // pointer leaving the wheel. Ignore leave and blur until the reveal ends.
  const flipping = useRef(false);

  useEffect(() => {
    // A theme saved under an older palette falls back to the default.
    const saved = document.documentElement.dataset.accent;
    setState(saved && THEME_IDS.includes(saved) ? saved : THEMES[0].id);
    setWear(readWear());
    setHidden(document.documentElement.dataset.crayons === "hidden");
    const away = (e: PointerEvent) => !corner.current?.contains(e.target as Node) && setOpen(false);
    setDark(getComputedStyle(document.documentElement).colorScheme === "dark");
    // Only a light/dark flip carries a detail.
    const flipped = (e: Event) => {
      if ((e as CustomEvent).detail) setDark((e as CustomEvent).detail === "dark");
    };
    addEventListener("pointerdown", away);
    addEventListener("themechange", flipped);
    return () => {
      removeEventListener("pointerdown", away);
      removeEventListener("themechange", flipped);
    };
  }, []);

  useEffect(() => {
    const check = () => {
      // The knob's 36px disc spans 6-42px in from the left and bottom edges (bottom-6 left-6, size-9).
      const top = innerHeight - 42, bottom = innerHeight - 6;
      setInWay(
        [...document.querySelectorAll(".prose, footer :is(a, button)")].some((el) => {
          const r = el.getBoundingClientRect();
          return r.left < 42 && r.right > 6 && r.top < bottom && r.bottom > top;
        }),
      );
    };
    check();
    addEventListener("scroll", check, { passive: true });
    addEventListener("resize", check);
    return () => {
      removeEventListener("scroll", check);
      removeEventListener("resize", check);
    };
  }, [pathname]);

  const current = THEMES.find((t) => t.id === accent) ?? THEMES[0];
  const item = (i: number) => ({
    transform: open ? `translate(${at(i).x}px, ${at(i).y}px) scale(1)` : `translate(${-ITEM / 2}px, ${-ITEM / 2}px) scale(.3)`,
    opacity: open ? 1 : 0,
    transitionDelay: open ? `${i * 35}ms` : "0ms",
  });
  const fan = "absolute top-0 left-0 transition-[transform,opacity] duration-500 ease-[cubic-bezier(.16,1,.3,1)]";
  const choose = (id: string) => {
    if (id !== accent) {
      const w = readWear();
      w[id] = (w[id] ?? 0) + 1;
      try {
        localStorage.setItem("crayon-wear", JSON.stringify(w));
      } catch {}
      setWear(w);
    }
    setAccent(id);
    setState(id);
  };
  // Radio group keys: an arrow moves to the next or previous colour and selects it.
  const onArrow = (group: React.RefObject<HTMLDivElement | null>) => (e: React.KeyboardEvent) => {
    const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
    if (d === undefined) return;
    e.preventDefault();
    const k = (THEMES.findIndex((t) => t.id === accent) + d + THEMES.length) % THEMES.length;
    choose(THEMES[k].id);
    group.current?.querySelectorAll<HTMLButtonElement>("[role=radio]")[k]?.focus();
  };
  const tuck = () => {
    const next = !hidden;
    if (next) document.documentElement.dataset.crayons = "hidden";
    else delete document.documentElement.dataset.crayons;
    try {
      localStorage.setItem("crayons", next ? "hidden" : "shown");
    } catch {}
    setHidden(next);
  };
  const flip = (e: React.MouseEvent) => {
    flipping.current = true;
    Promise.resolve(toggleTheme(e.clientX, e.clientY)).finally(() => (flipping.current = false));
  };
  const moon = (
    <svg viewBox="0 0 16 16" className="size-4" aria-hidden>
      <path d="M8 1.5a6.5 6.5 0 1 0 0 13z" fill="currentColor" />
      <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.2" />
    </svg>
  );
  // The colour's name slides out beside it on hover or keyboard focus.
  const label = (text: string) => (
    <span className="pointer-events-none absolute top-1/2 left-full ml-2 -translate-x-1 -translate-y-1/2 rounded-full bg-ink px-2.5 py-1 font-mono text-[11px] whitespace-nowrap text-bg opacity-0 transition-[opacity,translate] duration-200 group-hover:translate-x-0 group-hover:opacity-100 group-focus-visible:translate-x-0 group-focus-visible:opacity-100">
      {text}
    </span>
  );

  return (
    <aside aria-label="Theme" data-no-theme>
      {/* xl and up: the crayon box on the left edge. Narrower screens, wide pages included, lack the ~70px gutter.
          The ‹ under them tucks the crayons off the edge and › brings them back; the light switch stays, and the
          choice lasts across visits. */}
      <div className="fixed top-1/2 left-0 z-40 hidden -translate-y-1/2 flex-col items-start gap-1.5 xl:flex">
        <div id="crayon-box" className="crayon-box flex flex-col items-start gap-1.5" inert={hidden}>
        <div ref={sticks} role="radiogroup" aria-label="Site colour" onKeyDown={onArrow(sticks)} className="flex flex-col gap-1.5">
          {THEMES.map((t) => {
            const on = accent === t.id;
            return (
              <button
                key={t.id}
                type="button"
                role="radio"
                aria-checked={on}
                aria-label={`site colour: ${t.label}`}
                tabIndex={on ? 0 : -1}
                onClick={() => choose(t.id)}
                className={`group relative block py-0.5 transition-transform duration-300 ease-[cubic-bezier(.16,1,.3,1)] ${
                  on ? "-translate-x-[2px]" : "-translate-x-[22px] hover:-translate-x-[10px] focus-visible:-translate-x-[10px]"
                }`}
              >
                <Crayon color={t.swatch} wear={Math.min(WEAR_MAX, (wear[t.id] ?? 0) * WEAR_STEP)} />
                {label(t.label)}
              </button>
            );
          })}
        </div>
        </div>
        <button
          type="button"
          onClick={flip}
          aria-label="switch light and dark"
          aria-pressed={dark}
          title="lights (or double-click anywhere)"
          className="group relative mt-1 ml-2 grid size-7 place-items-center rounded-full bg-surface text-ink hover:bg-surface-2"
        >
          {moon}
          {label(dark ? "lights on" : "lights off")}
        </button>
        <button
          type="button"
          onClick={tuck}
          aria-controls="crayon-box"
          aria-expanded={!hidden}
          aria-label={hidden ? "show the crayons" : "hide the crayons"}
          className="group relative mt-1 ml-2 grid size-7 place-items-center rounded-full bg-surface text-ink hover:bg-surface-2"
        >
          <svg viewBox="0 0 16 16" className={`size-4 transition-transform duration-300 ${hidden ? "rotate-180" : ""}`} aria-hidden>
            <path d="M10 3.5 5.5 8l4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          {label(hidden ? "show crayons" : "hide crayons")}
        </button>
      </div>

      {/* below xl: a knob in the corner that fans the switches out */}
      <div
        ref={corner}
        className="fixed bottom-6 left-6 z-40 size-0 transition-transform duration-300 ease-[cubic-bezier(0,0,.2,1)] xl:hidden"
        style={{ transform: (tucked || inWay) && !open ? "translateY(96px)" : undefined }}
        onFocusCapture={() => {
          setTucked(false);
          setInWay(false);
        }}
        onBlur={(e) => !flipping.current && !e.currentTarget.contains(e.relatedTarget as Node) && setOpen(false)}
      >
        {/* the disc the wheel sits on */}
        <div
          className={`absolute rounded-full bg-surface shadow-[var(--shadow-card)] transition-[transform,opacity] duration-500 ease-[cubic-bezier(.16,1,.3,1)] ${open ? "" : "pointer-events-none"}`}
          style={{ width: 2 * (CORNER.r + 26), height: 2 * (CORNER.r + 26), left: -(CORNER.r + 26), top: -(CORNER.r + 26), transform: `scale(${open ? 1 : 0.2})`, opacity: open ? 1 : 0 }}
        />
        <button
          type="button"
          aria-label="colour and light switches"
          aria-expanded={open}
          onClick={() => setOpen((o) => !o)}
          // First in tab order, ahead of the swatches it fans out; z-10 keeps it above them.
          className="absolute top-0 left-0 z-10 grid size-9 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-surface shadow-[var(--shadow-card)]"
        >
          <span className="size-3 rounded-full" style={{ background: current.swatch, boxShadow: "inset 0 0 0 1px var(--hairline)" }} />
        </button>
        <div ref={fanGroup} role="radiogroup" aria-label="Site colour" onKeyDown={onArrow(fanGroup)}>
          {THEMES.map((t, i) => (
            <button
              key={t.id}
              type="button"
              role="radio"
              aria-checked={accent === t.id}
              aria-label={`site colour: ${t.label}`}
              tabIndex={open && accent === t.id ? 0 : -1}
              onClick={() => choose(t.id)}
              className={`group grid size-7 place-items-center rounded-full ${fan} ${open ? "" : "pointer-events-none"}`}
              style={item(i)}
            >
              <span
                className="size-4 rounded-full"
                style={{
                  background: t.swatch,
                  // A ring in the text colour keeps the black swatch visible on a dark disc.
                  boxShadow: accent === t.id ? "0 0 0 2px var(--surface), 0 0 0 3.5px var(--ink)" : "0 0 0 1px color-mix(in srgb, var(--ink) 35%, transparent)",
                }}
              />
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={flip}
          aria-label="switch light and dark"
          aria-pressed={dark}
          tabIndex={open ? 0 : -1}
          className={`grid size-7 place-items-center rounded-full text-ink ${fan} ${open ? "" : "pointer-events-none"}`}
          style={item(THEMES.length)}
        >
          {moon}
        </button>
      </div>
    </aside>
  );
}
