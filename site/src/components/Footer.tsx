"use client";

import { useEffect, useRef, useState } from "react";
import { Garden, PALETTES } from "./Garden";
import { WhenNear } from "./WhenNear";

/**
 * Default palettes when the visitor has not picked one: on paper tabebuia, or jacaranda under the two cool pages
 * (ubuntu's lavender, swag-blue's blue-grey), which tabebuia's warm beige clashed with; copper pod in the dark.
 */
const byName = (name: string) => PALETTES.findIndex((p) => p[0] === name);
const lightDefault = (accent?: string) => (accent === "ubuntu" || accent === "swag-blue" ? byName("jacaranda") : 0);
const DARK_DEFAULT = byName("copper pod");

export function Footer() {
  const [picked, setPicked] = useState<number | null>(null);
  const [dark, setDark] = useState(false);
  // layout.tsx ships data-accent="blonde", so the first render matches a first visit.
  const [accent, setAccent] = useState<string | undefined>("blonde");
  const [clearKey, setClearKey] = useState(0);
  const swatches = useRef<HTMLDivElement>(null);
  useEffect(() => {
    try {
      const saved = localStorage.getItem("garden");
      if (saved !== null && Number(saved) >= 0 && Number(saved) < PALETTES.length) setPicked(Number(saved));
    } catch {}
    const html = document.documentElement;
    const read = () => {
      setDark(html.dataset.theme === "dark");
      setAccent(html.dataset.accent);
    };
    read();
    const mo = new MutationObserver(read);
    mo.observe(html, { attributes: true, attributeFilter: ["data-theme", "data-accent"] });
    return () => mo.disconnect();
  }, []);
  const palette = picked ?? (dark ? DARK_DEFAULT : lightDefault(accent));
  const pickPalette = (i: number) => {
    setPicked(i);
    try {
      localStorage.setItem("garden", String(i));
    } catch {}
  };
  // Radio group keys: an arrow moves to the next or previous palette and selects it.
  const onArrow = (e: React.KeyboardEvent) => {
    const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
    if (d === undefined) return;
    e.preventDefault();
    const k = (palette + d + PALETTES.length) % PALETTES.length;
    pickPalette(k);
    swatches.current?.querySelectorAll<HTMLButtonElement>("[role=radio]")[k]?.focus();
  };

  const [, bg, , , , ink] = PALETTES[palette];
  const chip = "rounded-full px-2.5 py-1 text-[13px] transition-colors";
  // Filled chips, never outlined: a wash of the palette's ink over its paper.
  const wash = `color-mix(in srgb, ${ink} 9%, transparent)`;

  return (
    <footer className="mt-28 transition-colors duration-500" style={{ background: bg, color: ink }}>
      <div className="relative">
        <WhenNear className="h-[150px] sm:h-[180px]" margin="200px">
          <Garden text="samit mohan" palette={palette} clearKey={clearKey} />
        </WhenNear>
      </div>

      {/* The page column's width, so the row lines up with the text above. Below xl the corner colour knob
          (ThemeRail) sits 6-42px above the bottom edge; pb-16 keeps the controls clear of it at the end of the page. */}
      <div className="mx-auto flex max-w-[620px] flex-wrap items-center justify-between gap-x-4 gap-y-3 px-4 pt-2 pb-16 xl:pb-6">
        <div className="flex flex-wrap items-center gap-2">
          <div
            ref={swatches}
            className="flex items-center gap-1 rounded-full px-1.5 py-1"
            style={{ background: wash }}
            role="radiogroup"
            aria-label="Garden colours"
            onKeyDown={onArrow}
          >
            {PALETTES.map((p, i) => (
              <button
                key={p[0]}
                type="button"
                role="radio"
                aria-checked={palette === i}
                aria-label={p[0]}
                title={p[0]}
                tabIndex={palette === i ? 0 : -1}
                onClick={() => pickPalette(i)}
                className="grid size-6 place-items-center rounded-full transition-transform hover:scale-110 aria-checked:scale-110"
                style={{ background: p[1], border: `${palette === i ? 2.5 : 1.5}px solid ${ink}` }}
              >
                <span className="size-2.5 rounded-full" style={{ background: p[2] }} />
              </button>
            ))}
          </div>
          <button
            type="button"
            className={chip}
            style={{ background: wash }}
            onClick={() => setClearKey((k) => k + 1)}
          >
            clear
          </button>
        </div>
      </div>
    </footer>
  );
}
