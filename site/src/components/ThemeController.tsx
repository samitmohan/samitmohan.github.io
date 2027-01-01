"use client";

import { useEffect } from "react";

type Theme = "light" | "dark";

function current(): Theme {
  const set = document.documentElement.dataset.theme;
  if (set === "dark" || set === "light") return set;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

let reveal: ViewTransition | undefined;

/** Flip the theme, fading the whole page from one to the other. Resolves when the fade ends. */
export function toggleTheme() {
  const next: Theme = current() === "dark" ? "light" : "dark";
  const apply = () => {
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("theme", next);
    } catch {}
    window.dispatchEvent(new CustomEvent("themechange", { detail: next }));
  };
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!document.startViewTransition || still) return apply();
  // Marks this transition as the theme switch, so the fade never runs on page navigations.
  document.documentElement.dataset.vt = "theme";
  const mine = (reveal = document.startViewTransition(async () => {
    apply();
    // The screen is held until this resolves: time for the footer and the canvases to redraw, so the fade brings in a finished page.
    await new Promise((done) => setTimeout(done, 30));
  }));
  mine.ready.catch(() => {}); // rejects when a click cuts the reveal short before it opens; nothing to do then
  // While a reveal runs the browser gives every click to <html>. End the reveal and hand the click to what is under it.
  const through = async (e: MouseEvent) => {
    if (e.target !== document.documentElement) return;
    mine.skipTransition();
    await mine.finished;
    const under = document.elementFromPoint(e.clientX, e.clientY);
    if (under instanceof HTMLElement) under.click();
  };
  addEventListener("click", through);
  // A quick second flip cuts the first reveal short; only the newest one may clear the mark.
  return mine.finished.finally(() => {
    removeEventListener("click", through);
    if (reveal === mine) delete document.documentElement.dataset.vt;
  });
}

/** Double-click anywhere that is not a control or text the visitor is selecting. */
export function ThemeController() {
  useEffect(() => {
    const onDbl = (e: MouseEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("a, button, input, textarea, select, label, canvas, [data-no-theme], .prose, p, li, h1, h2, h3, figcaption, [role=dialog]")) return;
      getSelection()?.removeAllRanges();
      toggleTheme();
    };
    document.addEventListener("dblclick", onDbl);
    return () => document.removeEventListener("dblclick", onDbl);
  }, []);
  return null;
}
