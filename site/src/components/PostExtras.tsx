"use client";

import { useEffect } from "react";

/** A figure is a still image or drawing, not part of a widget a reader works with. */
function zoomable(el: Element) {
  if (el.closest("a, button, .katex, [data-rehype-pretty-code-figure]")) return false;
  const widget = el.closest(".prose > div");
  if (widget?.querySelector("button, input, select, canvas")) return false;
  return el.getBoundingClientRect().width >= 240;
}

/**
 * The post body's behaviour. Figures open full screen on click, Enter or Space, on
 * a plain paper overlay that any click or Escape closes. j and k jump to the next
 * and previous section heading, t goes back to the top. Code blocks copy, looping
 * figures pause, and boxes that scroll sideways take focus.
 */
export function PostExtras() {
  useEffect(() => {
    const prose = document.querySelector<HTMLElement>(".prose");
    if (!prose) return;

    const dialog = document.createElement("dialog");
    dialog.className = "zoom";
    dialog.setAttribute("aria-label", "Enlarged figure");
    dialog.style.overflow = "auto";  // a drawing opened wider than a phone pans
    document.body.append(dialog);
    const html = document.documentElement;
    const close = () => dialog.open && dialog.close();
    dialog.addEventListener("click", close);
    dialog.addEventListener("close", () => {
      html.style.overflow = "";
      dialog.replaceChildren();
    });
    const open = (el: Element) => {
      const copy = el.cloneNode(true) as HTMLElement;
      copy.removeAttribute("width");
      copy.removeAttribute("height");
      copy.removeAttribute("style");
      copy.removeAttribute("tabindex");
      copy.removeAttribute("role");
      if (copy instanceof HTMLImageElement) {
        copy.src = (el as HTMLImageElement).currentSrc || copy.src;
        copy.removeAttribute("srcset");
        copy.removeAttribute("sizes");
        copy.loading = "eager";
      }
      // On a phone the screen-wide copy of a drawing is no bigger than the inline one, and its labels stay at 5-8px.
      // Draw it at its own width or twice the inline one instead, and let the reader pan it in the dialog.
      if (el instanceof SVGSVGElement && innerWidth < 700) {
        const width = Math.max(el.viewBox.baseVal?.width || 0, 2 * el.getBoundingClientRect().width);
        copy.style.cssText = `width: ${width}px; max-width: none; max-height: none; place-self: safe center`;
      }
      dialog.replaceChildren(copy);
      html.style.overflow = "hidden";
      dialog.showModal();
    };

    const figures = [...prose.querySelectorAll("img, svg")].filter((el) => !el.parentElement?.closest("svg") && zoomable(el));
    for (const el of figures) {
      el.setAttribute("data-zoom", "");
      el.setAttribute("tabindex", "0");
      el.setAttribute("role", "button");
      if (!el.getAttribute("aria-label")) el.setAttribute("aria-label", `enlarge ${el.getAttribute("alt") || "figure"}`);
    }
    // Regions that scroll sideways need focus so keyboard users can scroll them.
    for (const el of prose.querySelectorAll<HTMLElement>("pre, .katex-display, table"))
      if (el.scrollWidth > el.clientWidth && !el.hasAttribute("tabindex")) el.tabIndex = 0;

    // A figure that loops forever gets a pause chip (WCAG 2.2.2). Under reduced motion globals.css runs every CSS
    // animation once, so those figures loop no more and get none; SMIL ignores that rule, so its loops still do.
    const forever = (a: Animation) => a.effect?.getComputedTiming().iterations === Infinity;
    const toggles = new Set<Element>();
    const rows: HTMLElement[] = [];
    const addToggle = (el: Element) => {
      let fig = el;  // the block the animation sits in, so the chip goes under the whole figure
      while (fig.parentElement && fig.parentElement !== prose) fig = fig.parentElement;
      if (toggles.has(fig)) return;
      toggles.add(fig);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.style.padding = "3px 10px";  // a 24px tap target at the 12px meta size
      btn.textContent = "pause";
      btn.addEventListener("click", () => {
        const pause = btn.textContent === "pause";
        for (const a of fig.getAnimations({ subtree: true }).filter(forever)) a[pause ? "pause" : "play"]();
        for (const svg of [fig, ...fig.querySelectorAll("svg")])
          if (svg instanceof SVGSVGElement) svg[pause ? "pauseAnimations" : "unpauseAnimations"]();
        btn.textContent = pause ? "play" : "pause";
      });
      const row = document.createElement("div");
      row.className = "meta";
      row.style.textAlign = "right";
      row.append(btn);
      fig.after(row);
      rows.push(row);
    };
    for (const a of document.getAnimations())
      if (forever(a) && a.effect instanceof KeyframeEffect && a.effect.target && prose.contains(a.effect.target)) addToggle(a.effect.target);
    for (const el of prose.querySelectorAll('[repeatCount="indefinite"]')) addToggle(el);
    // Some figures start their loops on scroll or from a script, after this ran.
    const onAnimationStart = (e: AnimationEvent) => {
      const el = e.target as Element;
      if (el.getAnimations().some(forever)) addToggle(el);
    };

    const onClick = (e: MouseEvent) => {
      const target = e.target as Element;
      const btn = target.closest<HTMLElement>("[data-code-copy]");
      if (btn) {
        const code = btn.closest("figure")?.querySelector("pre code");
        if (!code) return;
        navigator.clipboard.writeText(code.textContent ?? "").then(() => {
          const label = btn.querySelector("span");
          btn.classList.add("copied");
          if (label) label.textContent = "Copied";
          setTimeout(() => {
            btn.classList.remove("copied");
            if (label) label.textContent = "Copy";
          }, 1400);
        });
        return;
      }
      const el = target.closest("[data-zoom]");
      if (el) open(el);
    };
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      // role="button" promises both keys; Space would otherwise scroll the page.
      if ((e.key === "Enter" || e.key === " ") && t.matches?.("[data-zoom]")) {
        e.preventDefault();
        return open(t);
      }
      if (e.metaKey || e.ctrlKey || e.altKey || dialog.open) return;
      if (t.closest("input, textarea, select, [contenteditable]")) return;
      if (e.key === "t") return scrollTo({ top: 0 });
      if (e.key !== "j" && e.key !== "k") return;
      const heads = [...prose.querySelectorAll<HTMLElement>("h2[id], h3[id]")];
      // html's scroll-padding-top plus the headings' scroll-margin-top land a heading 96px down, give or take a
      // subpixel; a heading within 4px of that line is the current one, so k skips it.
      const line = 96;
      const next = e.key === "j" ? heads.find((h) => h.getBoundingClientRect().top > line + 4) : heads.findLast((h) => h.getBoundingClientRect().top < line - 4);
      if (next) next.scrollIntoView({ block: "start" });
      else if (e.key === "k") scrollTo({ top: 0 });
    };
    prose.addEventListener("click", onClick);
    prose.addEventListener("animationstart", onAnimationStart);
    addEventListener("keydown", onKey);
    return () => {
      prose.removeEventListener("click", onClick);
      prose.removeEventListener("animationstart", onAnimationStart);
      removeEventListener("keydown", onKey);
      dialog.remove();
      for (const row of rows) row.remove();
      html.style.overflow = "";
    };
  }, []);
  return null;
}
