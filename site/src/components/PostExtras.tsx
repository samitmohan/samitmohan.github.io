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
 * Two things for long posts. Figures open full screen on click or Enter, on a
 * plain paper overlay that any click or Escape closes. j and k jump to the next
 * and previous section heading, t goes back to the top.
 */
export function PostExtras() {
  useEffect(() => {
    const prose = document.querySelector<HTMLElement>(".prose");
    if (!prose) return;

    const dialog = document.createElement("dialog");
    dialog.className = "zoom";
    dialog.setAttribute("aria-label", "Enlarged figure");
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
    const onClick = (e: MouseEvent) => {
      const el = (e.target as Element).closest("[data-zoom]");
      if (el) open(el);
    };
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.key === "Enter" && t.matches?.("[data-zoom]")) return open(t);
      if (e.metaKey || e.ctrlKey || e.altKey || dialog.open) return;
      if (t.closest("input, textarea, select, [contenteditable]")) return;
      if (e.key === "t") return scrollTo({ top: 0 });
      if (e.key !== "j" && e.key !== "k") return;
      const heads = [...prose.querySelectorAll<HTMLElement>("h2[id], h3[id]")];
      // scroll-margin-top on prose headings is 96px; a heading at that line is the current one.
      const line = 100;
      const next = e.key === "j" ? heads.find((h) => h.getBoundingClientRect().top > line + 1) : heads.findLast((h) => h.getBoundingClientRect().top < line - 4);
      if (next) next.scrollIntoView({ block: "start" });
      else if (e.key === "k") scrollTo({ top: 0 });
    };
    prose.addEventListener("click", onClick);
    addEventListener("keydown", onKey);
    return () => {
      prose.removeEventListener("click", onClick);
      removeEventListener("keydown", onKey);
      dialog.remove();
      html.style.overflow = "";
    };
  }, []);
  return null;
}
