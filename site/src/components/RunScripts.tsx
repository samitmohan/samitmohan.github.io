"use client";

import { useEffect, useRef } from "react";

declare global {
  interface Window {
    lazyWidget?: (id: string, fn: () => void) => void;
  }
}

/** Mount a widget when its root nears the viewport, not at page load. */
function defineLazyWidget() {
  if (window.lazyWidget) return;
  window.lazyWidget = (id, fn) => {
    const el = document.getElementById(id);
    if (!el) return;
    const io = new IntersectionObserver(
      (entries, obs) => {
        if (!entries.some((e) => e.isIntersecting)) return;
        obs.disconnect();
        try {
          fn();
        } catch (err) {
          console.error("[lazyWidget]", id, err);
        }
      },
      { rootMargin: "200px" },
    );
    io.observe(el);
  };
}

/**
 * Renders trusted HTML from our own markdown and replays its deferred scripts
 * in document order: external ones are awaited so an inline script after a
 * library can rely on it. Also owns the post videos; PostExtras owns the code-copy buttons.
 */
export function RunScripts({ html, className }: { html: string; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = ref.current!;
    defineLazyWidget();
    let cancelled = false;
    (async () => {
      for (const old of Array.from(root.querySelectorAll<HTMLScriptElement>('script[type="text/x-deferred"]'))) {
        if (cancelled) return;
        const s = document.createElement("script");
        for (const a of Array.from(old.attributes)) if (a.name !== "type" && a.name !== "defer") s.setAttribute(a.name, a.value);
        if (old.src) {
          s.async = false;
          await new Promise<void>((done) => {
            s.onload = s.onerror = () => done();
            old.replaceWith(s);
          });
        } else {
          s.textContent = old.textContent;
          old.replaceWith(s);
        }
      }
    })();

    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    // The markdown pipeline swaps `autoplay` for data-autoplay so nothing downloads at parse time;
    // those videos play while visible, the rest wait for their controls. They loop, so every one gets
    // controls to pause it (WCAG 2.2.2), and one the reader paused stays paused when it scrolls back in.
    const videos = Array.from(root.querySelectorAll<HTMLVideoElement>("video[data-autoplay]"));
    for (const v of videos) v.controls = true;
    const parked = new Set<HTMLVideoElement>();  // paused by scrolling away, not by the reader
    const io = new IntersectionObserver(
      (es) => es.forEach(({ target, isIntersecting }) => {
        const v = target as HTMLVideoElement;
        if (!isIntersecting) {
          if (!v.paused) parked.add(v);
          v.pause();
        } else if (!v.played.length || parked.delete(v)) v.play().catch(() => {});
      }),
      { threshold: 0.25 },
    );
    if (!still) videos.forEach((v) => io.observe(v));

    return () => {
      cancelled = true;
      io.disconnect();
    };
  }, [html]);

  return <div ref={ref} className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
