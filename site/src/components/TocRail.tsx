"use client";

import { useEffect, useRef, useState } from "react";
import type { Heading } from "@/lib/markdown";

/**
 * Contents pinned in the left margin on wide screens, marking the heading in view. Sections are always listed; a
 * section's sub-sections open only while it is the one being read, so a post with many of them keeps a short rail.
 */
export function TocRail({ toc }: { toc: Heading[] }) {
  const [current, setCurrent] = useState(toc[0]?.id);
  const [hidden, setHidden] = useState(false);
  useEffect(() => {
    const els = toc.map((h) => document.getElementById(h.id)).filter(Boolean) as HTMLElement[];
    const footer = document.querySelector("footer");
    const onScroll = () => {
      const line = innerHeight * 0.3;
      let cur = els[0]?.id;
      for (const el of els) if (el.getBoundingClientRect().top <= line) cur = el.id;
      setCurrent(cur);
      // The footer band has its own palette; the rail would sit unreadable on top of it.
      setHidden(!!footer && footer.getBoundingClientRect().top < innerHeight - 40);
    };
    onScroll();
    addEventListener("scroll", onScroll, { passive: true });
    return () => removeEventListener("scroll", onScroll);
  }, [toc]);

  // A long post's rail can be taller than the screen: it scrolls on its own, and follows the
  // current heading by setting its own scrollTop, never the page's.
  const aside = useRef<HTMLElement>(null);
  useEffect(() => {
    const box = aside.current, a = box?.querySelector<HTMLElement>("[aria-current]");
    if (!box || !a) return;
    if (a.offsetTop < box.scrollTop || a.offsetTop + a.offsetHeight > box.scrollTop + box.clientHeight)
      box.scrollTop = a.offsetTop - box.clientHeight / 3;
  }, [current]);

  // Each heading's section: an h2 owns itself and the h3s after it.
  let section: string | undefined;
  const rows = toc.map((h) => {
    if (h.depth === 2) section = h.id;
    return { ...h, section };
  });
  const open = rows.find((r) => r.id === current)?.section;

  return (
    <aside
      ref={aside}
      className={`fixed top-32 hidden max-h-[calc(100vh-10rem)] w-[190px] overflow-y-auto [scrollbar-width:thin] transition-opacity duration-300 xl:block ${hidden ? "pointer-events-none opacity-0" : ""}`}
      style={{ left: "calc(50% - 310px - 230px)" }}
      aria-label="Contents"
      inert={hidden}
    >
      <p className="meta">contents</p>
      <ol className="mt-3 space-y-1.5 border-l border-hairline text-[13px] leading-snug">
        {rows
          .filter((h) => h.depth === 2 || h.section === open)
          .map((h) => (
            <li key={h.id}>
              <a
                href={`#${h.id}`}
                aria-current={current === h.id ? "location" : undefined}
                className={`-ml-px block border-l transition-colors ${h.depth === 3 ? "pl-6" : "pl-3"} ${
                  current === h.id ? "border-accent text-ink" : h.id === open ? "border-transparent text-ink" : "border-transparent text-muted hover:text-ink"
                }`}
              >
                {h.text}
              </a>
            </li>
          ))}
      </ol>
    </aside>
  );
}
