"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useState } from "react";
import { useTucked } from "./useTucked";

const ITEMS = [
  { href: "/", label: "things" },
  { href: "/blog", label: "writing" },
];

function active(pathname: string, href: string) {
  return href === "/" ? pathname === "/" : pathname.startsWith(href);
}

/** Pill nav: a soft grey pill, the current page an ink-filled chip. */
export function Nav() {
  const pathname = usePathname();
  const [hover, setHover] = useState(false);
  // Out of the way while reading down the page, back the moment you scroll up.
  const [tucked, setTucked] = useTucked();
  const router = useRouter();
  // Nav pages (never posts) load on intent: a hover, touch or focus starts the fetch before the click lands.
  const warm = (href: string) => () => router.prefetch(href);
  return (
    <nav
      aria-label="Main"
      className="fixed inset-x-0 top-5 z-50 flex justify-center px-4 transition-transform duration-300 ease-[cubic-bezier(0,0,.2,1)]"
      style={{ transform: tucked && !hover ? "translateY(-160%)" : undefined }}
      onFocusCapture={() => setTucked(false)}
      onPointerEnter={() => setHover(true)}
      onPointerLeave={() => setHover(false)}
      data-no-theme
    >
      <ul className="nav-pill flex rounded-full bg-[color-mix(in_srgb,var(--accent)_12%,var(--bg))] p-1">
        {ITEMS.map((it) => {
          const on = active(pathname, it.href);
          return (
            <li key={it.href}>
              <Link
                href={it.href}
                prefetch={false}
                aria-current={on ? "page" : undefined}
                onPointerEnter={warm(it.href)}
                onTouchStart={warm(it.href)}
                onFocus={warm(it.href)}
                className={`nav-item block rounded-full px-3 py-1.5 text-center text-[14px] transition-colors sm:px-4 ${
                  on ? "bg-accent text-bg" : "text-body hover:text-ink"
                }`}
              >
                {it.label}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
