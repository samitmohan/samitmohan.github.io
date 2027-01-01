"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { DiscoBall } from "./DiscoBall";
import { toggleTheme } from "./ThemeController";
import { useTucked } from "./useTucked";

const ITEMS = [
  { href: "/", label: "things" },
  { href: "/blog", label: "writing" },
];

/** A flat bar across the page: the name goes to samitmohan.in, then the pages, then the light switch. */
export function Nav() {
  const pathname = usePathname();
  const router = useRouter();
  // Nav pages (never posts) load on intent: a hover, touch or focus starts the fetch before the click lands.
  const warm = (href: string) => () => router.prefetch(href);
  const [hover, setHover] = useState(false);
  // Out of the way while reading down the page, back the moment you scroll up.
  const [tucked, setTucked] = useTucked();
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const read = () => setDark(document.documentElement.dataset.theme === "dark");
    read();
    addEventListener("themechange", read);
    return () => removeEventListener("themechange", read);
  }, []);
  // The new theme spreads from the ball itself, so a keyboard press starts it in the same place as a click.
  const flip = (e: React.MouseEvent<HTMLButtonElement>) => {
    const b = e.currentTarget.getBoundingClientRect();
    toggleTheme(b.left + b.width / 2, b.top + b.height / 2);
  };
  const link = (href: string, label: string, className: string) => (
    <Link
      href={href}
      prefetch={false}
      onPointerEnter={warm(href)}
      onTouchStart={warm(href)}
      onFocus={warm(href)}
      aria-current={(href === "/" ? pathname === "/" : pathname.startsWith(href)) ? "page" : undefined}
      className={`relative flex h-12 items-center transition-colors hover:text-ink ${className}`}
    >
      {label}
    </Link>
  );
  return (
    <nav
      aria-label="Main"
      className="fixed inset-x-0 top-0 z-50 bg-bg transition-transform after:pointer-events-none after:absolute after:inset-x-0 after:top-full after:h-px after:bg-hairline duration-300 ease-[cubic-bezier(0,0,.2,1)]"
      // Far enough up that the ball's flecks, which hang below the bar, leave with it.
      style={{ transform: tucked && !hover ? "translateY(-150px)" : undefined }}
      onFocusCapture={() => setTucked(false)}
      onPointerEnter={() => setHover(true)}
      onPointerLeave={() => setHover(false)}
      data-no-theme
    >
      {/* The same bar width as samitmohan.in. */}
      <div className="mx-auto flex h-12 w-full max-w-[1072px] items-center gap-5 px-4 text-[14px] sm:gap-7">
        {/* First in the markup, last on screen: the links paint after it, so the flecks fall behind the words. */}
        <button
          type="button"
          onClick={flip}
          aria-label="switch light and dark"
          aria-pressed={dark}
          title="lights (or double-click anywhere)"
          className="order-last block h-8 w-[62px] shrink-0 rounded-full bg-surface-2 p-0.5 shadow-[inset_0_3px_5px_rgba(0,0,0,.28)]"
        >
          {/* data-theme moves the ball, not state, so a saved dark theme paints in place instead of rolling on load. */}
          <span data-roll className="block w-7 transition-transform duration-700 ease-[cubic-bezier(.16,1,.3,1)] motion-reduce:transition-none [[data-theme=dark]_&]:translate-x-[30px]">
            <DiscoBall />
          </span>
        </button>
        <a href="https://samitmohan.in" className="relative mr-auto flex h-12 items-center font-semibold text-ink">
          samit mohan
        </a>
        {ITEMS.map((it) => (
          <span key={it.href}>{link(it.href, it.label, "text-body aria-[current]:text-ink aria-[current]:font-semibold")}</span>
        ))}
      </div>
    </nav>
  );
}
