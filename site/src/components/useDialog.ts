"use client";

import { useEffect, useRef } from "react";

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select, textarea, [tabindex]:not([tabindex="-1"])';

/**
 * Modal behaviour for a dialog element: while `open`, the page stops
 * scrolling, Tab and Shift+Tab cycle inside the dialog, and Escape calls
 * `onClose` (leave it out when the component handles Escape itself). Focus
 * moves to the element marked `data-autofocus`, and on close goes back to
 * whatever had it when the dialog opened.
 */
export function useDialog<T extends HTMLElement = HTMLDivElement>(open: boolean, onClose?: () => void) {
  const ref = useRef<T>(null);
  const close = useRef(onClose);
  useEffect(() => {
    close.current = onClose;
  });

  useEffect(() => {
    if (!open) return;
    const back = document.activeElement as HTMLElement | null;
    // The hook moves focus in, not React's autoFocus, which would run before `back` is read.
    (ref.current?.querySelector<HTMLElement>("[data-autofocus]") ?? ref.current?.querySelector<HTMLElement>(FOCUSABLE))?.focus();
    const html = document.documentElement;
    const overflow = html.style.overflow;
    html.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && close.current) return close.current();
      const d = ref.current;
      if (e.key !== "Tab" || !d) return;
      const items = [...d.querySelectorAll<HTMLElement>(FOCUSABLE)].filter((el) => el.getClientRects().length > 0);
      if (!items.length) return e.preventDefault();
      const first = items[0], last = items[items.length - 1];
      const at = document.activeElement;
      const outside = !d.contains(at);
      if (e.shiftKey ? outside || at === first : outside || at === last) {
        e.preventDefault();
        (e.shiftKey ? last : first).focus();
      }
    };
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      html.style.overflow = overflow;
      back?.focus({ preventScroll: true });
    };
  }, [open]);

  return ref;
}
