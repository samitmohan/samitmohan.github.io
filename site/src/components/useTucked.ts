import { useEffect, useState } from "react";

/** Fixed chrome steps out of the way while the reader scrolls down past the top, and comes back the moment they
 * scroll up. The setter lets a component bring itself back, as on keyboard focus. */
export function useTucked() {
  const [tucked, setTucked] = useState(false);
  useEffect(() => {
    let last = scrollY;
    const onScroll = () => {
      const y = scrollY;
      if (Math.abs(y - last) < 6) return;
      setTucked(y > last && y > 80);
      last = y;
    };
    addEventListener("scroll", onScroll, { passive: true });
    return () => removeEventListener("scroll", onScroll);
  }, []);
  return [tucked, setTucked] as const;
}
