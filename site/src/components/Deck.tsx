"use client";

import { asset } from "@/lib/base";
import { useEffect, useMemo, useRef, useState } from "react";
import { ART, DRAWN } from "./things-art";
import { useDialog } from "./useDialog";

type Card = { text: string; art?: keyof typeof ART; img?: string };

const HAND = 7;

type Phase = "idle" | "gather" | "riffle" | "deal";

/**
 * The things-I-like list as a deck of cards. A hand of seven is dealt face
 * down in a fan; click a card to turn it over. Each face is Samit's photo of
 * the thing (a drawing stands in for a thing with no photo yet). Shuffle gathers the hand,
 * riffles, and deals the next seven, so the whole deck comes round before
 * anything repeats. An open card's "another" pulls one at random. When the
 * lights go out, the hand fans open along with the burst and the pile.
 */
export function Deck({ things, photos = {} }: { things: string[]; photos?: Record<string, string> }) {
  const deck = useMemo<Card[]>(
    () => things.map((text) => ({ text, art: DRAWN.find(([re]) => re.test(text))?.[1], img: photos[text] })),
    [things, photos],
  );
  const order = useMemo(() => {
    // A fixed shuffle so the first hand is the same for everyone, and stable across renders.
    const idx = deck.map((_, i) => i);
    let s = 11;
    for (let i = idx.length - 1; i > 0; i--) {
      s = (s * 9301 + 49297) % 233280;
      const j = Math.floor((s / 233280) * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    return idx;
  }, [deck]);

  const [round, setRound] = useState(0);
  // The hand as card indices. The first hand comes from the fixed order; later ones are drawn.
  const [hand, setHand] = useState<number[]>(() => order.slice(0, HAND));
  // Undealt cards, and cards not yet shown by "another". Each refills with a fresh random order
  // once empty, so every card comes round before any repeats.
  const pile = useRef<number[]>(order.slice(HAND).reverse());
  const pickPile = useRef<number[]>([]);
  const [phase, setPhase] = useState<Phase>("deal");
  const [up, setUp] = useState<Set<number>>(new Set());
  const [picked, setPicked] = useState<Card | null>(null);
  const [live, setLive] = useState("");
  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);
  const still = useRef(false);
  const table = useRef<HTMLDivElement>(null);

  const cards = hand.map((i) => deck[i]);
  // Escape is handled below; the hook traps focus, locks scroll and hands focus back.
  const dialog = useDialog(Boolean(picked));

  useEffect(() => {
    if (!picked) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setPicked(null);
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [picked]);

  useEffect(() => {
    still.current = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const t = setTimeout(() => setPhase("idle"), still.current ? 0 : 550);
    return () => {
      clearTimeout(t);
      timers.current.forEach(clearTimeout);
    };
  }, []);

  useEffect(() => {
    const fanOut = (e: Event) => {
      if ((e as CustomEvent<string>).detail !== "dark" || still.current) return;
      table.current!.querySelectorAll<HTMLElement>(":scope > button").forEach((card, i) =>
        card.animate([{ transform: "translate(-50%, 60px) rotate(0deg) scale(.85)" }, {}], {
          duration: 900,
          delay: i * 30,
          easing: "cubic-bezier(.3,1.5,.5,1)", // a little past open, then back
          fill: "backwards",
        }),
      );
    };
    addEventListener("themechange", fanOut);
    return () => removeEventListener("themechange", fanOut);
  }, []);

  const later = (fn: () => void, ms: number) => timers.current.push(setTimeout(fn, still.current ? 0 : ms));

  /** Take `n` distinct cards from a pile, skipping `skip`; an empty pile refills in a new random order. */
  const draw = (from: { current: number[] }, n: number, skip: Set<number>) => {
    const out: number[] = [];
    for (let tries = 0; out.length < Math.min(n, deck.length - skip.size) && tries < deck.length * 4; tries++) {
      if (!from.current.length) from.current = randomOrder(deck.length);
      const i = from.current.pop()!;
      if (!skip.has(i) && !out.includes(i)) out.push(i);
    }
    return out;
  };

  const shuffle = () => {
    if (phase !== "idle") return;
    setPicked(null);
    setPhase("gather");
    later(() => setPhase("riffle"), 180);
    later(() => {
      setUp(new Set());
      // None of the cards just on the table come back in the next hand.
      setHand((h) => draw(pile, HAND, new Set(h)));
      setRound((r) => r + 1);
      setPhase("deal");
    }, 600);
    later(() => setPhase("idle"), 1000);
  };

  const open = (c: Card) => {
    // However a card was opened, "another" does not show it again until the rest have been round.
    if (!pickPile.current.length) pickPile.current = randomOrder(deck.length);
    pickPile.current = pickPile.current.filter((i) => deck[i] !== c);
    setPicked(c);
    setLive(c.text);
  };

  const pick = () => {
    if (phase !== "idle") return;
    // Never the card already showing.
    const c = deck[draw(pickPile, 1, new Set(picked ? [deck.indexOf(picked)] : []))[0]];
    setPicked(null);
    later(() => open(c), 60);
  };

  const flip = (i: number) => {
    if (phase !== "idle") return;
    if (up.has(i)) return open(cards[i]);
    setUp((s) => new Set(s).add(i));
    setLive(cards[i].text);
    later(() => open(cards[i]), 520);
  };

  // Fan geometry: an arc of seven, centred, gathered to one stack between hands.
  const fan = (i: number) => {
    const mid = (HAND - 1) / 2, k = i - mid;
    if (phase === "gather" || phase === "riffle") return `translate(-50%, 0) rotate(0deg)`;
    return `translate(calc(-50% + ${k} * var(--spread)), ${k * k * 5}px) rotate(calc(${k} * var(--tilt)))`;
  };

  return (
    <div className="relative">
      <h2 className="text-[15px]">Things I like</h2>

      <div ref={table} className="relative mx-auto mt-8 h-[330px] max-w-[620px] [--spread:min(30px,calc((100vw_-_198px)_/_6))] [--tilt:5deg] max-[379px]:[--tilt:3.5deg] sm:h-[360px] sm:[--spread:64px] sm:[--tilt:7deg]" style={{ perspective: "1400px" }}>
        {/* the riffle: two half-stacks that split apart and fall back together */}
        {phase === "riffle" &&
          Array.from({ length: 12 }, (_, j) => (
            <div
              key={j}
              className="deck-card absolute top-6 left-1/2"
              style={{
                animation: `riffle-${j % 2 ? "r" : "l"} 350ms cubic-bezier(.5,0,.3,1) both`,
                animationDelay: `${(j >> 1) * 14}ms`,
                zIndex: j,
              }}
            >
              <Back />
            </div>
          ))}

        {phase !== "riffle" &&
          cards.map((c, i) => (
            <button
              key={`${round}-${i}`}
              type="button"
              onClick={() => flip(i)}
              aria-label={up.has(i) ? c.text : `card ${i + 1}, face down`}
              className="deck-card group absolute top-6 left-1/2 origin-[50%_120%] transition-transform duration-500 ease-[cubic-bezier(.16,1,.3,1)]"
              style={{
                transform: fan(i),
                transitionDuration: phase === "gather" ? "180ms" : undefined,
                transitionDelay: phase === "deal" ? `${i * 25}ms` : "0ms",
                zIndex: i,
                animation: phase === "deal" ? `deal-in 360ms cubic-bezier(.16,1,.3,1) ${i * 25}ms both` : undefined,
              }}
            >
              <div className="relative size-full transition-transform duration-300 group-hover:-translate-y-5">
                <div
                  className="relative size-full transition-transform duration-500 [transform-style:preserve-3d]"
                  style={{ transform: up.has(i) ? "rotateY(180deg)" : "none" }}
                >
                  <div className="absolute inset-0 [backface-visibility:hidden]">
                    <Back />
                  </div>
                  <div className="absolute inset-0 [backface-visibility:hidden] [transform:rotateY(180deg)]">
                    {/* A face-down card has nothing to show yet, so its photo waits until it turns over. */}
                    {up.has(i) && <Face c={c} />}
                  </div>
                </div>
              </div>
            </button>
          ))}
      </div>

      <div className="flex justify-center gap-2">
        <button type="button" className="pill" onClick={shuffle} disabled={phase !== "idle"}>
          shuffle
        </button>
      </div>
      <details className="group mt-6">
        <summary className="meta cursor-pointer list-none text-center hover:text-accent">
          <span className="group-open:hidden">all {deck.length} as a list ↓</span>
          <span className="hidden group-open:inline">close the list ↑</span>
        </summary>
        <ul className="mt-6 columns-1 gap-8 text-[14px] sm:columns-2">
          {deck.map((c) => (
            <li key={c.text} className="mb-1 break-inside-avoid">
              <button type="button" onClick={() => open(c)} className="-mx-1 rounded-md px-1 py-0.5 text-left hover:bg-surface hover:text-ink">
                <span className="text-accent">·</span> {c.text}
              </button>
            </li>
          ))}
        </ul>
      </details>
      <p className="sr-only" aria-live="polite">
        {live}
      </p>

      {picked && (
        <div className="fixed inset-0 z-[70] grid animate-[fade-in_.2s_both] place-items-center overflow-y-auto bg-black/35 p-4" onClick={() => setPicked(null)}>
          <div ref={dialog} className="flex flex-col items-center gap-5" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true" aria-label={picked.text}>
            <div className="deck-card deck-card--big animate-[card-reveal_.9s_cubic-bezier(.16,1,.3,1)_both]">
              <Face c={picked} big />
            </div>
            <div className="flex gap-2">
              <button type="button" className="pill" onClick={pick} data-autofocus>
                another
              </button>
              <button type="button" className="pill" onClick={() => setPicked(null)}>
                close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Back() {
  return (
    <div className="size-full rounded-[10px] border-[5px] border-paper bg-accent shadow-[0_8px_18px_-8px_rgba(0,0,0,.45)]">
      <div
        className="size-full rounded-[5px] opacity-35"
        style={{ backgroundImage: "repeating-linear-gradient(45deg, var(--paper) 0 2px, transparent 2px 9px), repeating-linear-gradient(-45deg, var(--paper) 0 2px, transparent 2px 9px)" }}
      />
    </div>
  );
}

/** A photo card: the photo fills the face, the line from the post sits under it. */
function Face({ c, big = false }: { c: Card; big?: boolean }) {
  // The hand's cards are 150px wide at most; they load the 360px copy.
  const src = c.img && asset(big ? c.img : c.img.replace("/things/", "/things/sm/"));
  return (
    <div className="flex size-full flex-col gap-1.5 rounded-[10px] bg-[#fbf8f2] p-1.5 text-left shadow-[0_8px_18px_-8px_rgba(0,0,0,.45)]">
      <div className="card-photo relative min-h-0 flex-1 overflow-hidden rounded-[6px] bg-[#ece6da]">
        {src ? (
          // Absolutely placed, so a tall photo crops to the frame instead of stretching the card.
          // eslint-disable-next-line @next/next/no-img-element
          <img src={src} alt="" loading="lazy" className="absolute inset-0 size-full object-cover" />
        ) : (
          c.art && <div className="grid size-full place-items-center p-3 [&>svg]:w-[80%]">{ART[c.art]}</div>
        )}
      </div>
      <p className="card-text line-clamp-3 px-0.5 pb-0.5 font-serif text-[12.5px] leading-tight text-[#141414]">{c.text}</p>
    </div>
  );
}

/** 0..n-1 in a random order. */
function randomOrder(n: number) {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
