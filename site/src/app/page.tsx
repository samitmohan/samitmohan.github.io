import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { MemoryCard } from "@/components/MemoryCard";
import { Page } from "@/components/Page";
import { Deck } from "@/components/Deck";
import { Pile } from "@/components/Pile";
import PILE from "@/content/pile.json";
import { Top4 } from "@/components/Top4";
import { THING_PHOTOS, alternates } from "@/content/site";
import { getTop4 } from "@/lib/top4";
import { records, thingsILike } from "@/lib/things";

export const metadata: Metadata = {
  title: "Things",
  description: "Things I like, a gallery of trips, and my top four books, videos, movies and artists.",
  alternates: alternates("/"),
  openGraph: { images: ["/og/things.png"] },
};

export default function Home() {
  const list = thingsILike();
  for (const [thing, src] of Object.entries(THING_PHOTOS)) {
    if (!list.includes(thing)) throw new Error(`THING_PHOTOS: "${thing}" matches no bullet in the things-i-like post`);
    for (const f of [src, src.replace("/things/", "/things/sm/")])
      if (!fs.existsSync(path.join(process.cwd(), "public", f))) throw new Error(`THING_PHOTOS: ${f} does not exist`);
  }
  for (const p of PILE) if (!list.includes(p.thing)) throw new Error(`pile.json: "${p.thing}" matches no bullet in the things-i-like post`);
  const top4 = getTop4();
  return (
    <Page>
      <header>
        <h1 className="page-title">Things</h1>
      </header>

      <section className="mt-10">
        <Pile pieces={PILE} />
      </section>

      <section className="mt-14">
        <Deck things={list} photos={THING_PHOTOS} />
      </section>

      <section id="gallery" className="mt-28">
        <h2 className="text-center font-serif text-[clamp(40px,7vw,64px)] leading-none font-normal">Gallery</h2>
        <div className="mt-10">
          <MemoryCard trips={records()} />
        </div>
      </section>

      <section id="top4" className="mt-28">
        <Top4 data={top4} />
      </section>
    </Page>
  );
}
