import Link from "next/link";
import { Burst } from "@/components/Burst";
import { Page } from "@/components/Page";
import type { PostMeta } from "@/lib/blog";

const month = (date: string) => new Date(date).toLocaleDateString("en-US", { month: "short", year: "numeric", timeZone: "UTC" });

/** The trips as stops on one subway line, newest first with its stop filled in. things i like is not listed: the deck on Things is that post. */
export function PostList({ posts }: { posts: PostMeta[] }) {
  const trips = posts.filter((p) => p.tags.includes("personal"));
  return (
    <Page>
      <Burst reading />
      <header>
        <h1 className="page-title">Writing</h1>
      </header>
      <ol className="mt-12">
        {trips.map((p, i) => (
          <li key={p.slug} className="relative pl-10">
            {/* Each stop draws the track down to the next one; the last stop is the end of the line. */}
            {i < trips.length - 1 && <span className="absolute top-6 left-[7px] h-full w-1.5 bg-accent" aria-hidden />}
            <span
              className={`absolute top-[14px] left-0 size-5 rounded-full border-[3px] ${i === 0 ? "border-accent bg-accent ring-3 ring-[var(--accent-soft)]" : "border-ink bg-bg"}`}
              aria-hidden
            />
            <Link href={`/blog/${p.slug}`} prefetch={false} className="group grid grid-cols-[1fr_auto] gap-x-4 py-3">
              <span className="text-ink transition-colors group-hover:text-accent">{p.title}</span>
              <span className="meta self-baseline">{month(p.date)}</span>
              {p.description && <span className="col-span-2 mt-0.5 line-clamp-1 text-[14px]">{p.description}</span>}
            </Link>
          </li>
        ))}
      </ol>
    </Page>
  );
}
