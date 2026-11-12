import Link from "next/link";
import { Page } from "@/components/Page";
import type { PostMeta } from "@/lib/blog";

/** Posts grouped by year: title, minutes, and a line of description. */
export function PostList({ posts }: { posts: PostMeta[] }) {
  const years = Map.groupBy(posts, (p) => p.date.slice(0, 4));
  return (
    <Page>
      <header>
        <h1 className="page-title">Writing</h1>
      </header>
      {[...years].map(([year, list]) => (
        <section key={year} className="mt-12">
          <h2 className="meta">{year}</h2>
          <ul className="crayon-list mt-2">
            {list.map((p) => (
              <li key={p.slug}>
                <Link href={`/blog/${p.slug}`} prefetch={false} className="group grid grid-cols-[1fr_auto] gap-x-4 border-b border-hairline py-3">
                  <span className="text-ink transition-colors group-hover:text-accent">{p.title}</span>
                  <span className="meta self-baseline">{p.readingTime} min</span>
                  {p.description && <span className="col-span-2 mt-0.5 line-clamp-1 text-[14px]">{p.description}</span>}
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </Page>
  );
}
