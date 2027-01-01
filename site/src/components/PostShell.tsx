import { SITE_URL, asset } from "@/lib/base";
import { preload } from "react-dom";
import type { Metadata } from "next";
import Link from "next/link";
import { Burst } from "@/components/Burst";
import { Page } from "@/components/Page";
import { PostExtras } from "@/components/PostExtras";
import { TocRail } from "@/components/TocRail";
import { alternates } from "@/content/site";
import { formatPostDate, getAllPosts, type PostMeta } from "@/lib/blog";
import type { Heading } from "@/lib/markdown";

export function postMetadata(post: PostMeta): Metadata {
  return {
    title: post.title,
    description: post.description,
    alternates: alternates(`/blog/${post.slug}`),
    openGraph: { type: "article", title: post.title, description: post.description, publishedTime: post.date, images: ["/og/personal.png"] },
  };
}

/**
 * Everything around a post's body: the back link, title and date line, the contents rail and box, figure zoom and
 * j/k keys, and older/newer.
 */
export function PostShell({ post, toc: headings, children }: { post: PostMeta; toc: Heading[]; children: React.ReactNode }) {
  // A contents list only earns its space on a post with real sections. The phone box lists sections only; the
  // desktop rail also opens the sub-sections of the one being read.
  const sections = headings.filter((h) => h.depth === 2);
  const toc = sections.length >= 4 ? sections : [];
  // Headings like "1. what inference is" carry their own numbers; a second counter beside them reads "1 1.". The
  // minitorch paper numbers all but its appendix, so any numbered heading turns the counter off.
  const ownNumbers = toc.some((h) => /^\d+\.?\s/.test(h.text));

  const siblings = getAllPosts();
  const i = siblings.findIndex((p) => p.slug === post.slug);
  const prev = i < siblings.length - 1 ? siblings[i + 1] : null;
  const next = i > 0 ? siblings[i - 1] : null;

  // KaTeX hides maths until its fonts load (font-display: block, so glyphs never land in the wrong
  // font); fetching the two that most equations use alongside the stylesheet shortens that wait.
  if (post.math)
    for (const f of ["KaTeX_Main-Regular", "KaTeX_Math-Italic"])
      preload(asset(`/katex/fonts/${f}.woff2`), { as: "font", type: "font/woff2", crossOrigin: "" });

  const schema = {
    "@context": "https://schema.org",
    "@type": "Article",
    headline: post.title,
    description: post.description,
    image: `${SITE_URL}/og/personal.png`,
    author: { "@type": "Person", name: "Samit Mohan" },
    datePublished: post.date,
    mainEntityOfPage: `${SITE_URL}/blog/${post.slug}`,
  };

  return (
    <Page>
      <Burst reading />
      {post.math && <link rel="stylesheet" href={asset("/katex/katex.min.css")} precedence="default" />}
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(schema) }} />
      {toc.length > 0 && <TocRail toc={headings} />}
      <header>
        <Link href="/blog" className="meta -my-1 inline-block py-1 hover:text-accent">
          ← writing
        </Link>
        <h1 className="page-title mt-4">{post.title}</h1>
        <p className="meta mt-3">
          {formatPostDate(post.date)} · {post.readingTime} min read
        </p>
      </header>

      {/* Closed by default so a phone's first screen reaches the post; the xl rail replaces it on desktop. */}
      {toc.length > 0 && (
        <details className="mt-8 rounded-[var(--radius)] bg-surface p-5 xl:hidden">
          <summary className="meta cursor-pointer">contents</summary>
          <ol className="mt-2 space-y-1 text-[14px]">
            {toc.map((h, n) => (
              <li key={h.id} className="flex gap-3">
                {!ownNumbers && <span className="meta w-5">{n + 1}</span>}
                <a href={`#${h.id}`} className="inline-block min-w-6 py-0.5 text-ink hover:text-accent">{h.text}</a>
              </li>
            ))}
          </ol>
        </details>
      )}

      <div>
        {children}
        <PostExtras />
      </div>

      <nav aria-label="More posts" className="mt-16 grid grid-cols-2 gap-4">
        {prev ? (
          <Link prefetch={false} href={`/blog/${prev.slug}`} className="group rounded-[var(--radius)] bg-surface p-4">
            <span className="meta">← older</span>
            <span className="mt-1 block text-ink group-hover:text-accent">{prev.title}</span>
          </Link>
        ) : <span />}
        {next ? (
          <Link prefetch={false} href={`/blog/${next.slug}`} className="group rounded-[var(--radius)] bg-surface p-4 text-right">
            <span className="meta">newer →</span>
            <span className="mt-1 block text-ink group-hover:text-accent">{next.title}</span>
          </Link>
        ) : <span />}
      </nav>
    </Page>
  );
}
