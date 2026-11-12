import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { PostShell, postMetadata } from "@/components/PostShell";
import { RunScripts } from "@/components/RunScripts";
import { getAllSlugs, getPost } from "@/lib/blog";
import { deferScripts } from "@/lib/defer-scripts";
import { markdownToHtml, type Heading } from "@/lib/markdown";

export const dynamicParams = false;

export function generateStaticParams() {
  return getAllSlugs().map((slug) => ({ slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const post = getPost((await params).slug);
  return post ? postMetadata(post) : {};
}

/** Drops a hand-written "## index" / "## table of contents" section; the rail and contents box replace it. */
function withoutOwnIndex(md: string): string {
  const lines = md.split("\n");
  const start = lines.findIndex((l) => /^##\s+(index|contents|table of contents)\s*$/i.test(l));
  if (start < 0) return md;
  const len = lines.slice(start + 1).findIndex((l) => /^(#{1,6}\s|---\s*$)/.test(l));
  lines.splice(start, len < 0 ? lines.length - start : len + 1);
  return lines.join("\n");
}

export default async function PostPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const post = getPost(slug);
  if (!post) notFound();

  const headings: Heading[] = [];
  const html = deferScripts(await markdownToHtml(withoutOwnIndex(post.content), post.math, headings));
  return (
    <PostShell post={post} toc={headings}>
      <RunScripts html={html} className="prose mt-10" />
    </PostShell>
  );
}
