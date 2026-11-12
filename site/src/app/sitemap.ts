import type { MetadataRoute } from "next";
import { getAllPosts } from "@/lib/blog";

export const dynamic = "force-static";

const BASE = "https://samitmohan.github.io";
const PAGES = ["", "/blog"];

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    ...PAGES.map((p) => ({ url: `${BASE}${p}` })),
    ...getAllPosts().map((p) => ({ url: `${BASE}/blog/${p.slug}`, lastModified: p.date })),
  ];
}
