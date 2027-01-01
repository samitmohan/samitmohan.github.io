import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/base";
import { getAllPosts } from "@/lib/blog";

export const dynamic = "force-static";

const PAGES = ["", "/blog"];

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    ...PAGES.map((p) => ({ url: `${SITE_URL}${p}` })),
    ...getAllPosts().map((p) => ({ url: `${SITE_URL}/blog/${p.slug}`, lastModified: p.date })),
  ];
}
