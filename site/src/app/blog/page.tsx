import type { Metadata } from "next";
import { PostList } from "@/components/PostList";
import { getAllPosts } from "@/lib/blog";
import { alternates } from "@/content/site";

export const metadata: Metadata = {
  title: "Writing",
  description: "Trips, lists, and things that are not about machine learning.",
  alternates: alternates("/blog"),
  openGraph: { images: ["/og/personal.png"] },
};

export default function Blog() {
  return <PostList posts={getAllPosts()} />;
}
