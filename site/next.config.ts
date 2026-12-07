import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  // CSS inlined into the HTML: one less render-blocking request before first paint.
  experimental: { inlineCss: true },
};

export default nextConfig;
