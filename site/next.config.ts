import type { NextConfig } from "next";
import { BASE } from "./src/lib/base";

const nextConfig: NextConfig = {
  output: "export",
  basePath: BASE,
  trailingSlash: false, // as on samitmohan.in, which would redirect a trailing slash away
  images: { unoptimized: true },
  // CSS inlined into the HTML: one less render-blocking request before first paint.
  experimental: { inlineCss: true },
};

export default nextConfig;
