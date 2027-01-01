import type { Metadata } from "next";
import { JetBrains_Mono, Source_Sans_3 } from "next/font/google";
import { Footer } from "@/components/Footer";
import { Nav } from "@/components/Nav";
import { ThemeController } from "@/components/ThemeController";
import { SITE_URL, asset } from "@/lib/base";
import "./globals.css";

// One family for everything, set as in the minitorch paper: Source Sans 3 for text, titles, meta and UI, JetBrains
// Mono for code and figure data. Only the upright text face is preloaded: preloads share the first round trips with the stylesheet, and
// the mono and the italic (only posts set italic) swap in a moment later without blocking paint. next/font keeps the
// real family name, so both calls set the same variable to the same "Source Sans 3" family, upright and italic faces.
const sans = Source_Sans_3({ subsets: ["latin"], variable: "--font-source-sans" });
const sansItalic = Source_Sans_3({ subsets: ["latin"], style: "italic", preload: false, variable: "--font-source-sans" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains-mono", preload: false });

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: { default: "Samit Mohan", template: "%s - Samit Mohan" },
  description: "Trips, lists, and things that are not about machine learning.",
  openGraph: { type: "website", siteName: "Samit Mohan", images: ["/og/things.png"] },
  twitter: { card: "summary_large_image" },
  // Safari skips SVG favicons, so the PNG is listed too.
  icons: { icon: [{ url: asset("/icon0.png"), sizes: "32x32" }, { url: asset("/icon.svg"), type: "image/svg+xml" }], apple: asset("/apple-touch-icon.png") },
};

// The files are served from GitHub Pages, but the address is samitmohan.in/fun: someone on the old one goes there, same page.
const moved = `if(location.hostname==="samitmohan.github.io")location.replace("${SITE_URL}"+location.pathname.replace(/(\\/index)?(\\.html|\\/)$/,"")+location.search+location.hash)`;

// Runs before first paint, so the theme never flashes: the visitor's own pick if they made one, else their device's setting.
const themeBoot = `var t;try{t=localStorage.getItem("theme")}catch(e){}if(t?t==="dark":matchMedia("(prefers-color-scheme: dark)").matches)document.documentElement.dataset.theme="dark"`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="light" data-scroll-behavior="smooth" className={`${sans.variable} ${sansItalic.variable} ${mono.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: moved }} />
        <script dangerouslySetInnerHTML={{ __html: themeBoot }} />
      </head>
      <body>
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-[100] focus:rounded-full focus:bg-ink focus:px-3 focus:py-1.5 focus:text-[13px] focus:text-bg">
          Skip to content
        </a>
        <ThemeController />
        <Nav />
        {/* Clipped sideways: on a phone, cards and things in mid-air can pass the edge. */}
        <div className="flex min-h-dvh flex-col overflow-x-clip">
          {children}
          {/* Here and not in each page, so the garden stays as it is while the page above it changes. */}
          <div className="mt-auto">
            <Footer />
          </div>
        </div>
      </body>
    </html>
  );
}
