import type { Metadata } from "next";
import { JetBrains_Mono, Source_Sans_3 } from "next/font/google";
import { Nav } from "@/components/Nav";
import { ThemeController } from "@/components/ThemeController";
import { ThemeRail } from "@/components/ThemeRail";
import "./globals.css";

// One family for everything, set as in the minitorch paper: Source Sans 3 for text, titles, meta and UI, JetBrains
// Mono for code and figure data. Only the upright text face is preloaded: preloads share the first round trips with the stylesheet, and
// the mono and the italic (only posts set italic) swap in a moment later without blocking paint. next/font keeps the
// real family name, so both calls set the same variable to the same "Source Sans 3" family, upright and italic faces.
const sans = Source_Sans_3({ subsets: ["latin"], variable: "--font-source-sans" });
const sansItalic = Source_Sans_3({ subsets: ["latin"], style: "italic", preload: false, variable: "--font-source-sans" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains-mono", preload: false });

export const metadata: Metadata = {
  metadataBase: new URL("https://samitmohan.github.io"),
  title: { default: "Samit Mohan", template: "%s - Samit Mohan" },
  description: "Trips, lists, and things that are not about machine learning.",
  openGraph: { type: "website", siteName: "Samit Mohan", images: ["/og/things.png"] },
  twitter: { card: "summary_large_image" },
  icons: { icon: "/icon.svg", apple: "/apple-touch-icon.png" },
};

// Runs before first paint so a saved theme never flashes the other one.
const themeBoot = `try{var d=document.documentElement,t=localStorage.getItem("theme"),a=localStorage.getItem("accent");if(t==="dark")d.dataset.theme=t;if(a==="crimson")delete d.dataset.accent;else if(["swag-blue","ubuntu","vader","blonde"].indexOf(a)>-1)d.dataset.accent=a;if(localStorage.getItem("crayons")==="shown")delete d.dataset.crayons}catch(e){}`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="light" data-accent="blonde" data-crayons="hidden" data-scroll-behavior="smooth" className={`${sans.variable} ${sansItalic.variable} ${mono.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeBoot }} />
      </head>
      <body>
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-[100] focus:rounded-full focus:bg-ink focus:px-3 focus:py-1.5 focus:text-[13px] focus:text-bg">
          Skip to content
        </a>
        <ThemeController />
        <Nav />
        <ThemeRail />
        {children}
        <svg width="0" height="0" className="absolute" aria-hidden>
          {/* Broken, grainy crayon edge: displace the shape by fine noise, then eat holes in it with a second noise. */}
          <filter id="wax" x="-10%" y="-40%" width="120%" height="180%">
            <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="3" result="n" />
            <feDisplacementMap in="SourceGraphic" in2="n" scale="4" xChannelSelector="R" yChannelSelector="G" result="d" />
            <feTurbulence type="fractalNoise" baseFrequency="1.6" numOctaves="1" seed="9" result="g" />
            <feColorMatrix in="g" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -2.2 1.7" result="holes" />
            <feComposite in="d" in2="holes" operator="in" />
          </filter>
          {/* Same edge, far fewer holes: for small filled shapes such as the crayons in the theme rail. */}
          <filter id="wax-soft" x="-10%" y="-40%" width="120%" height="180%">
            <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="3" result="n" />
            <feDisplacementMap in="SourceGraphic" in2="n" scale="2" xChannelSelector="R" yChannelSelector="G" result="d" />
            <feTurbulence type="fractalNoise" baseFrequency="1.6" numOctaves="1" seed="9" result="g" />
            <feColorMatrix in="g" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -0.9 1.6" result="holes" />
            <feComposite in="d" in2="holes" operator="in" />
          </filter>
        </svg>
      </body>
    </html>
  );
}
