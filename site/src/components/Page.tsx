import { Footer } from "./Footer";

/** The shared column: 620px, centred, room above for the fixed nav. */
export function Page({ children, wide = false }: { children: React.ReactNode; wide?: boolean }) {
  return (
    <div className="flex min-h-dvh flex-col">
      <main id="main" className={`mx-auto w-full px-4 pt-28 pb-12 sm:pt-32 ${wide ? "max-w-[1100px]" : "max-w-[620px]"}`}>{children}</main>
      <div className="mt-auto">
        <Footer />
      </div>
    </div>
  );
}
