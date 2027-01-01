/** The shared column: 620px, centred, room above for the fixed nav. The footer under it lives in layout.tsx. */
export function Page({ children, wide = false }: { children: React.ReactNode; wide?: boolean }) {
  return <main id="main" className={`mx-auto w-full px-4 pt-28 pb-12 sm:pt-32 ${wide ? "max-w-[1100px]" : "max-w-[620px]"}`}>{children}</main>;
}
