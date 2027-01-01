/** The site lives at samitmohan.in/fun: Vercel passes that path through to this repo's GitHub Pages (vercel.json in the work repo). */
export const BASE = "/fun";
export const SITE_URL = `https://samitmohan.in${BASE}`;
/** A file in public/ as the browser asks for it. next/link adds the base itself; a plain src does not. */
export const asset = (path: string) => BASE + path;
