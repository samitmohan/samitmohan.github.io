# samitmohan.github.io (personal site)

Next.js static export, deployed by `.github/workflows/pages.yml` on push to `main`. Run everything from `site/`.

<user-constraints>
  <constraint added="2026-11-12">
    This is the personal site: Things (deck, trip gallery, #Top4) at `/` and the personal posts at `/blog`.
    The work portfolio is samitmohan.in (repo samitmohan/website). Neither site links to the other.
    Split out of the portfolio on 2026-11-12; the two sites share no code from here on.
  </constraint>
  <constraint added="2026-10-19">
    Never invent personal content (likes, captions, lists, facts about Samit). Text shown as his must come from
    his own posts or what he says in conversation. Stand-ins only when marked `placeholder: true` in the data.
    The things-I-like captions are read straight from the bullets of content/posts/2025-01-01-things-i-like.md.
  </constraint>
  <constraint added="2026-11-12">
    public/ holds redirect stubs for the old Jekyll post URLs (/tech/..., /fun/..., /goals/..., /projects/,
    /search/) and the live /ask demo. Keep them; inbound links depend on them.
  </constraint>
</user-constraints>

Before calling a change done: `npm run build`, `npx serve out -l 3211`,
`node scripts/smoke.mjs http://localhost:3211 shots`, `node scripts/interact.mjs`.
