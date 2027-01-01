# samitmohan.github.io (personal site)

Next.js static export, deployed by `.github/workflows/pages.yml` on push to `main`. Run everything from `site/`.

<user-constraints>
  <constraint added="2026-11-12">
    This is the personal site: Things (deck, trip gallery, #Top4) at `/` and the personal posts at `/blog`.
    Served at samitmohan.in/fun (Samit, 2027-01-01: "why does it redirect me to github.io?"): basePath is /fun, and the work
    repo's vercel.json passes /fun through to GitHub Pages; samitmohan.github.io forwards there. A plain src to a file in
    public/ goes through asset() in src/lib/base.ts. Test with the base http://localhost:PORT/fun. A new page needs a rewrite there.
    The work portfolio is samitmohan.in (repo samitmohan/website). The nav's "samit mohan" goes to samitmohan.in (Samit, 2027-01-01);
    there is no other link.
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
  <constraint added="2027-01-01">
    Same chrome as samitmohan.in (Samit: "whatever changes we did here same there"): a flat 48px nav on solid paper with
    "samit mohan" (samitmohan.in), things, writing, and the disco-ball light switch (DiscoBall.tsx); mirror-ball favicons; a playable
    404. One accent, green, in :root. Removed, do not bring back: the crayon picker, crayon marks, pill nav and phone
    colour knob. The footer garden and its palette picker stay.
    The pile jumps when the lights go out. Section heads on Things are 15px and left-aligned. The gallery's start screen
    shows the saves dimly. In the dark a burst of club light sits behind the pile (Burst.tsx, after the Club Kid
    poster; Samit: "i love the club kid burst"). A dimmer, fixed one without the white middle sits behind /blog and the posts ("it looks
    fun to read w that on"); the greys are brighter there so text keeps 4.5:1. #Top4's numbers are subway bullets (1 2 3 red, 4 green), and the writing
    page draws the trips as stops on one line, newest first: Samit likes New York. On lights out the burst, the pile and the deck's fan move as one beat.
    A first visit follows the device's light or dark setting; the visitor's own flip then wins.
    Nothing on the page moves on its own. The PS2 boot plays once per visitor, with a skip. things-i-like is not listed on
    /blog (the deck is that post), and the deck has no "pick a card" button. No Sikkim pointer on the front page (Samit: "people can just go to writing").
  </constraint>
</user-constraints>

Before calling a change done: `npm run build`, `npx serve out -l 3211`,
`node scripts/smoke.mjs http://localhost:3211 shots`, `node scripts/interact.mjs`.
