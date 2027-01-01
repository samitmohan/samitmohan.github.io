// Exercises the interactive pieces in a real browser against the static export.
//
//   npx serve out -l 3211 &
//   node scripts/interact.mjs [baseUrl] [part/parts]   e.g. 1/3, 2/3 and 3/3 side by side
//
// Each check prints ok/FAIL; the script exits non-zero if any fail.
import { chromium } from "playwright";

const base = process.argv[2] ?? "http://localhost:3212/fun";
const browser = await chromium.launch();
const [part, parts] = (process.argv[3] ?? "1/1").split("/").map(Number);
let failed = 0;
let nth = 0;

async function check(name, fn, opts = {}) {
  if (nth++ % parts !== part - 1) return;
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...opts });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  try {
    const detail = await fn(page);
    if (errors.length) throw new Error(errors.join("; "));
    console.log(`ok   ${name}${detail ? ` (${detail})` : ""}`);
  } catch (e) {
    failed++;
    console.log(`FAIL ${name}: ${e.message.split("\n")[0]}`);
  }
  await ctx.close();
}

const expect = (cond, msg) => {
  if (!cond) throw new Error(msg);
};

await check("the disco ball rolls across its slot, flips the theme, then stops drawing", async (page) => {
  await page.goto(base + "/");
  const button = page.getByRole("button", { name: "switch light and dark" });
  const ball = button.locator("canvas").last();
  const pixels = () => ball.evaluate((c) => c.toDataURL());
  const x0 = (await ball.boundingBox()).x;
  await button.click();
  await page.mouse.move(700, 450);
  await page.waitForTimeout(2500);
  expect((await page.getAttribute("html", "data-theme")) === "dark", "click did not flip to dark");
  const x1 = (await ball.boundingBox()).x;
  expect(Math.abs(x1 - x0 - 30) < 1, `ball moved ${x1 - x0}px, not 30`);
  const rest = await pixels();
  await page.waitForTimeout(300);
  expect((await pixels()) === rest, "still drawing at rest");
});

await check("phone: the light switch is one tap away, and the nav leaves while reading down", async (page) => {
  await page.goto(base + "/blog/week-in-goa");
  const button = page.getByRole("button", { name: "switch light and dark" });
  await button.tap();
  await page.waitForTimeout(900);
  expect((await page.getAttribute("html", "data-theme")) === "dark", "a tap did not flip to dark");
  await page.evaluate(() => scrollTo({ top: 900, behavior: "instant" }));
  await page.waitForTimeout(500);
  const b = await button.boundingBox();
  expect(b.y + b.height < 0, `while reading down the switch still sits at y=${b.y}`);
  await page.evaluate(() => scrollBy({ top: -200, behavior: "instant" }));
  await page.waitForTimeout(500);
  expect((await button.boundingBox()).y >= 0, "scrolling up did not bring the nav back");
}, { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });

await check("light switch: three quick clicks flip three times", async (page) => {
  await page.goto(base + "/", { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(2500);
  const b = await page.getByRole("button", { name: "switch light and dark" }).boundingBox();
  await page.mouse.move(b.x + 30, b.y + 16);
  await page.evaluate(() => {
    window.seen = { flips: 0 };
    addEventListener("themechange", () => window.seen.flips++);
  });
  for (let k = 0; k < 3; k++) {
    await page.mouse.down();
    await page.mouse.up();
    await page.mouse.move(b.x + 30 + (k % 2), b.y + 16);
    await page.waitForTimeout(250);
  }
  const { flips } = await page.evaluate(() => window.seen);
  expect(flips === 3, `${flips} flips`);
});

await check("footer: the same garden stays through a page change", async (page) => {
  await page.setViewportSize({ width: 1280, height: 2600 }); // tall enough to have the footer in view
  await page.goto(base + "/", { waitUntil: "domcontentloaded" });
  const garden = page.locator("footer canvas");
  await garden.waitFor({ timeout: 8000 });
  await garden.evaluate((c) => (c.dataset.kept = c.width));
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "writing" }).click();
  await page.waitForURL(/\/blog/);
  const [kept, now] = await garden.evaluate((c) => [c.dataset.kept, String(c.width)]);
  expect(kept === now, `the garden was ${kept}px wide, now ${now}px`);
});

await check("theme switch: the whole page has changed on the reveal's first frame", async (page) => {
  await page.goto(base + "/");
  await page.waitForTimeout(1500);
  const ball = page.getByRole("button", { name: "switch light and dark" });
  const settled = () => page.evaluate(() => [document.querySelector("footer"), document.body].map((el) => getComputedStyle(el).backgroundColor).join());
  for (const way of ["dark", "light"]) {
    await page.evaluate(() => {
      window.first = new Promise((done) => addEventListener("themechange", () => requestAnimationFrame(() => done({
        colours: [document.querySelector("footer"), document.body].map((el) => getComputedStyle(el).backgroundColor).join(),
        fading: document.getAnimations().filter((a) => a instanceof CSSTransition && /color/.test(a.transitionProperty)).length,
      })), { once: true }));
    });
    await ball.click();
    const first = await page.evaluate(() => window.first);
    await page.waitForTimeout(1500);
    expect(first.fading === 0, `to ${way}: ${first.fading} colours still fading`);
    expect(first.colours === (await settled()), `to ${way}: opened on ${first.colours}, ended on ${await settled()}`);
  }
});

await check("theme switch: one ball, rolling the whole way without a jump", async (page) => {
  await page.goto(base + "/");
  await page.waitForTimeout(1500);
  for (const end of [30, 0]) {
    await page.evaluate(() => {
      window.roll = [];
      const ball = document.querySelector("[data-ball]"), from = ball.closest("button").getBoundingClientRect().left + 2;
      const t0 = performance.now();
      const look = () => {
        window.roll.push([ball.getBoundingClientRect().left - from, document.documentElement.dataset.vt ? getComputedStyle(ball).viewTransitionName : "ball"]);
        if (performance.now() - t0 < 1300) requestAnimationFrame(look);
      };
      look();
    });
    await page.getByRole("button", { name: "switch light and dark" }).click();
    await page.waitForTimeout(1400);
    const roll = await page.evaluate(() => window.roll);
    const step = Math.max(...roll.slice(1).map(([x], i) => Math.abs(x - roll[i][0])));
    expect(step < 10, `the ball jumps ${step.toFixed(1)}px in one frame`);
    expect(Math.abs(roll.at(-1)[0] - end) < 0.5, `it stops at ${roll.at(-1)[0]}px, not ${end}`);
    expect(roll.every(([, name]) => name === "ball"), "the ball is inside the page's picture during the reveal");
  }
});

await check("404: the run starts at NaN, and a lower learning rate converges and shows the way home", async (page) => {
  await page.goto(base + "/no-such-page");
  const home = page.getByRole("link", { name: "converged, go home" });
  expect(/NaN/.test(await page.locator("main [aria-live]").innerText()), "does not start diverged");
  expect((await home.count()) === 0, "the way home shows before converging");
  const lr = page.getByRole("slider", { name: /learning rate/ });
  await lr.fill("0.05");
  expect((await home.count()) === 0, "a crawling run counts as converged");
  await lr.fill("1.5");
  await home.click();
  await page.waitForURL(base);
});

await check("nav: the name goes to samitmohan.in, things is home", async (page) => {
  await page.goto(base + "/blog", { waitUntil: "domcontentloaded" });
  const nav = page.getByRole("navigation", { name: "Main" });
  expect((await nav.getByRole("link", { name: "samit mohan" }).getAttribute("href")) === "https://samitmohan.in", "the name does not go to samitmohan.in");
  await nav.getByRole("link", { name: "things" }).click();
  await page.waitForURL(base);
});

await check("burst: club light behind the pile in the dark only", async (page) => {
  await page.goto(base + "/", { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(2500);
  const burst = page.locator("canvas.burst");
  expect(!(await burst.isVisible()), "the burst shows in the light");
  await page.getByRole("button", { name: "switch light and dark" }).click();
  await burst.waitFor({ state: "visible", timeout: 3000 });
  const [core, corner] = await burst.evaluate((c) => {
    const alpha = (x, y) => c.getContext("2d").getImageData(x, y, 1, 1).data[3];
    return [alpha(c.width >> 1, c.height * 0.42), alpha(2, c.height - 2)];
  });
  expect(core > 200 && corner < 60, `alpha ${core} in the middle, ${corner} in the corner`);
});

for (const route of ["/blog", "/blog/week-in-goa"])
  await check(`burst: dim behind ${route} in the dark, and every grey stays readable on it`, async (page) => {
    await page.goto(base + route, { waitUntil: "domcontentloaded" });
    await page.waitForTimeout(2500);
    const burst = page.locator("canvas.burst--reading");
    expect(!(await burst.isVisible()), "the burst shows in the light");
    await page.getByRole("button", { name: "switch light and dark" }).click();
    await burst.waitFor({ state: "visible", timeout: 3000 });
    await page.waitForTimeout(2200);
    const worst = await burst.evaluate((c) => {
      const lum = (rgb) => rgb.map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4).reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
      const { data } = c.getContext("2d").getImageData(0, 0, c.width, c.height);
      const show = Number(getComputedStyle(c).opacity), bg = [11, 12, 7];
      // Averaged over 8px rows, as the eye does with the film grain.
      let top = 0;
      for (let i = 0; i + 32 <= data.length; i += 32) {
        const px = [0, 0, 0];
        for (let n = 0; n < 32; n += 4) for (let k = 0; k < 3; k++) px[k] += ((data[i + n + k] - bg[k]) * (data[i + n + 3] / 255) * show + bg[k]) / 8;
        top = Math.max(top, lum(px));
      }
      const texts = [...document.querySelectorAll("main :is(h1, h2, p, li, a, span, figcaption)")].filter((el) => [...el.childNodes].some((n) => n.nodeType === 3 && n.data.trim()) && el.checkVisibility());
      return Math.min(...texts.map((el) => (lum(getComputedStyle(el).color.match(/[\d.]+/g).slice(0, 3).map(Number)) + 0.05) / (top + 0.05)));
    });
    expect(worst >= 4.5, `worst contrast ${worst.toFixed(2)}`);
  });

await check("writing: the trips are stops on one line, newest first", async (page) => {
  await page.goto(base + "/blog", { waitUntil: "domcontentloaded" });
  const stops = await page.locator("main ol a").evaluateAll((as) => as.map((a) => a.getAttribute("href").replace(/\/$/, "")));
  expect(stops.join() === ["week-or-more-in-sikkim", "week-in-goa", "week-in-bombay"].map((p) => `${new URL(base).pathname}/blog/${p}`).join(), stops.join());
  expect((await page.locator('main a[href*="things-i-like"]').count()) === 0, "things i like is listed");
});

await check("pile: the heap jumps when the lights go out, settles again, and stays put when they come on", async (page) => {
  await page.goto(base + "/", { waitUntil: "domcontentloaded" });
  const ys = () => page.locator("img[data-i]").evaluateAll((els) => els.map((e) => new DOMMatrix(e.style.transform).f));
  const settle = async () => {
    let last = "";
    for (let k = 0; k < 40; k++) {
      await page.waitForTimeout(400);
      const now = (await ys()).map(Math.round).join();
      if (now === last && !/NaN/.test(now) && (await page.locator('img[data-i="0"]').evaluate((e) => e.style.visibility === "visible"))) return ys();
      last = now;
    }
    throw new Error("the heap never settles");
  };
  const flip = page.getByRole("button", { name: "switch light and dark" });
  const highest = async (from) => {
    let up = 0;
    for (let k = 0; k < 12; k++) {
      await page.waitForTimeout(80);
      up = Math.max(up, ...(await ys()).map((y, i) => from[i] - y));
    }
    return Math.round(up);
  };
  const rest = await settle();
  await flip.click();
  const up = await highest(rest);
  const landed = await settle();
  await flip.click();
  const still = await highest(landed);
  expect(up > 60 && still < 3, `rose ${up}px going dark, ${still}px going light`);
  return `rose ${up}px, then settled`;
});

await check("deck: the hand fans open when the lights go out, and stays still when they come on", async (page) => {
  await page.goto(base + "/", { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(2500);
  const flip = page.getByRole("button", { name: "switch light and dark" });
  const fanning = () => page.locator("button.deck-card").evaluateAll((cs) => cs.filter((c) => c.getAnimations().some((a) => !(a instanceof CSSAnimation) && !(a instanceof CSSTransition) && a.playState === "running")).length);
  await flip.click();
  await page.waitForTimeout(300);
  const dark = await fanning();
  await page.waitForTimeout(1500);
  await flip.click();
  await page.waitForTimeout(300);
  expect(dark === 7 && (await fanning()) === 0, `${dark} cards fanning in the dark, ${await fanning()} in the light`);
});

await check("deck: clicking a card turns it over and opens its photo; shuffle deals a new hand", async (page) => {
  await page.goto(base + "/");
  await page.getByRole("heading", { name: "Things I like" }).scrollIntoViewIfNeeded();
  await page.waitForTimeout(1200);
  await page.getByRole("button", { name: /card 7, face down/ }).click();
  const dialog = page.getByRole("dialog");
  await dialog.waitFor({ timeout: 3000 });
  const name = await dialog.getAttribute("aria-label");
  // The opened card's face is the thing's photo, and it must actually load.
  const img = dialog.locator(".deck-card--big img");
  await img.evaluate((el) => (el.complete ? null : new Promise((r) => (el.onload = el.onerror = r))));
  const w = await img.evaluate((el) => el.naturalWidth);
  expect(w > 0, `opened card photo did not load (${await img.getAttribute("src")})`);
  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "detached", timeout: 3000 });
  await page.getByRole("button", { name: "shuffle" }).click();
  await page.waitForTimeout(1250);
  const down = await page.getByRole("button", { name: /face down/ }).count();
  expect(down === 7, `expected a fresh face-down hand of 7, saw ${down}`);
  return `"${name}"`;
});

await check("deck: every opened card is one size, its photo fills one frame, and a list line opens its card", async (page) => {
  await page.goto(base + "/");
  await page.getByText(/all \d+ as a list/).click();
  const lines = page.locator("details ul button");
  const n = await lines.count();
  const sizes = new Set(), frames = new Set(), unfilled = [];
  for (let i = 0; i < n; i++) {
    const want = (await lines.nth(i).innerText()).replace(/^·\s*/, "").trim();
    await lines.nth(i).click();
    const dialog = page.getByRole("dialog");
    await dialog.waitFor({ timeout: 3000 });
    expect((await dialog.getAttribute("aria-label")) === want, `list line "${want}" opened "${await dialog.getAttribute("aria-label")}"`);
    await page.waitForTimeout(950); // the card's reveal scales it in
    const m = await dialog.evaluate(async (d) => {
      const card = d.querySelector(".deck-card--big"), img = card.querySelector("img");
      if (img && !img.complete) await new Promise((r) => (img.onload = img.onerror = r));
      const R = (e) => { const x = e.getBoundingClientRect(); return `${Math.round(x.width)}x${Math.round(x.height)}`; };
      return { card: R(card), frame: img ? R(img.parentElement) : null, img: img ? R(img) : null };
    });
    sizes.add(m.card);
    if (m.frame) { frames.add(m.frame); if (m.img !== m.frame) unfilled.push(want); }
    await page.keyboard.press("Escape");
    await dialog.waitFor({ state: "detached", timeout: 3000 });
  }
  expect(sizes.size === 1, `opened cards come in ${sizes.size} sizes: ${[...sizes].join(", ")}`);
  expect(frames.size === 1, `photo frames come in ${frames.size} sizes: ${[...frames].join(", ")}`);
  expect(unfilled.length === 0, `photos not filling the frame: ${unfilled.join("; ")}`);
  return `${n} cards opened from the list, all ${[...sizes][0]}, frame ${[...frames][0]}`;
});

await check("deck: shuffle deals seven cards not in the last hand; another never repeats until all have shown", async (page) => {
  await page.goto(base + "/");
  await page.getByRole("heading", { name: "Things I like" }).scrollIntoViewIfNeeded();
  await page.waitForTimeout(1200);
  // The hand's identities, read from each card's turned-over face.
  const handNow = async () => {
    for (let i = 1; i <= 7; i++) {
      await page.getByRole("button", { name: `card ${i}, face down` }).dispatchEvent("click");
      await page.waitForTimeout(600);
      await page.keyboard.press("Escape");
    }
    return new Set(await page.locator("button.deck-card p").allInnerTexts());
  };
  let prev = await handNow();
  for (let r = 0; r < 5; r++) {
    await page.getByRole("button", { name: "shuffle" }).click();
    await page.waitForTimeout(1250);
    const next = await handNow();
    const kept = [...next].filter((t) => prev.has(t));
    expect(next.size === 7 && kept.length === 0, `shuffle ${r + 1}: ${next.size} cards, ${kept.length} carried over (${kept.join("; ")})`);
    prev = next;
  }
  await page.reload(); // the hands read above count as shown
  await page.waitForTimeout(1500);
  await page.locator("button.deck-card").last().click();
  const dialog = page.getByRole("dialog");
  await dialog.waitFor({ timeout: 3000 });
  const total = await page.locator("details ul button").count();
  const seen = [await dialog.getAttribute("aria-label")];
  for (let k = 1; k < total; k++) {
    await dialog.getByRole("button", { name: "another" }).click();
    await page.waitForFunction((last) => document.querySelector("[role=dialog]")?.getAttribute("aria-label") !== last, seen.at(-1), { timeout: 3000 });
    seen.push(await dialog.getAttribute("aria-label"));
  }
  expect(new Set(seen).size === total, `${total} picks showed ${new Set(seen).size} different cards`);
  return `5 shuffles with no carry-over; ${total} picks, all different`;
});

await check("an open card covers the whole window", async (page) => {
  await page.goto(base + "/");
  await page.getByRole("heading", { name: "Things I like" }).scrollIntoViewIfNeeded();
  await page.waitForTimeout(1200);
  await page.locator("button.deck-card").last().click();
  const dialog = page.getByRole("dialog");
  await dialog.waitFor({ timeout: 3000 });
  // The backdrop must cover the whole viewport, not just the section it lives in.
  const cover = await dialog.evaluate((d) => {
    const r = d.parentElement.getBoundingClientRect();
    return [Math.round(r.width), innerWidth, Math.round(r.height), innerHeight];
  });
  expect(cover[0] === cover[1] && cover[2] === cover[3], `backdrop ${cover[0]}x${cover[2]} in a ${cover[1]}x${cover[3]} viewport`);
  return `"${await dialog.getAttribute("aria-label")}"`;
});

await check("gallery: a memory-card save opens and pages through photos", async (page) => {
  await page.goto(base + "/");
  await page.getByRole("button", { name: "Start the memory card" }).click();
  await page.waitForTimeout(1500);
  await page.getByRole("button", { name: "Skip to the memory card" }).click();
  await page.waitForTimeout(1200);
  await page.getByRole("button", { name: /^Goa, .* Open\.$/ }).click();
  const dialog = page.getByRole("dialog", { name: "Goa" });
  await dialog.waitFor({ timeout: 3000 });
  await page.waitForTimeout(900); // the loading bar
  const shown = () => dialog.locator("img").getAttribute("src");
  const before = await shown();
  await page.keyboard.press("ArrowRight");
  await page.waitForTimeout(300);
  const after = await shown();
  expect(before && after && before !== after, `photo did not change: ${before} -> ${after}`);
  // The on-screen controller buttons work too, and the viewer covers the whole viewport.
  const cover = await dialog.evaluate((d) => [Math.round(d.getBoundingClientRect().width), innerWidth]);
  expect(cover[0] === cover[1], `viewer ${cover[0]}px wide in a ${cover[1]}px viewport`);
  await dialog.getByRole("button", { name: /next/ }).click();
  await page.waitForTimeout(300);
  expect((await shown()) !== after, "the next button did nothing");
  await dialog.getByRole("button", { name: /back a photo/ }).click();
  await page.waitForTimeout(300);
  expect((await shown()) === after, "the back-a-photo button did nothing");
  await dialog.getByRole("button", { name: /^back$/ }).click();
  await dialog.waitFor({ state: "detached", timeout: 3000 });
  // Dashboard hints: enter opens the selected save, back powers off.
  await page.getByRole("group", { name: "Memory card" }).getByRole("button", { name: /enter/ }).click();
  await page.getByRole("dialog").waitFor({ timeout: 3000 });
  await page.keyboard.press("Escape");
  await page.getByRole("group", { name: "Memory card" }).getByRole("button", { name: /^back$/ }).click();
  // Once seen, the boot is not played again, in this visit or the next.
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForTimeout(2000);
  await page.getByRole("button", { name: "Start the memory card" }).click();
  await page.getByRole("group", { name: "Memory card" }).waitFor({ timeout: 1000 });
});

for (const [w, h] of [[1440, 900], [390, 844]]) {
  await check(`#Top4 at ${w}px: switching tabs never moves the footer; hidden panels take no clicks or focus`, async (page) => {
    await page.goto(base + "/");
    await page.locator("#top4").scrollIntoViewIfNeeded();
    const where = () => page.evaluate(() => [Math.round(document.querySelector("#top4").getBoundingClientRect().height), Math.round(document.querySelector("footer").getBoundingClientRect().top + scrollY)]);
    const seen = new Map();
    for (const tab of ["youtube", "movies", "artists", "books"]) {
      await page.getByRole("tab", { name: tab }).click();
      await page.waitForTimeout(700);
      seen.set(tab, await where());
      const live = await page.locator('#top4 ol:not([aria-hidden="true"]) li').count();
      const hiddenFocusable = await page.locator('#top4 ol[aria-hidden="true"]').evaluateAll((ols) => ols.every((o) => o.inert));
      expect(live === 4 && hiddenFocusable, `${tab}: ${live} visible picks, hidden panels inert: ${hiddenFocusable}`);
    }
    const tops = new Set([...seen.values()].map((v) => v[1]));
    expect(tops.size === 1, `footer top moved across tabs: ${[...seen].map(([k, v]) => `${k} ${v[1]}`).join(", ")}`);
    return `#Top4 ${[...seen.values()][0][0]}px tall on every tab, footer at ${[...tops][0]}px`;
  }, { viewport: { width: w, height: h } });
}

await check("things I like cards are the post's own bullets", async (page) => {
  const reader = await page.context().newPage();
  await reader.goto(base + "/blog/things-i-like");
  const post = await reader.locator(".prose").innerText();
  const bullets = await reader.locator(".prose li").count();
  await reader.close();
  await page.goto(base + "/");
  await page.getByRole("heading", { name: "Things I like" }).scrollIntoViewIfNeeded();
  await page.waitForTimeout(1200);
  const seen = new Set();
  for (let r = 0; r < Math.ceil(bullets / 7); r++) {
    // Faces render only once a card is turned over, so turn the whole hand first.
    // dispatchEvent skips hit-testing: the fanned cards overlap each other.
    for (let i = 1; i <= 7; i++) {
      await page.getByRole("button", { name: `card ${i}, face down` }).dispatchEvent("click");
      await page.waitForTimeout(650);
      await page.keyboard.press("Escape");
    }
    for (const t of await page.locator("button.deck-card p").allInnerTexts()) {
      expect(post.includes(t), `card text not in the post: "${t}"`);
      seen.add(t);
    }
    await page.getByRole("button", { name: "shuffle" }).click();
    await page.waitForTimeout(1250);
  }
  expect(seen.size === bullets, `saw ${seen.size} of ${bullets} bullets across the deck`);
  return `${seen.size}/${bullets} cards, all verbatim`;
});

await browser.close();
process.exit(failed ? 1 : 0);
