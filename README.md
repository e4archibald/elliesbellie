# Ellie’s bellie

A personal archive site — photographs, drawings, essays, electronics, found
things. Laid out as a **sketchbook**: dotted paper, pencil for the type, green
pen for anything added afterwards, and every entry a taped-down print on the
page.

Static [Astro](https://astro.build) site, deployed to GitHub Pages by Actions
on every push to `main`.

---

## Running it

```bash
npm install
npm run dev      # http://localhost:4321/
npm run build    # -> dist/
npm run preview  # serve dist/ exactly as Pages will
npm run check    # types + Astro diagnostics
```

## Adding an entry

Drop a Markdown file in `src/content/log/`. The filename becomes the URL.

```markdown
---
title: Estuary, before the tide turned
date: 2026-09-16
category: photography     # photography | drawing | essays | electronics | found
kicker: FILM · 35MM       # the small mono line above the title
blurb: One or two sentences. Pencilled under the title, and used in the log.
image: ./estuary.jpg      # optional — omit and the hatched placeholder stands in
imageAlt: Wet sand at low tide
slot: film scan · 4:5     # the text inside that placeholder
draft: false              # true hides it from production builds
---

The body, in Markdown.
```

That is the only step. The cards on the homepage table and its filter
counts, the two-stage slider, the log, the category pages, the counts in the
footer, the RSS feed and the sitemap are all derived from these files — nothing to update
by hand.

### Several images on one page

For the stages of one drawing, or a run of frames, add a `gallery`. On the
entry page they sit two to a row, each pair at the same height (one above the
other on phones), each with an optional caption, numbered in order. An odd
one at the end keeps the size of the pairs above it. `image` is still the one
that stands for the entry everywhere else — the cards and the log — so it is
usually one of the gallery images too.

The newest entry with two or more gallery images also gets the slider on the
homepage: the first image laid over the last, with a line to drag between
them. The captions label its two ends. A run of separate frames — a roll, a
walk — has no before and after to compare, so mark it `series: true` and it is
left off the slider (see `somebody-was-blowing-bubbles.md`).

```yaml
image: ./face-2.jpg
imageAlt: What the cover shows, for anyone who cannot see it
gallery:
  - image: ./face-1.jpg
    alt: What this one shows
    caption: Construction lines
  - image: ./face-2.jpg
    alt: What this one shows
    caption: Features drawn in
```

A title, blurb or alt text with a colon followed by a space in it has to be
quoted, or written as a `>-` block the way `a-face-from-the-guidelines-up.md`
does it.

### A drawing taken apart

Photograph a drawing at each stage as it goes, and the entry page can also
take it apart in 3D: sheets of tracing paper, each holding only what was
drawn on it. It rubs itself out and draws itself again, photo by photo, then
comes apart, and can be turned and stepped through (see
`a-figure-box-by-box.md`, and `down-on-one-hand.md` for a long one). The
photos go through `tools/stage-layers.py` instead of `clean-sketch.py`, in the
order they were taken, the finished one last:

```bash
python3 tools/stage-layers.py src/content/log/name IMG_1.jpg IMG_2.jpg IMG_3.jpg
```

That makes a sheet for each photo. For a long run of photos, put several on
one sheet, with a `/` between the sheets:

```bash
python3 tools/stage-layers.py src/content/log/name IMG_1.jpg / IMG_2.jpg IMG_3.jpg / IMG_4.jpg IMG_5.jpg
```

Every photo is still a step of its own while it draws itself again; the
sheets are only what it comes apart into. The tool cleans them the same way,
lines each one up exactly over the ones after it (bending the page a little,
since a sketchbook page is never quite flat), crops them all alike, and
writes `name-1.jpg` … for the gallery, and a `name-K-layer.png` for each
sheet, K the number of its last photo: not pictures, but what that sheet
holds and the order it went down in. Lines rubbed out on the way are kept on
the sheet they were drawn on, with the photo they went by, so they go again
as it draws itself, and stay faintly on their sheet once it is apart. Give the
last image of each sheet its `layer`, and, if its caption will not do, a
`sheet` to name it:

```yaml
gallery:
  - image: ./name-1.jpg
    layer: ./name-1-layer.png
    alt: What this one shows
    caption: Line of action
  - image: ./name-2.jpg
    alt: What this one shows
    caption: A box for the head
  - image: ./name-3.jpg
    layer: ./name-3-layer.png
    sheet: Head and ribcage
    alt: What this one shows
    caption: Shoulders
```

The tool prints that much for you, with the gaps to fill in. When the last
image of a gallery has a layer, and another one does too, the 3D view goes
above the photos: with a button for each sheet, or, where a sheet holds
several photos, a scrubber through all of them. Without JavaScript or WebGL
it is not shown, and the photos are the page as before. A gallery of more
than six images goes three to a row (two on a phone). The tool reports a
photo that adds almost nothing new and rubs nothing out; that is usually the
same moment photographed twice, and is better left out. It needs Pillow,
numpy, OpenCV, SciPy and scikit-image (`pip install pillow numpy
opencv-python-headless scipy scikit-image`).

### A page of links

For places elsewhere on the web, add `links`: each one is a scrap of paper
taped to the page, in order, with its name, where it goes and a note (see
`cool-creative-places-online.md`).

```yaml
links:
  - name: Museo
    url: https://museo.app      # the whole address — the build stops without the https://
    image: ./name-museo.jpg     # optional — a screenshot, above the words
    note: >-
      What is good about it.
```

Screenshots can be added one at a time; a scrap without one is just the words.
Crop off the browser's own bar and tabs first. They are all shown 16:9, cut
from the top down, so a screenshot taken on a computer shows more than one
taken on a phone.

### Images

Images go next to the entry that uses them and are referenced relatively.
Astro processes and hashes them at build time. **Export at web sizes** (long
edge ~2000px, under ~300 KB); the originals belong in a backup, not in git.

Phone photos of pencil drawings go through `tools/clean-sketch.py` first. It
takes out the lamp's colour, the fall-off toward the edges and any hand
shadow, sets the paper to one soft white so every drawing on the site sits on
the same sheet, and saves a 2000px sRGB JPEG with no metadata — no location,
no camera details. It needs Pillow and numpy.

```bash
python3 tools/clean-sketch.py photo.jpg src/content/log/name.jpg
```

Portrait images are handled everywhere: a card crops to 4:5, and an entry
page never lets a figure run taller than about one screen.

## Turning the site off-white

`src/styles/global.css` holds both palettes as custom properties. Dark mode
is the same sketchbook at night, not an inversion: the sheet goes dark, the
graphite turns to chalk and the pen brightens so it still reads — but the
prints stay paper, with their own ink, because they are objects lying on the
page. Everything else is shared, which is why this is one built page with a
toggle rather than two designs to maintain.

The toggle follows the system preference until someone overrides it; the
choice then persists in `localStorage`. An inline script in `src/layouts/
Base.astro` resolves the mode before first paint so the page never flashes.

## Changing the name

The name is written down in three places, and only three:

| Where | What |
| --- | --- |
| `src/lib/site.ts` | `SITE.name` — the wordmark, the tab, the feed, the footer |
| `public/favicon.svg` | the glyph and its `aria-label` |
| `package.json` | `name` — cosmetic, but it should agree |

Everything else reads `SITE.name`. The wordmark — the name plus its accent dot
— is a single component (`src/components/Wordmark.astro`) used by both the nav
and the footer, so the mark only has to be drawn once.

## Deploying

Live at **https://elliesbellie.com**. Pushing to `main` builds and publishes.

One-time setup, in the repository's **Settings → Pages**:

1. **Build and deployment → Source: GitHub Actions.**
2. **Custom domain:** `elliesbellie.com`, then tick **Enforce HTTPS** once
   GitHub has issued the certificate.

DNS, at the registrar:

| Type  | Name  | Value |
| ----- | ----- | ----- |
| A     | `@`   | `185.199.108.153` |
| A     | `@`   | `185.199.109.153` |
| A     | `@`   | `185.199.110.153` |
| A     | `@`   | `185.199.111.153` |
| CNAME | `www` | `<github-username>.github.io` |

The domain is set in `astro.config.mjs` (`site`). Every internal link goes
through `url()` in `src/lib/site.ts`, so moving the site to another address
means changing that one line (plus a `base` if it moves under a path).

## Layout

```
src/
  components/     Wordmark, Nav (+ theme toggle), DrawnHeadline, Compare,
                  Table, EntryCard, Frame, Layers, Links, Scribble,
                  PencilTrail, Footer
  content/log/    the entries — one Markdown file each
  data/           the five categories, in page order
  layouts/        Base: head, fonts, theme script, nav + footer
  lib/            entry queries, date formatting, base-aware url(), the
                  pen circle, the 3D view (three.js, loaded only where used)
  pages/          / · /log/ · /log/[slug]/ · /c/[category]/ · /about/ · /rss.xml ·
                  /sitemap.xml
  styles/         global.css (both palettes), fonts.css + the woff2 files
```

### Notes

- **Every print lies the same way everywhere.** A card's tilt, its tape's
  tilt and how far it slid from its place are all worked out from the
  entry's id (`tilt()` in `src/lib/entries.ts`), so an entry is turned the
  same on the homepage, its category page and the log, and in every build.
- **Moving things works for mouse and pen only.** On a touchscreen a drag is
  a scroll, so the cards stay put and the pencil trail is off; the slider
  still works by finger, and the filters and "tidy up" are ordinary buttons.
- **Fonts are self-hosted** (`src/styles/fonts/`): Instrument Sans, Instrument
  Serif, JetBrains Mono and Caveat (the handwriting), latin + latin-ext only,
  ~235 KB total. No font-CDN request when the page loads and no network call
  during the build, so a deploy cannot fail because Google Fonts had a bad
  afternoon. All four are SIL OFL 1.1 — see `src/styles/fonts/OFL.txt`.
- **Everything works without JavaScript.** The script draws the headline
  in, drops the cards onto the table, and adds the dragging, filters,
  slider handle and pencil trail. Without it the headline, the cards and both
  stages are simply there; the inline pre-paint script hides the things that
  draw themselves in only when it knows a script will draw them, and each has
  a failsafe that shows it anyway after a moment. With reduced motion set,
  nothing moves and the trail is off.
