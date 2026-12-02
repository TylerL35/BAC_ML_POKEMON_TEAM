---
# gstack: design-md-format=spec
name: Cardlab
description: An inspection bench for one card in Poké Ball colors — a red homepage, then a white page, a near-black well for the card, and one red accent for everything the grader measured.
colors:
  page: "#FFFFFF"
  panel: "#F0F0F0"
  well: "#222224"
  well-line: "#333336"
  text: "#222224"
  text-muted: "#5E5E62"
  rule: "#E0E0E0"
  rule-strong: "#BDBDBD"
  red: "#EE1515"
  accent: "#EE1515"
  accent-strong: "#CC0000"
  on-accent: "#FFFFFF"
  accent-tint: "#FDE8E8"
  success: "#1D7A4B"
  warning: "#A85A00"
  warning-tint: "#FBF1E4"
typography:
  display:
    fontFamily: Archivo Variable
    fontWeight: 700
    fontSize: clamp(2.25rem, 3.6vw, 3.25rem)
    letterSpacing: -0.01em
  figure:
    fontFamily: Archivo Variable
    fontWeight: 700
    fontSize: clamp(3.5rem, 6vw, 5rem)
    fontFeature: tnum
  heading:
    fontFamily: Archivo Variable
    fontWeight: 650
    fontSize: 1.375rem
  body:
    fontFamily: Archivo Variable
    fontSize: 1rem
    lineHeight: 1.5
  label:
    fontFamily: Archivo Variable
    fontWeight: 500
    fontSize: 0.875rem
  mono:
    fontFamily: JetBrains Mono Variable
    fontSize: 0.875rem
    fontFeature: tnum
rounded:
  sm: 2px
  md: 4px
  card: 4.8% / 3.4%
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  2xl: 48px
components:
  button-primary:
    backgroundColor: "{colors.accent-strong}"
    textColor: "{colors.on-accent}"
    rounded: "{rounded.md}"
  button-primary-hover:
    backgroundColor: "#A30000"
  button-secondary:
    textColor: "{colors.text}"
    borderColor: "{colors.rule-strong}"
    rounded: "{rounded.md}"
  input:
    borderColor: "{colors.rule-strong}"
    rounded: "{rounded.md}"
  well:
    backgroundColor: "{colors.well}"
    rounded: "{rounded.sm}"
  home-button:
    backgroundColor: "#FFFFFF"
    textColor: "{colors.accent-strong}"
    rounded: "{rounded.md}"
---

# Cardlab

## Overview

**Creative North Star:** an inspection bench. The card is the only colorful object on the screen; everything else is a measuring instrument pointed at it.
**Product context:** a demo web app that grades a Pokémon card from photos (Scarlet & Violet base, PSA 8/9/10), presented live to a student club on a projector. It talks to the grader's `/v1` API.
**Mode per surface:** submit screen — Operate; result screen — Experience then Read (the reveal, then the details).
**Memorable thing:** "It actually looked at my card." Every choice serves the measuring moment.
**Key characteristics:**
- A red homepage (title + one button); then a white page, a near-black well, one red. Nothing decorative that isn't a measurement.
- Printer's crop marks and border rulers drawn on the card, because centering is literally a print-and-cut tolerance.
- Words in Archivo, small measured readings in JetBrains Mono.
- Ruled sections, not floating cards.

## Colors

**Strategy:** Poké Ball colors (red, white, near-black), bold on the homepage, calm on the grader. The homepage is solid `red` with white type. On the grader and result pages red is the single accent: it means "the grader measured this" (overlay lines, the heatmap, the progress mark, the likeliest grade's bar). `accent-strong` (#CC0000) carries interaction and any small red text (primary button, links, focus), because #EE1515 behind small white text, or as small text on white, is 4.0:1 and misses the 4.5:1 check. Greys are neutral, not blue.
**Light or dark:** light page, because the room is unknown and a light page survives a lit room; the card sits in a dark well so the photo and the red lines read in a dimmed room too. The homepage is the one bold surface.
Status colors appear only on status: `success` for "within PSA 10 tolerance", `warning` for skipped regions and failed steps. No other hues anywhere.

## Typography

Archivo (Omnibus-Type, OFL 1.1, variable wdth 62–125, wght 100–900) for every word and the big dollar figure; headings use `font-stretch: 88%` for a tighter industrial setting. JetBrains Mono (OFL 1.1) for small readings: ratios, seconds, percentages, the price column, millimetres. Both are bundled through `@fontsource-variable/*`, so the page needs no network.
Labels are sentence case at 14 px in `text-muted`; grader step labels are mono 13 px with a red step number. Uppercase only inside the slab label (condensed, barely tracked); nowhere else, and never a small caps label above a heading. The dollar figure uses tabular digits so the count-up doesn't jitter.

## Layout

Max width 1280 px, 32 px gutters (16 px under 560 px). Result screen: card well left (5fr), readout right (6fr), well sticky. Details (centering, close-ups, photos) run full width below, separated by 1 px `rule` lines and 48 px of space. Below 900 px everything stacks.

## Elevation & Depth

None. Depth comes from the dark well against the white page. No shadows on panels, no glows. The flattened card inside the well may carry a small offset shadow (0 8px 20px -10px black) because it's a physical object.

## Shapes

Controls 4 px. The well 2 px. The card keeps its real 3 mm corner (4.8% / 3.4%). No pills.

## Components

- **Primary button:** solid `accent-strong`, white text, 4 px. Hover darker; focus-visible 2 px `accent-strong` outline offset 2 px; disabled `rule-strong` background.
- **Secondary button:** transparent, 1 px `rule-strong` border, text color.
- **Input:** 1 px `rule-strong`, 4 px; focus border `accent-strong` plus a 3 px `accent-tint` ring.
- **Tabs:** text buttons with a 2 px underline in `text` for the active one.
- **Well:** near-black panel holding the card, crop marks at the card corners, caption below in `text-muted`, and a Card · Heatmap · Grader's overlay switch.
- **Slab label:** the one distinctive element, borrowed from a graded-card slab's label strip (look only: no grading company name or logo). 3 px `red` frame, white fill, Archivo at 75% width, uppercase: set line ("2023 Scarlet & Violet #253"), card name large, rarity; right side the grade in `accent-strong` ("Pending" on the grader, "PSA 9 est." on the result) and "Cert #" with the job ID in mono. It fills in live on the grader as a card is picked and heads the result page. **The only uppercase on the site.**
- **Photo slots:** two card-shaped drop targets (63:88, the real card ratio, card-radius corners), Front and Back (optional), each with a faint inner card outline; a filled slot shows the photo on the well color. "+ Add more photos" takes the rest (12 in all). A multi-file drop fills front, then back, then extras.
- **Step labels:** "01 Photos, front then back", "02 Which card is it?", "03 Grade": JetBrains Mono 13 px, sentence case, the number bold in `accent-strong`.
- **Grader layout:** photo slots left (sticky, where the card sits on the result page too), slab label + picker + full-width grade button right; tight gaps (8 to 22 px). "Reopen a result by cert #" folds into one mono link.
- **Homepage:** full-window `red`, the title "Cardlab" in white (Archivo 700, 88% width, very large), one white button "Grade my card" with `accent-strong` text. Nothing else: no footer, no link back from the grader (the browser's back button returns home).
- **Odds table:** plain rows on 1 px rules; bar track `panel`, bar `rule-strong`, likeliest row bar `accent`.
- **Progress:** a vertical list; done = filled `text` square with check, current = `accent` square that pulses once per second, failed = `warning`.

## Do's and Don'ts

- Do keep red for measured things and interaction only; use `accent-strong` for small red text.
- Don't use the Pokémon logo, the Poké Ball shape or anything that looks like official branding: only the colors.
- Do write labels as plain sentences ("Expected value if graded", "sv01-253 · Hyper rare").
- Do show every number the grader measured in mono, with units.
- Don't use cream, gold, serif type, gradients, glows, pill buttons, or shadowed cards.
- Don't put a small caps label above a heading, and don't use auction words ("Lot").

## Motion

- **Approach:** intentional.
- **Easing:** enter ease-out `cubic-bezier(0.2, 0.7, 0.2, 1)`; move ease-in-out.
- **Duration:** micro 100 ms, short 200 ms, medium 350 ms, long 600 ms.
- **Homepage:** the title's letters rise in one after another, then the button fades up. Clicking the button grows it (a white veil clipped from the button's box to the whole window, 560 ms) until it covers the screen; the grader is swapped in underneath and the veil fades (320 ms) while the grader rises in.
- **The one authored moment:** when the card is found, crop marks snap in to its corners, then the border rulers draw in one by one, then (on grade) the heatmap develops and the value counts up. Everything else is a plain fade. `prefers-reduced-motion` turns all of it off.

## Decisions Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-12-01 | Replaced "collector premium" (cream, oxblood, gold, Fraunces) with "inspection bench" | User found cream/red/gold, the serif, tracked caps labels and catalog copy read as AI-made. Memorable thing: "it actually looked at my card". Created by /design-consultation from user interview + design knowledge (PSA and Card Ladder blocked automated browsing). |
| 2026-12-01 | Process cyan accent, Archivo + JetBrains Mono, money in bold Archivo, white page + dark card well | User choices in the drill-down. Room lighting unknown, so light page with a dark well. |
| 2026-12-02 | Removed the site footer, the "Experimental" paragraph and the example-data note; accuracy kept as a short "right 43% of the time" beside the model's grade; slab grade shows a grey dash until there's a real grade (no "Pending"); "← Back" on Recent results | User asked to drop the small print. Tyler's plan wants accuracy next to the grade, so a few words of it stay. |
| 2026-12-02 | Price check under the expected value (buy range = EV − $25 grading, ±10% fair; "worth grading?" once pricing sends `price_raw`), a Recent results page (`?recent`, linked from the grader tab row and the result footer, with open by cert #, clear all, remove one), and photo problems at the top of results | From team feedback. The grader can't see an eBay asking price and the frontend may not call eBay, so the user chose a range instead of a typed or fetched price. Fee $25, band ±10%, recent-page contents: user choices. |
| 2026-12-02 | Grader redesign: slab label (grader + result, job ID as cert #), Front/Back card-shaped photo slots, mono numbered step labels, card left / controls right, tighter | From outside feedback the user brought ("nothing has character", "inputs don't fit the task", "too much air"). User chose: uppercase on the slab only (not site-wide uppercase mono labels, which they'd rejected Dec 1), live label on both pages, Front + Back slots, card-left layout. |
| 2026-12-02 | Poké Ball palette (red #EE1515, white, #222224) replaces cyan; red homepage with title "Cardlab" and a white "Grade my card" button that expands into the grader | User choices, asked one by one: Poké Ball colors; bold homepage, calm grader; title + button only; button-expands transition; measured things in red; deeper #CC0000 for small text; homepage on every visit to `/`; "Grade another card" goes straight to the grader; no home link. |
