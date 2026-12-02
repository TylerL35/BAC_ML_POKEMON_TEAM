---
# gstack: design-md-format=spec
name: Cardlab
description: An inspection bench for one card — white page, a dark well for the card, one process-cyan accent for everything the grader measured.
colors:
  page: "#FFFFFF"
  panel: "#F4F6F7"
  well: "#16191C"
  well-line: "#2A2F34"
  text: "#121619"
  text-muted: "#5C6670"
  rule: "#DADFE3"
  rule-strong: "#B9C1C7"
  accent: "#0090B8"
  accent-strong: "#00708F"
  on-accent: "#FFFFFF"
  accent-tint: "#E3F3F8"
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
    backgroundColor: "#005D77"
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
---

# Cardlab

## Overview

**Creative North Star:** an inspection bench. The card is the only colorful object on the screen; everything else is a measuring instrument pointed at it.
**Product context:** a demo web app that grades a Pokémon card from photos (Scarlet & Violet base, PSA 8/9/10), presented live to a student club on a projector. It talks to the grader's `/v1` API.
**Mode per surface:** submit screen — Operate; result screen — Experience then Read (the reveal, then the details).
**Memorable thing:** "It actually looked at my card." Every choice serves the measuring moment.
**Key characteristics:**
- White page, charcoal well, one cyan. Nothing decorative that isn't a measurement.
- Printer's crop marks and border rulers drawn on the card, because centering is literally a print-and-cut tolerance.
- Words in Archivo, small measured readings in JetBrains Mono.
- Ruled sections, not floating cards.

## Colors

**Strategy:** restrained. Neutrals plus one accent. Cyan means "the grader measured this": overlay lines, the heatmap, the progress mark, the likeliest grade's bar. `accent-strong` carries interaction (primary button, links, focus) because white text on `accent` fails contrast.
**Light or dark:** light page, because the room is unknown and a light page survives a lit room; the card sits in a dark well so the photo and the cyan lines read in a dimmed room too.
Status colors appear only on status: `success` for "within PSA 10 tolerance", `warning` for skipped regions and failed steps. No other hues anywhere.

## Typography

Archivo (Omnibus-Type, OFL 1.1, variable wdth 62–125, wght 100–900) for every word and the big dollar figure; headings use `font-stretch: 88%` for a tighter industrial setting. JetBrains Mono (OFL 1.1) for small readings: ratios, seconds, percentages, the price column, millimetres. Both are bundled through `@fontsource-variable/*`, so the page needs no network.
Labels are sentence case at 14 px in `text-muted`. Never letter-spaced all-caps, never a label above a heading. The dollar figure uses tabular digits so the count-up doesn't jitter.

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
- **Well:** charcoal panel holding the card, crop marks at the card corners, caption below in `text-muted`.
- **Odds table:** plain rows on 1 px rules; bar track `panel`, bar `rule-strong`, likeliest row bar `accent`.
- **Progress:** a vertical list; done = filled `text` square with check, current = `accent` square that pulses once per second, failed = `warning`.

## Do's and Don'ts

- Do keep cyan for measured things and interaction only.
- Do write labels as plain sentences ("Expected value if graded", "sv01-253 · Hyper rare").
- Do show every number the grader measured in mono, with units.
- Don't use cream, gold, serif type, gradients, glows, pill buttons, or shadowed cards.
- Don't put a small caps label above a heading, and don't use auction words ("Lot").

## Motion

- **Approach:** intentional.
- **Easing:** enter ease-out `cubic-bezier(0.2, 0.7, 0.2, 1)`; move ease-in-out.
- **Duration:** micro 100 ms, short 200 ms, medium 350 ms, long 600 ms.
- **The one authored moment:** when the card is found, crop marks snap in to its corners, then the border rulers draw in one by one, then (on grade) the heatmap develops and the value counts up. Everything else is a plain fade. `prefers-reduced-motion` turns all of it off.

## Decisions Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-12-01 | Replaced "collector premium" (cream, oxblood, gold, Fraunces) with "inspection bench" | User found cream/red/gold, the serif, tracked caps labels and catalog copy read as AI-made. Memorable thing: "it actually looked at my card". Created by /design-consultation from user interview + design knowledge (PSA and Card Ladder blocked automated browsing). |
| 2026-12-01 | Process cyan accent, Archivo + JetBrains Mono, money in bold Archivo, white page + dark card well | User choices in the drill-down. Room lighting unknown, so light page with a dark well. |
