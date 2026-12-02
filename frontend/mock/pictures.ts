// Dev-only pictures for the mock API: every file a job "wrote" (original photo, outline, flattened card,
// centering, attention overlay and the nine close-ups) is drawn from the card's real picture, so the
// mock shows the card the user picked instead of grey boxes. The real grader cuts these from the user's
// photo; the close-ups here use the same geometry as the grader's cardlab/regions.py.
//
// Card pictures come from TCGdex or pokemontcg.io (public, no key) on first use and are cached in
// fixtures/files/.cards/ (git-ignored), so the mock keeps working offline afterwards. Without a picture
// it falls back to a neutral drawn card.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { publicImageUrls } from "../src/lib/roster.ts";
import type { JobResult, RegionName } from "../src/api/types.ts";

const CACHE = join(import.meta.dirname, "..", "fixtures", "files", ".cards");

// The card is drawn at 10 px per mm: 63 x 88 mm -> 630 x 880 px, 3 mm corner radius.
const W = 630;
const H = 880;
const R = 30;
const ACCENT = "#EE1515";
const TABLE = "#d6d6d6";

const pending = new Map<string, Promise<Buffer | null>>();

/** The image type of `bytes`, from its first bytes (the cache keeps whatever the host sent). */
export const imageType = (bytes: Buffer) =>
  bytes.subarray(0, 4).toString("latin1") === "\x89PNG" ? "image/png" : bytes.subarray(0, 3).toString("latin1") === "\xff\xd8\xff" ? "image/jpeg" : "image/webp";

/** The card's picture bytes, from the disk cache or a public host. Null when none can be had. */
export function cardPicture(cardId: string): Promise<Buffer | null> {
  if (!/^[\w.-]+$/.test(cardId)) return Promise.resolve(null);
  const file = join(CACHE, `${cardId}.img`);
  if (existsSync(file)) return Promise.resolve(readFileSync(file));
  if (!pending.has(cardId)) {
    pending.set(
      cardId,
      (async () => {
        try {
          for (const url of publicImageUrls(cardId)) {
            try {
              const res = await fetch(url, { signal: AbortSignal.timeout(8000) });
              if (!res.ok || !(res.headers.get("content-type") ?? "").startsWith("image/")) continue;
              const bytes = Buffer.from(await res.arrayBuffer());
              mkdirSync(CACHE, { recursive: true });
              writeFileSync(file, bytes);
              return bytes;
            } catch {
              // try the next host
            }
          }
          return null; // offline or every host down: the caller draws a stand-in
        } finally {
          pending.delete(cardId);
        }
      })(),
    );
  }
  return pending.get(cardId)!;
}

// Close-up boxes in card pixels, from cardlab/regions.py: corners are 0.14*H squares centred on the
// corner, edges 0.06*H bands centred on the edge, the surface the central 60% x 60%.
const C = 0.14 * H;
const B = 0.06 * H;
export const REGION_BOX: Record<RegionName, [number, number, number, number]> = {
  corner_tl: [-C / 2, -C / 2, C, C],
  corner_tr: [W - C / 2, -C / 2, C, C],
  corner_bl: [-C / 2, H - C / 2, C, C],
  corner_br: [W - C / 2, H - C / 2, C, C],
  edge_t: [0, -B / 2, W, B],
  edge_b: [0, H - B / 2, W, B],
  edge_l: [-B / 2, 0, B, H],
  edge_r: [W - B / 2, 0, B, H],
  surface_art: [0.2 * W, 0.2 * H, 0.6 * W, 0.6 * H],
};

// Attention glow centres and radii in card pixels (same as the page's heatmap).
const GLOW: Record<RegionName, [number, number, number, number]> = {
  corner_tl: [60, 60, 110, 110],
  corner_tr: [W - 60, 60, 110, 110],
  corner_bl: [60, H - 60, 110, 110],
  corner_br: [W - 60, H - 60, 110, 110],
  edge_t: [W / 2, 25, 220, 50],
  edge_b: [W / 2, H - 25, 220, 50],
  edge_l: [25, H / 2, 50, 300],
  edge_r: [W - 25, H / 2, 50, 300],
  surface_art: [W / 2, H / 2, 180, 250],
};

const svg = (vb: [number, number, number, number], body: string) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb.map((v) => +v.toFixed(2)).join(" ")}" width="${Math.round(vb[2])}" height="${Math.round(vb[3])}">` +
  `<defs><clipPath id="card"><rect width="${W}" height="${H}" rx="${R}"/></clipPath></defs>${body}</svg>`;

/** The card face: the real picture clipped to the card outline, or a neutral stand-in. */
function face(picture: Buffer | null, label: string): string {
  if (picture) {
    return `<image href="data:${imageType(picture)};base64,${picture.toString("base64")}" width="${W}" height="${H}" preserveAspectRatio="none" clip-path="url(#card)"/>`;
  }
  return `<g clip-path="url(#card)"><rect width="${W}" height="${H}" fill="#d9dee2"/>` +
    `<rect x="30" y="30" width="${W - 60}" height="${H - 60}" rx="12" fill="#b9c1c7"/>` +
    `<rect x="64" y="120" width="${W - 128}" height="370" rx="4" fill="#cfd5da"/>` +
    `<text x="${W / 2}" y="640" font-family="Helvetica, Arial, sans-serif" font-size="34" text-anchor="middle" fill="#5c6670">${label}</text></g>`;
}

/** A photo of the card lying on a table, slightly turned, in a slab when the result says so. */
function photo(card: string, holder: string | null, outline: boolean): string {
  const slab = holder === "slab"
    ? `<rect x="-70" y="-230" width="${W + 140}" height="${H + 300}" rx="24" fill="#f4f6f7" fill-opacity="0.55" stroke="#ffffff" stroke-width="6"/>` +
      `<rect x="-40" y="-200" width="${W + 80}" height="150" rx="8" fill="#ffffff" fill-opacity="0.85"/>`
    : "";
  const line = outline ? `<rect width="${W}" height="${H}" rx="${R}" fill="none" stroke="#ff4d4d" stroke-width="9"/>` : "";
  return svg([-200, -300, W + 400, H + 460],
    `<rect x="-200" y="-300" width="${W + 400}" height="${H + 460}" fill="${TABLE}"/>` +
    `<g transform="rotate(-4 ${W / 2} ${H / 2})">${slab}${card}${line}</g>`);
}

/** Dashed lines where the grader measured the inner border, [left, right, top, bottom] in mm. */
function centeringLines(b: number[] | null): string {
  if (!b) return "";
  const [l, r, t, bt] = b.map((mm) => mm * 10);
  const st = `stroke="${ACCENT}" stroke-width="4" stroke-dasharray="14 10"`;
  return `<line x1="${l}" y1="0" x2="${l}" y2="${H}" ${st}/><line x1="${W - r}" y1="0" x2="${W - r}" y2="${H}" ${st}/>` +
    `<line x1="0" y1="${t}" x2="${W}" y2="${t}" ${st}/><line x1="0" y1="${H - bt}" x2="${W}" y2="${H - bt}" ${st}/>`;
}

function attentionGlows(doc: JobResult, photoIndex: number): string {
  const entries = (doc.grade?.attention ?? []).filter((e) => e.photo_index === photoIndex);
  if (!entries.length) return "";
  const max = Math.max(...entries.map((e) => e.weight));
  const glows = entries
    .map((e) => {
      const [cx, cy, rx, ry] = GLOW[e.region];
      return `<ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" fill="url(#glow)" opacity="${(e.weight / max).toFixed(3)}"/>`;
    })
    .join("");
  return `<defs><radialGradient id="glow"><stop offset="0" stop-color="${ACCENT}" stop-opacity="0.85"/>` +
    `<stop offset="0.6" stop-color="${ACCENT}" stop-opacity="0.3"/><stop offset="1" stop-color="${ACCENT}" stop-opacity="0"/></radialGradient></defs>` +
    `<rect width="${W}" height="${H}" rx="${R}" fill="#000" fill-opacity="0.35"/><g clip-path="url(#card)">${glows}</g>`;
}

/**
 * Draw one job file (p<i>_original.jpg, p<i>_region_corner_tl.jpg, ...) for `doc`. Returns null for a
 * name the grader wouldn't write. `picture` is the front of the card; backs get the neutral stand-in.
 */
export function drawJobFile(name: string, doc: JobResult | null, picture: Buffer | null): string | null {
  const m = /^p(\d+)_(\w+)\.jpg$/.exec(name);
  if (!m) return null;
  const index = Number(m[1]);
  const kind = m[2];
  const p = doc?.photos[index] ?? null;
  const back = p?.side === "back";
  const card = face(back ? null : picture, back ? "card back (mock)" : "mock card");

  if (kind.startsWith("region_")) {
    const region = kind.slice(7) as RegionName;
    const box = REGION_BOX[region];
    if (!box) return null;
    return svg(box, `<rect x="${box[0]}" y="${box[1]}" width="${box[2]}" height="${box[3]}" fill="${TABLE}"/>${card}`);
  }
  switch (kind) {
    case "original":
      return photo(card, p?.holder ?? null, false);
    case "outline":
      return photo(card, p?.holder ?? null, true);
    case "canon":
      return svg([0, 0, W, H], card);
    case "centering":
      return svg([0, 0, W, H], card + centeringLines(p?.centering.borders_mm ?? null));
    case "attention":
      return svg([0, 0, W, H], card + (doc ? attentionGlows(doc, index) : ""));
    default:
      return svg([0, 0, W, H], card);
  }
}

/** The reference picture for a card id, as the grader's /v1/cards/{id}/reference would serve it. */
export const drawReference = (picture: Buffer | null) => svg([0, 0, W, H], face(picture, "mock card"));
