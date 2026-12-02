// Everything the UI derives from a result document lives here, so the screens stay simple
// and the guesses about not-yet-final fields (price, attention) sit in one place.
import { REGION_NAMES, type JobResult, type JobStep, type Photo, type Price, type RegionName, STEPS } from "../api/types";

export const REGION_LABEL: Record<RegionName, string> = {
  corner_tl: "Top-left corner",
  corner_tr: "Top-right corner",
  corner_bl: "Bottom-left corner",
  corner_br: "Bottom-right corner",
  edge_t: "Top edge",
  edge_l: "Left edge",
  edge_r: "Right edge",
  edge_b: "Bottom edge",
  surface_art: "Surface",
};

/** 3x3 layout that mirrors where each region sits on the card. */
export const REGION_GRID: RegionName[] = [
  "corner_tl", "edge_t", "corner_tr",
  "edge_l", "surface_art", "edge_r",
  "corner_bl", "edge_b", "corner_br",
];

// The pricing team names edges edge_top/edge_left/...; the grader uses edge_t/edge_l/...
const REGION_ALIAS: Record<string, RegionName> = {
  edge_top: "edge_t",
  edge_left: "edge_l",
  edge_right: "edge_r",
  edge_bottom: "edge_b",
};

export function toRegionName(key: string): RegionName | null {
  const bare = key.includes(".") ? key.slice(key.lastIndexOf(".") + 1) : key;
  if ((REGION_NAMES as readonly string[]).includes(bare)) return bare as RegionName;
  return REGION_ALIAS[bare] ?? null;
}

const STEP_LABEL: Record<JobStep, string> = {
  fetched: "Photos in",
  registered: "Card found",
  centering: "Centering",
  regions: "Close-ups",
  graded: "Graded",
};
export const stepLabel = (s: JobStep) => STEP_LABEL[s];

/** How many steps are complete (0-5). A done job counts every step. */
export function stepsDone(doc: JobResult | null): number {
  if (!doc) return 0;
  if (doc.job.status === "done") return STEPS.length;
  return doc.job.step ? STEPS.indexOf(doc.job.step) + 1 : 0;
}

export const totalSeconds = (doc: JobResult) => Object.values(doc.job.timings_s).reduce<number>((a, b) => a + (b ?? 0), 0);

export const reached = (doc: JobResult | null, step: JobStep) => stepsDone(doc) > STEPS.indexOf(step);

const FAIL_TEXT: Record<string, string> = {
  timeout: "It took longer than 10 minutes and was stopped.",
  interrupted: "The grading service restarted mid-job.",
  worker_crashed: "The grader crashed twice on this job.",
};
export function failText(reason: string | null): string {
  if (!reason) return "The job failed.";
  if (FAIL_TEXT[reason]) return FAIL_TEXT[reason];
  if (reason.startsWith("error: ")) return `The grader hit an error (${reason.slice(7)}).`;
  return reason;
}

const REASON_TEXT: Record<string, string> = {
  no_foreground: "no card found in the photo",
  multi_card: "more than one card in the photo",
  not_convex: "card outline unclear",
  cut_off: "card is cut off by the frame",
  angle: "photo is taken at too steep an angle",
  area: "card is too small or too large in frame",
  aspect: "shape doesn't look like a card",
  no_card_quad: "couldn't find the card inside the slab",
  holder_no_inner_quad: "couldn't find the card inside the holder",
  not_registered: "card outline not found",
  low_resolution: "photo resolution too low",
  no_reference: "no reference image for this side",
  low_alignment: "couldn't line the art up with the reference",
  implausible_shift: "measurement looked implausible",
  register: "card outline too uncertain here",
  resolution: "too few pixels",
  region_px: "close-up too small",
  blur: "too blurry",
};
export function reasonText(reason: string | null): string | null {
  if (!reason) return null;
  if (REASON_TEXT[reason]) return REASON_TEXT[reason];
  const glare = /^glare (\d+)%$/.exec(reason);
  if (glare) return `glare (${glare[1]}%)`;
  return reason.replace(/_/g, " ");
}

export interface ProbRow {
  grade: 8 | 9 | 10;
  p: number | null;
  price: number | null;
}

export function probRows(doc: JobResult): ProbRow[] {
  const g = doc.grade;
  const price = readPrice(doc);
  return [
    { grade: 10, p: g?.p10 ?? null, price: price?.price_psa10 ?? null },
    { grade: 9, p: g?.p9 ?? null, price: price?.price_psa9 ?? null },
    { grade: 8, p: g?.p8 ?? null, price: price?.price_psa8 ?? null },
  ];
}

/** Most likely PSA grade: the model's own pick when it sent one, else the probabilities or score. */
export function likelyGrade(doc: JobResult): number | null {
  const picked = doc.grade?.grade;
  if (typeof picked === "number") return picked;
  const rows = probRows(doc).filter((r) => r.p !== null) as { grade: number; p: number }[];
  if (rows.length) return rows.reduce((a, b) => (b.p > a.p ? b : a)).grade;
  return doc.grade?.score != null ? Math.round(doc.grade.score) : null;
}

/** The price block, or null when pricing wasn't run or failed (`{ error }`, schema 1.1). */
export function readPrice(doc: JobResult): Price | null {
  const price = doc.price;
  if (!price) return null;
  if (typeof (price as { error?: unknown }).error === "string") return null;
  return price as Price;
}

/** Why pricing failed, when the result carries `{ error }` instead of a price block (schema 1.1). */
export function priceError(doc: JobResult): string | null {
  const price = doc.price;
  if (!price) return null;
  const error = (price as { error?: unknown }).error;
  return typeof error === "string" ? error : null;
}

/** EV from the pricing function. If it only sent per-grade prices, compute the same sum it would. */
export function expectedValue(doc: JobResult): number | null {
  const price = readPrice(doc);
  if (price?.expected_value != null) return price.expected_value;
  const rows = probRows(doc);
  if (rows.every((r) => r.p != null && r.price != null)) {
    return rows.reduce((sum, r) => sum + (r.p as number) * (r.price as number), 0);
  }
  return null;
}

export function frontPhoto(doc: JobResult): { photo: Photo; index: number } | null {
  const order = [
    (p: Photo) => p.side === "front" && p.registered,
    (p: Photo) => p.registered,
    () => true,
  ];
  for (const test of order) {
    const index = doc.photos.findIndex(test);
    if (index >= 0) return { photo: doc.photos[index], index };
  }
  return null;
}

/**
 * Attention share per region (0-1, summing to at most 1), for the heatmap.
 * Reads grade.attention first: schema 1.1 lists per-photo items (summed by region, back side dropped),
 * older results map region keys ("corner_tl", "front.corner_tl", "edge_top"), then per-region
 * `attention` on the front photos. Returns null when the result has none.
 */
export function attention(doc: JobResult): Map<RegionName, number> | null {
  const out = new Map<RegionName, number>();
  const add = (key: string, v: number | null | undefined) => {
    const name = toRegionName(key);
    if (!name || v == null || !Number.isFinite(v)) return;
    if (key.startsWith("back.")) return; // the heatmap is drawn on the front
    out.set(name, (out.get(name) ?? 0) + v);
  };

  const g = doc.grade?.attention;
  if (Array.isArray(g)) {
    for (const item of g) {
      if (item.side === "back") continue; // the heatmap is drawn on the front
      add(item.region, item.weight);
    }
  } else if (g) {
    for (const [k, v] of Object.entries(g)) add(k, v ?? null);
  }

  if (!out.size) {
    for (const photo of doc.photos) {
      if (photo.side === "back") continue;
      for (const r of photo.regions) add(r.name, r.attention);
    }
  }
  return out.size ? out : null;
}

export function topAttention(doc: JobResult): { name: RegionName; share: number } | null {
  const map = attention(doc);
  if (!map) return null;
  let best: { name: RegionName; share: number } | null = null;
  for (const [name, share] of map) if (!best || share > best.share) best = { name, share };
  return best;
}
