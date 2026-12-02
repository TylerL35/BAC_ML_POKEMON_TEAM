// Everything the UI derives from a result document lives here, so the screens stay simple.
// Field meanings follow fixtures/grader/CONTRACT.md (result schema 1.1).
import { type AttentionEntry, type JobResult, type JobStep, type Photo, type PriceAnswer, type RegionName, STEPS } from "../api/types";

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
  const price = priceAnswer(doc);
  return [
    { grade: 10, p: g?.p10 ?? null, price: price?.price_psa10 ?? null },
    { grade: 9, p: g?.p9 ?? null, price: price?.price_psa9 ?? null },
    { grade: 8, p: g?.p8 ?? null, price: price?.price_psa8 ?? null },
  ];
}

/**
 * The model's grade. GraderNet decides in grade.grade (its score is null); a job from the old
 * grader has grade.grade null and a regression score instead. Null whenever it can't tell.
 */
export function likelyGrade(doc: JobResult): number | null {
  const g = doc.grade;
  if (!g?.can_tell) return null;
  if (g.grade != null) return g.grade;
  return g.model_kind === "gbm" && g.score != null ? Math.round(g.score) : null;
}

/** The four ways `price` can come back, so the page can say which one happened. */
export type PriceState =
  | { kind: "priced"; price: PriceAnswer; ev: number }
  | { kind: "no_data"; price: PriceAnswer; reason: string | null }
  | { kind: "error"; error: string }
  | { kind: "none" };

export function priceState(doc: JobResult): PriceState {
  const p = doc.price;
  if (p == null) return { kind: "none" };
  if ("error" in p && typeof p.error === "string") return { kind: "error", error: p.error };
  const price = p as PriceAnswer;
  const ev = price.expected_value;
  // A missing or null expected_value means the pricing package doesn't know it: never shown as $0
  // and never recomputed here, since the grader passes the pricing answer through unrepaired.
  if (typeof ev === "number" && Number.isFinite(ev)) return { kind: "priced", price, ev };
  return { kind: "no_data", price, reason: typeof price.reason === "string" ? price.reason : null };
}

export function priceAnswer(doc: JobResult): PriceAnswer | null {
  const s = priceState(doc);
  return s.kind === "priced" || s.kind === "no_data" ? s.price : null;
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

/** grade.attention, heaviest first, with unusable entries dropped. */
export function attentionList(doc: JobResult): AttentionEntry[] {
  const list = doc.grade?.attention ?? [];
  return list
    .filter((e) => Number.isFinite(e.weight) && e.weight > 0 && REGION_LABEL[e.region])
    .sort((a, b) => b.weight - a.weight);
}

/** Attention weight per region on one photo (for the heatmap and the close-up tiles), or null if none. */
export function attentionOn(doc: JobResult, photoIndex: number): Map<RegionName, number> | null {
  const out = new Map<RegionName, number>();
  for (const e of attentionList(doc)) {
    if (e.photo_index === photoIndex) out.set(e.region, (out.get(e.region) ?? 0) + e.weight);
  }
  return out.size ? out : null;
}

/** The single region that weighed most on the grade, on any photo. */
export const topAttention = (doc: JobResult): AttentionEntry | null => attentionList(doc)[0] ?? null;

/** "front top-left corner", "back surface", or just "top-left corner" when the side is unknown. */
export function attentionLabel(e: Pick<AttentionEntry, "side" | "region">): string {
  const region = REGION_LABEL[e.region].toLowerCase();
  return e.side === "unknown" ? region : `${e.side} ${region}`;
}

/** The grader's own overlay picture and which photo it belongs to (from the p<N>_ prefix). */
export function attentionImage(doc: JobResult): { name: string; photoIndex: number | null } | null {
  const name = doc.grade?.attention_image;
  if (!name) return null;
  const m = /^p(\d+)_/.exec(name);
  return { name, photoIndex: m ? Number(m[1]) : null };
}
