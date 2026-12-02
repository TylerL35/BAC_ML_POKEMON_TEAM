// Types for the cardlab grading service, HTTP API v1, result schema 1.1.
// Source of truth: fixtures/grader/result-v1.schema.json and fixtures/grader/CONTRACT.md,
// copied verbatim from the grader branch (docs/api/). tests/schema.test.ts checks every fixture against it.

export type JobStatus = "queued" | "running" | "done" | "failed";
export type JobStep = "fetched" | "registered" | "centering" | "regions" | "graded";

export const STEPS: JobStep[] = ["fetched", "registered", "centering", "regions", "graded"];

export const REGION_NAMES = [
  "corner_tl",
  "corner_tr",
  "corner_bl",
  "corner_br",
  "edge_t",
  "edge_l",
  "edge_r",
  "edge_b",
  "surface_art",
] as const;
export type RegionName = (typeof REGION_NAMES)[number];

export interface Health {
  service: string;
  schema_version: string;
  bundle_id: string;
  model: string;
  ebay_input: boolean;
}

export interface CardEntry {
  card_id: string;
  number: string | null;
  name: string | null;
  rarity: string | null;
  reference_url: string;
}

export interface JobCreated {
  job_id: string;
  status_url: string;
}

export interface JobInput {
  kind: "photos" | "ebay";
  card_id: string | null;
  ebay_url: string | null;
  n_photos: number;
}

export interface Job {
  id: string;
  status: JobStatus;
  step: JobStep | null;
  reason: string | null;
  created: string;
  updated: string;
  attempts: number;
  timings_s: Partial<Record<JobStep, number>>;
  input: JobInput;
}

export interface Card {
  id: string;
  number: string | null;
  name: string | null;
  in_scope: boolean;
  title_other_set: boolean;
  warning: string | null;
  resolved_by: "card_id" | "title" | "none";
}

export interface PhotoImages {
  original: string | null;
  outline: string | null;
  canon: string | null;
}

export interface PhotoCentering {
  lr: number | null;
  tb: number | null;
  psa_ratio_lr: string | null;
  psa_ratio_tb: string | null;
  /** [left, right, top, bottom] border widths in mm. */
  borders_mm: [number, number, number, number] | null;
  confidence: number | null;
  method: string | null;
  reason: string | null;
  overlay: string | null;
}

export interface Region {
  name: RegionName;
  gradable: boolean;
  reason: string | null;
  image: string | null;
  whitening_frac: number | null;
  outline_dev_mm: number | null;
  sharpness: number | null;
  glare_frac: number | null;
  anomaly_border: number | null;
  anomaly_silhouette: number | null;
}

export interface Photo {
  side: "front" | "back" | "unknown";
  registered: boolean;
  register_method: string | null;
  holder: string | null;
  register_quality: number | null;
  reason: string | null;
  images: PhotoImages;
  centering: PhotoCentering;
  regions: Region[];
}

export interface SideCentering {
  lr: number;
  tb: number | null;
  psa_ratio_lr: string;
  psa_ratio_tb: string | null;
  confidence: number | null;
  photo: string | null;
}

export interface ListingCentering {
  front: SideCentering | null;
  back: SideCentering | null;
}

export interface Grade {
  score: number | null;
  interval: [number, number] | null;
  p8: number | null;
  p9: number | null;
  p10: number | null;
  can_tell: boolean;
  reason: string | null;
  experimental: true;
  model: string;
  model_accuracy: { balanced: number | null; exact: number | null };
  /** The decision argmax(p + beta): 8, 9, 10, or null when it can't tell (and for old gbm jobs). */
  grade: 8 | 9 | 10 | null;
  model_kind: "gradernet" | "gbm";
  /** Heaviest first, at most 12; [] for the old grader. */
  attention: AttentionEntry[];
  /** Overlay picture name, fetched from /v1/jobs/{id}/files/{name}. */
  attention_image: string | null;
}

export interface AttentionEntry {
  photo_index: number;
  side: "front" | "back" | "unknown";
  region: RegionName;
  weight: number;
}

/**
 * The pricing function's dict, copied verbatim by the grader. A null (or missing) price_psa* means
 * unknown, never free. Extra keys are allowed; the pricing team adds `reason` when a card has no price.
 */
export interface PriceAnswer {
  price_psa8: number | null;
  price_psa9: number | null;
  price_psa10: number | null;
  expected_value: number | null;
  currency: string | null;
  as_of: string | null;
  reason?: string | null;
  /** Requested from the pricing team: the card's ungraded (raw) price, for the "worth grading?" verdict. */
  price_raw?: number | null;
  [extra: string]: unknown;
}

/** The pricing call failed inside the grader: the exception type only, never its message. */
export interface PriceError {
  error: string;
}

export interface JobResult {
  schema_version: string;
  job: Job;
  card: Card | null;
  photos: Photo[];
  centering: ListingCentering | null;
  grade: Grade | null;
  /** null when nothing was priced or no pricing package is installed. */
  price: PriceAnswer | PriceError | null;
  warnings: string[];
  /** true in the grader's fixture files only; absent in real results. */
  example?: boolean;
}

export interface ApiErrorBody {
  error: string;
  detail?: string;
}
