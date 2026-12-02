// Types for the cardlab grading service, HTTP API v1.
// Source of truth: docs/api/v1.md and docs/api/result-v1.schema.json on the grader branch.
// The result schema is 1.1: attention is a per-region list, grade carries the model's pick, and a
// failed pricing call is reported as `{ error }` rather than an absent price.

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
  /** Planned: the model's attention share on this region (0-1). Not in schema v1. */
  attention?: number | null;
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

/** One region the model looked at, on a particular photo (schema 1.1). */
export interface AttentionItem {
  photo_index: number;
  side: "front" | "back" | "unknown";
  region: RegionName;
  weight: number;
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
  /** The model's single pick; null when it can't tell (schema 1.1). */
  grade: 8 | 9 | 10 | null;
  /** Which model produced this grade (schema 1.1). */
  model_kind: "gradernet" | "gbm";
  /** Where the attention heatmap image lives; null when there is none (schema 1.1). */
  attention_image: string | null;
  /**
   * Attention share per region (schema 1.1): either the per-photo item list the service sends,
   * or the older map shape (keys like "front.corner_tl"). Null/absent when there is none.
   */
  attention?: AttentionItem[] | Partial<Record<string, number | null>> | null;
}

/** What the pricing function returns (team plan). Every field may be null when a card has no price. */
export interface Price {
  price_psa8: number | null;
  price_psa9: number | null;
  price_psa10: number | null;
  expected_value: number | null;
  currency: string | null;
  as_of: string | null;
  reason?: string | null;
  [extra: string]: unknown;
}

/** A failed pricing call: the service reports the error instead of a price block (schema 1.1). */
export type PriceError = { error: string } & Partial<Price>;

export interface JobResult {
  schema_version: string;
  job: Job;
  card: Card | null;
  photos: Photo[];
  centering: ListingCentering | null;
  grade: Grade | null;
  warnings: string[];
  /** The pricing function's output, or `{ error }` when pricing failed (schema 1.1). */
  price?: Price | PriceError | null;
}

export interface ApiErrorBody {
  error: string;
  detail?: string;
}
