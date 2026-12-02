import type { ApiErrorBody, CardEntry, Health, JobCreated, JobResult } from "./types";

// Paths are relative: the dev server proxies /v1 to the grading service (see vite.config.ts),
// so the page and the API share an origin and the browser never needs CORS.
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

const ERROR_TEXT: Record<string, string> = {
  missing_card_id: "Pick which card this is before grading.",
  no_photos: "Add at least one photo.",
  too_many_photos: "That's more than 12 photos. Remove a few and try again.",
  photo_too_large: "One of the photos is over 20 MB.",
  bad_image: "One of the files isn't a readable image.",
  unknown_card: "That card isn't one the grader knows. Pick it from the list.",
  ebay_keys_missing: "eBay links are off: the grading service has no eBay keys.",
  bad_url: "Use an eBay listing link like https://www.ebay.com/itm/123456789.",
  not_found: "Not found. The job may have expired (jobs are kept 7 days).",
};

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  constructor(code: string, status: number, detail?: string) {
    super(ERROR_TEXT[code] ?? detail ?? `Request failed (${code})`);
    this.code = code;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, init);
  } catch {
    throw new ApiError("offline", 0, "Can't reach the grading service. Is it running on port 8000?");
  }
  if (!res.ok) {
    let body: Partial<ApiErrorBody> = {};
    try {
      body = await res.json();
    } catch {
      /* not JSON: fall through to a generic message */
    }
    throw new ApiError(body.error ?? `http_${res.status}`, res.status, body.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/v1/health", { signal }),
  cards: (signal?: AbortSignal) => request<CardEntry[]>("/v1/cards", { signal }),
  job: (id: string, signal?: AbortSignal) => request<JobResult>(`/v1/jobs/${encodeURIComponent(id)}`, { signal }),

  submitPhotos(cardId: string, photos: File[]): Promise<JobCreated> {
    const form = new FormData();
    form.append("card_id", cardId);
    for (const photo of photos) form.append("photos", photo);
    return request<JobCreated>("/v1/jobs", { method: "POST", body: form });
  },

  submitEbay(url: string): Promise<JobCreated> {
    return request<JobCreated>("/v1/jobs", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ ebay_url: url }),
    });
  },
};

export const fileUrl = (jobId: string, name: string) =>
  `${BASE}/v1/jobs/${encodeURIComponent(jobId)}/files/${encodeURIComponent(name)}`;

export const referenceUrl = (cardId: string) => `${BASE}/v1/cards/${encodeURIComponent(cardId)}/reference`;

export const EBAY_URL = /^https:\/\/(www\.)?ebay\.com\/itm\/\d+/;
