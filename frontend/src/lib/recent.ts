// Recent results, saved in this browser (localStorage) so a past job can be reopened without its ID.
// Only a short summary is kept; opening one reads the full result from the grader again (jobs live 7 days).
import type { JobResult } from "../api/types";
import { likelyGrade, priceState } from "./read";

const KEY = "cardlab.recent.v1";

export interface RecentJob {
  id: string;
  cardId: string | null;
  name: string;
  kind: "photos" | "ebay";
  status: JobResult["job"]["status"];
  /** The model's grade, or null (still grading, can't tell, failed). */
  grade: number | null;
  canTell: boolean | null;
  ev: number | null;
  currency: string | null;
  /** When this browser first saw the job, ms since epoch. */
  savedAt: number;
}

export function readRecent(): RecentJob[] {
  try {
    const list = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(list) ? list.filter((j) => j && typeof j.id === "string") : [];
  } catch {
    return []; // storage blocked or corrupted: behave as empty
  }
}

function write(list: RecentJob[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
    window.dispatchEvent(new Event("cardlab-recent"));
  } catch {
    // storage full or blocked: the list just isn't saved
  }
}

export function summarize(doc: JobResult, fallbackName: string | null): Omit<RecentJob, "savedAt"> {
  const price = priceState(doc);
  return {
    id: doc.job.id,
    cardId: doc.card?.id ?? doc.job.input.card_id,
    name: doc.card?.name ?? fallbackName ?? (doc.job.input.kind === "ebay" ? "eBay listing" : "Unknown card"),
    kind: doc.job.input.kind,
    status: doc.job.status,
    grade: likelyGrade(doc),
    canTell: doc.grade ? doc.grade.can_tell : null,
    ev: price.kind === "priced" ? price.ev : null,
    currency: price.kind === "priced" ? price.price.currency : null,
  };
}

/** Add a new job at the top, or update one in place (it keeps its spot and first-seen time). */
export function saveRecent(entry: Omit<RecentJob, "savedAt">) {
  const list = readRecent();
  const at = list.findIndex((j) => j.id === entry.id);
  if (at < 0) return write([{ ...entry, savedAt: Date.now() }, ...list]);
  const next = { ...entry, savedAt: list[at].savedAt };
  if (JSON.stringify(list[at]) === JSON.stringify(next)) return; // polling the same result: nothing to write
  write(list.map((j, i) => (i === at ? next : j)));
}

export const removeRecent = (id: string) => write(readRecent().filter((j) => j.id !== id));
export const clearRecent = () => write([]);

export function ago(ms: number, now = Date.now()): string {
  const s = Math.max(0, Math.round((now - ms) / 1000));
  if (s < 60) return "just now";
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  return `${d} day${d === 1 ? "" : "s"} ago`;
}
