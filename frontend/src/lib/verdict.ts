// The price verdicts, worked out from the pricing answer alone (the grader can't see an eBay asking price).
//
// Buy-price range: what the card is worth paying for raw, if you mean to grade it. The centre is the
// expected graded value minus the grading fee; "fair" is that centre +/- 10%.
//
// Worth grading?: the same net value against the card's ungraded price, which the pricing function
// returns as `price_raw` (an extra key on its answer). Shown only once the pricing team sends it.
import type { JobResult } from "../api/types";
import { priceState } from "./read";

/** What grading one card costs, in the pricing currency (team decision, 2026-12-02). */
export const GRADING_FEE = 25;
/** Half-width of the "fair" band, as a share of the value it's compared to. */
export const FAIR_BAND = 0.1;

export interface BuyRange {
  /** Expected graded value. */
  ev: number;
  /** ev minus the grading fee: the fair price for the raw card. */
  net: number;
  /** Good buy below this. */
  low: number;
  /** Overpriced above this. */
  high: number;
  currency: string | null;
}

/** Null when there's no expected value. `net <= 0` means grading costs more than the card is worth graded. */
export function buyRange(doc: JobResult): BuyRange | null {
  if (!doc.grade?.can_tell) return null;
  const s = priceState(doc);
  if (s.kind !== "priced") return null;
  const net = s.ev - GRADING_FEE;
  return { ev: s.ev, net, low: net * (1 - FAIR_BAND), high: net * (1 + FAIR_BAND), currency: s.price.currency };
}

export type GradingVerdict =
  | { kind: "worth"; gain: number; raw: number }
  | { kind: "even"; gain: number; raw: number }
  | { kind: "not"; gain: number; raw: number };

/** Graded value minus the fee, against the ungraded price. Within +/-10% of the raw price is "about even". */
export function gradingVerdict(doc: JobResult): GradingVerdict | null {
  const range = buyRange(doc);
  const s = priceState(doc);
  if (!range || s.kind !== "priced") return null;
  const raw = s.price.price_raw;
  if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 0) return null;
  const gain = range.net - raw;
  const band = FAIR_BAND * raw;
  return { kind: gain > band ? "worth" : gain < -band ? "not" : "even", gain, raw };
}
