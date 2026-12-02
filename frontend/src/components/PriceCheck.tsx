import type { JobResult } from "../api/types";
import { money } from "../lib/format";
import { buyRange, FAIR_BAND, GRADING_FEE, gradingVerdict } from "../lib/verdict";

/**
 * What the card is worth paying for raw (expected graded value minus grading, +/-10%), and, once the
 * pricing model sends an ungraded price, whether grading it is worth it.
 */
export function PriceCheck({ doc }: { doc: JobResult }) {
  const range = buyRange(doc);
  if (!range) return null;
  const c = range.currency;
  const verdict = gradingVerdict(doc);
  const band = `±${Math.round(FAIR_BAND * 100)}%`;

  if (range.net <= 0) {
    return (
      <div className="buy">
        <p className="buy-title">Worth paying for it raw</p>
        <p className="buy-none">
          Grading costs {money(GRADING_FEE, c, true)}, more than the {money(range.ev, c)} this card is expected to be worth graded, so it
          isn't worth buying to grade.
        </p>
      </div>
    );
  }

  return (
    <div className="buy">
      <p className="buy-title">Worth paying for it raw</p>
      <div className="buy-scale" role="list">
        <div className="buy-cell is-good" role="listitem">
          <span>Good buy</span>
          <b className="mono">under {money(range.low, c, true)}</b>
        </div>
        <div className="buy-cell" role="listitem">
          <span>Fair</span>
          <b className="mono">{money(range.low, c, true)}–{money(range.high, c, true)}</b>
        </div>
        <div className="buy-cell is-over" role="listitem">
          <span>Overpriced</span>
          <b className="mono">above {money(range.high, c, true)}</b>
        </div>
      </div>
      <p className="buy-note">
        Expected graded value {money(range.ev, c)}, minus {money(GRADING_FEE, c, true)} grading, {band}. Compare a listing's asking price
        against it.
      </p>
      {verdict && (
        <p className={`grade-verdict is-${verdict.kind}`}>
          <b>{verdict.kind === "worth" ? "Worth grading." : verdict.kind === "not" ? "Not worth grading." : "About even."}</b>{" "}
          {verdict.kind === "worth"
            ? `Graded, it's worth ~${money(verdict.gain, c, true)} more than selling it raw at ${money(verdict.raw, c)}, after the fee.`
            : verdict.kind === "not"
              ? `After the fee you'd make ~${money(-verdict.gain, c, true)} less than selling it raw at ${money(verdict.raw, c)}.`
              : `After the fee, grading comes out within ${band} of selling it raw at ${money(verdict.raw, c)}.`}
        </p>
      )}
    </div>
  );
}
