import { useEffect, useState } from "react";
import type { JobResult } from "../api/types";
import { longDate, money, pct } from "../lib/format";
import { likelyGrade, priceState, probRows, reasonText, type PriceState } from "../lib/read";

/** Counts up to `target` once, for the reveal. Jumps straight there when the user prefers less motion. */
function useCountUp(target: number | null, ms = 900): number | null {
  const [value, setValue] = useState<number | null>(null);
  useEffect(() => {
    if (target == null) return setValue(null);
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return setValue(target);
    let raf = 0;
    const t0 = performance.now();
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / ms);
      setValue(target * (1 - Math.pow(1 - k, 3)));
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return value;
}

export function ValuePanel({ doc }: { doc: JobResult | null }) {
  const grade = doc?.grade ?? null;
  const price: PriceState = doc && grade?.can_tell ? priceState(doc) : { kind: "none" };
  const ev = price.kind === "priced" ? price.ev : null;
  const shown = useCountUp(ev);

  if (!doc || !grade) return null;
  const acc = grade.model_accuracy;
  const currency = price.kind === "priced" || price.kind === "no_data" ? price.price.currency : null;
  const asOf = price.kind === "priced" || price.kind === "no_data" ? longDate(price.price.as_of) : null;

  if (!grade.can_tell) {
    return (
      <section className="value value-cant">
        <h2 className="value-cant-title">Can't tell from these photos</h2>
        <p>{explainCantTell(grade.reason)}</p>
        <Warnings items={doc.warnings.filter((w) => w !== grade.reason && !grade.reason?.endsWith(w))} />
        <Honesty model={grade.model} exact={acc.exact} balanced={acc.balanced} />
      </section>
    );
  }

  const rows = probRows(doc);
  const likely = likelyGrade(doc);

  return (
    <section className="value">
      <p className="value-label">Expected value if graded</p>
      {ev != null ? (
        <p className="value-figure">{money(shown ?? ev, currency)}</p>
      ) : (
        <p className="value-figure is-missing">{price.kind === "error" ? "Price unavailable" : "No price"}</p>
      )}
      <p className="value-note">{priceNote(price)}</p>

      <table className="odds">
        <caption className="sr-only">Chance of each PSA grade and its price</caption>
        <thead>
          <tr>
            <th scope="col">Grade</th>
            <th scope="col">Chance</th>
            <th scope="col" className="num">Price</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.grade} className={r.grade === likely ? "is-likely" : ""}>
              <th scope="row">
                PSA {r.grade}
                {r.grade === 8 && <small> or lower</small>}
              </th>
              <td>
                <div className="odds-cell">
                  <div className="odds-bar">
                    <span style={{ width: `${(r.p ?? 0) * 100}%` }} />
                  </div>
                  <span className="odds-pct mono">{pct(r.p)}</span>
                </div>
              </td>
              <td className="num mono">{money(r.price, currency)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {likely != null && (
        <p className="value-meta">
          Model's grade <b>PSA {likely}</b>
          {grade.model_kind === "gbm" && grade.score != null && grade.interval &&
            ` · score ${grade.score.toFixed(1)} (range ${grade.interval[0].toFixed(1)}–${grade.interval[1].toFixed(1)})`}
          {asOf && ` · prices as of ${asOf}`}
        </p>
      )}
      <Honesty model={grade.model} exact={acc.exact} balanced={acc.balanced} />
      <Warnings items={doc.warnings} />
    </section>
  );
}

function priceNote(price: PriceState): string {
  switch (price.kind) {
    case "priced":
      return "Each grade's price, weighted by how likely that grade is.";
    case "no_data":
      return `The pricing model has no price for this card${price.reason ? `: ${price.reason}` : ""}. The grade odds below still stand.`;
    case "error":
      return `The pricing step failed on the grader (${price.error}). The grade odds below still stand.`;
    case "none":
      return "No price came back: pricing isn't connected to the grader. The grade odds are below.";
  }
}

function Warnings({ items }: { items: string[] }) {
  if (items.length === 0) return null;
  return (
    <ul className="warnings">
      {items.map((w) => (
        <li key={w}>{w}</li>
      ))}
    </ul>
  );
}

function Honesty({ model, exact, balanced }: { model: string; exact: number | null; balanced: number | null }) {
  return (
    <aside className="honesty">
      <b>Experimental.</b> On cards it never saw in training, this model ({model}) picks the exact grade{" "}
      <span className="mono">{exact != null ? pct(exact) : "an unknown share"}</span> of the time
      {balanced != null && <> (<span className="mono">{pct(balanced)}</span> balanced across grades)</>}. Treat the
      grade as a rough guess, not an appraisal.
    </aside>
  );
}

function explainCantTell(reason: string | null): string {
  if (!reason) return "The photos didn't show enough of the card to estimate a grade.";
  if (reason.startsWith("lot listing")) return `This listing looks like a lot of several cards (${reason.replace(/^lot listing:\s*/, "")}). The grader needs one card.`;
  if (reason.startsWith("other set")) return `The listing names a different set (${reason.replace(/^other set:\s*/, "")}). The grader only knows Scarlet & Violet base.`;
  const [head, tail] = reason.split(/:\s*/, 2);
  const why = reasonText(tail ?? null);
  return `${head.charAt(0).toUpperCase()}${head.slice(1)}${why ? `: ${why}` : ""}. Try sharper, straight-on photos with the whole card in frame.`;
}
