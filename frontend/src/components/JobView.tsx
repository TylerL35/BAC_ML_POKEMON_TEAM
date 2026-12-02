import { useEffect } from "react";
import type { CardEntry } from "../api/types";
import { useJob } from "../api/useJob";
import { seconds } from "../lib/format";
import { likelyGrade, reached, reasonText, totalSeconds } from "../lib/read";
import { saveRecent, summarize } from "../lib/recent";
import { rarityLine, setLine, SlabLabel } from "./SlabLabel";
import { CardStage } from "./CardStage";
import { CenteringPanel } from "./CenteringPanel";
import { CloseUps } from "./CloseUps";
import { PhotoStrip } from "./PhotoStrip";
import { Progress } from "./Progress";
import { ValuePanel } from "./ValuePanel";

interface Props {
  jobId: string;
  cards: CardEntry[];
  previews: string[];
  onNew: () => void;
  onRecent: () => void;
}

export function JobView({ jobId, cards, previews, onNew, onRecent }: Props) {
  const { doc, error } = useJob(jobId);

  // Every job this browser opens goes into Recent results, updated as it finishes.
  useEffect(() => {
    if (!doc) return;
    const id = doc.card?.id ?? doc.job.input.card_id;
    // Saved under the ID this page was opened with, which is the one that reopens it.
    saveRecent({ ...summarize(doc, cards.find((c) => c.card_id === id)?.name ?? null), id: jobId });
  }, [doc, cards, jobId]);

  if (error && !doc) {
    return (
      <section className="notice">
        <h1 className="display">Couldn't open that job</h1>
        <p className="lede">{error.message}</p>
        <button className="primary" onClick={onNew}>Grade a card instead</button>
      </section>
    );
  }

  // The card is known from the picker before the server resolves it, so the title shows right away.
  const inputCardId = doc?.job.input.card_id ?? null;
  const cardId = doc?.card?.id ?? inputCardId;
  const entry = cards.find((c) => c.card_id === cardId);
  const name = doc?.card?.name ?? entry?.name ?? (doc?.job.input.kind === "ebay" ? "eBay listing" : "Your card");
  const unresolved = doc && reached(doc, "registered") && !doc.card;

  const status = doc?.job.status ?? "queued";
  const likely = doc ? likelyGrade(doc) : null;
  // The slab's grade box: the model's grade once done (marked as an estimate), otherwise the job's state.
  const slabGrade =
    status === "done" ? (likely != null ? <>PSA {likely} <small>est.</small></> : "No grade") : status === "failed" ? "Stopped" : "—";
  const meta = [doc?.job.status === "done" ? `Graded in ${seconds(totalSeconds(doc))}` : null].filter(Boolean);
  // Photos the grader couldn't use, said up front rather than only in the photo details further down.
  const unused = doc && reached(doc, "registered") ? doc.photos.map((p, i) => ({ p, i })).filter(({ p }) => !p.registered) : [];

  return (
    <article className="result">
      {/* The card only stays pinned inside this top section, so it never slides over the details below. */}
      <div className="result-top">
        <div className="result-stage">
          <CardStage doc={doc} preview={previews[0] ?? null} cardId={cardId} />
        </div>

        <div className="result-readout">
          <header className="result-head">
            <SlabLabel
              heading
              name={unresolved ? "Card not identified" : name}
              set={unresolved ? null : setLine(cardId, doc?.card?.number ?? entry?.number ?? null) ?? (doc?.job.input.kind === "ebay" ? "eBay listing" : null)}
              rarity={unresolved ? null : rarityLine(entry?.rarity)}
              grade={slabGrade}
              cert={jobId}
              muted={!!unresolved}
            />
            {meta.length > 0 && <p className="meta">{meta.join(" · ")}</p>}
            {doc?.job.input.ebay_url && (
              <p className="meta">
                From <a href={doc.job.input.ebay_url} target="_blank" rel="noreferrer">this eBay listing</a>
              </p>
            )}
            {doc?.card?.warning && <p className="note-warn">{doc.card.warning}</p>}
            {doc?.card && !doc.card.in_scope && (
              <p className="note-warn">This card isn't one the grader supports, so it can't grade it reliably.</p>
            )}
            {unused.length > 0 && (
              <ul className="photo-problems">
                {unused.map(({ p, i }) => (
                  <li key={i}>
                    Couldn't use photo {i + 1}
                    {p.side !== "unknown" ? ` (${p.side})` : ""}: {reasonText(p.reason) ?? "the card wasn't found"}.
                  </li>
                ))}
              </ul>
            )}
          </header>

          <Progress doc={doc} error={error} />
          <ValuePanel doc={doc} />
        </div>
      </div>

      {doc && reached(doc, "registered") && doc.photos.length > 0 && (
        <div className="result-details">
          <CenteringPanel doc={doc} />
          <CloseUps doc={doc} />
          <PhotoStrip doc={doc} />
        </div>
      )}

      <footer className="result-actions">
        <button className="secondary" onClick={onNew}>Grade another card</button>
        <button className="link" onClick={onRecent}>Recent results</button>
        <span className="meta">
          Cert # <span className="mono">{jobId}</span>
        </span>
      </footer>
    </article>
  );
}
