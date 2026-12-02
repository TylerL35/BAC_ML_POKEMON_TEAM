import { referenceUrl } from "../api/client";
import type { CardEntry } from "../api/types";
import { useJob } from "../api/useJob";
import { seconds } from "../lib/format";
import { reached, totalSeconds } from "../lib/read";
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
}

export function JobView({ jobId, cards, previews, onNew }: Props) {
  const { doc, error } = useJob(jobId);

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

  const meta = [
    cardId,
    entry?.rarity ? sentence(entry.rarity) : null,
    doc?.job.status === "done" ? `graded in ${seconds(totalSeconds(doc))}` : null,
  ].filter(Boolean);

  return (
    <article className="result">
      {/* The card only stays pinned inside this top section, so it never slides over the details below. */}
      <div className="result-top">
        <div className="result-stage">
          <CardStage doc={doc} preview={previews[0] ?? null} referenceSrc={cardId ? referenceUrl(cardId) : null} />
        </div>

        <div className="result-readout">
          <header className="result-head">
            <h1 className="display">{unresolved ? "Card not identified" : name}</h1>
            {meta.length > 0 && !unresolved && <p className="meta">{meta.join(" · ")}</p>}
            {doc?.job.input.ebay_url && (
              <p className="meta">
                From <a href={doc.job.input.ebay_url} target="_blank" rel="noreferrer">this eBay listing</a>
              </p>
            )}
            {doc?.card?.warning && <p className="note-warn">{doc.card.warning}</p>}
            {doc?.example && <p className="note-warn">Example result from the grader's test files. The numbers are made up.</p>}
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
        <span className="meta">
          Job <span className="mono">{jobId}</span>
        </span>
      </footer>
    </article>
  );
}

const sentence = (s: string) => {
  const t = s.replace(/_/g, " ");
  return t.charAt(0).toUpperCase() + t.slice(1);
};
