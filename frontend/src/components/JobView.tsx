import { referenceUrl } from "../api/client";
import type { CardEntry } from "../api/types";
import { useJob } from "../api/useJob";
import { seconds, titleCase } from "../lib/format";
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
        <h1 className="display small">We couldn't open that job</h1>
        <p className="lede">{error.message}</p>
        <button className="primary" onClick={onNew}>Grade a card</button>
      </section>
    );
  }

  // The card is known from the picker before the server resolves it, so the title shows right away.
  const inputCardId = doc?.job.input.card_id ?? null;
  const cardId = doc?.card?.id ?? inputCardId;
  const entry = cards.find((c) => c.card_id === cardId);
  const name = doc?.card?.name ?? entry?.name ?? (doc?.job.input.kind === "ebay" ? "eBay listing" : "Your card");
  const number = doc?.card?.number ?? entry?.number;
  const unresolved = doc && reached(doc, "registered") && !doc.card;

  return (
    <article className="lot">
      <div className="lot-stage">
        <CardStage doc={doc} preview={previews[0] ?? null} referenceSrc={cardId ? referenceUrl(cardId) : null} title={name} number={number ?? null} />
      </div>

      <div className="lot-info">
        <p className="eyebrow">
          {cardId ? `Lot ${cardId}` : doc?.job.input.kind === "ebay" ? "eBay listing" : "Lot"}
          {entry?.rarity ? ` · ${titleCase(entry.rarity)}` : ""}
        </p>
        <h1 className="display">{unresolved ? "Card not identified" : name}</h1>
        {number && !unresolved && <p className="muted">Scarlet &amp; Violet · No. {number}</p>}
        {doc?.job.input.ebay_url && (
          <p className="muted small">
            From <a href={doc.job.input.ebay_url} target="_blank" rel="noreferrer">eBay listing</a>
          </p>
        )}
        {doc?.card?.warning && <p className="warn">{doc.card.warning}</p>}
        {doc?.job.status === "done" && <p className="muted small">Graded in {seconds(totalSeconds(doc))}</p>}

        <Progress doc={doc} error={error} />
        <ValuePanel doc={doc} />
      </div>

      {doc && reached(doc, "registered") && doc.photos.length > 0 && (
        <div className="lot-details">
          <CenteringPanel doc={doc} />
          <CloseUps doc={doc} />
          <PhotoStrip doc={doc} />
        </div>
      )}

      <div className="lot-actions">
        <button className="ghost" onClick={onNew}>Grade another card</button>
        <span className="muted small">
          Job <code>{jobId}</code>
        </span>
      </div>
    </article>
  );
}
