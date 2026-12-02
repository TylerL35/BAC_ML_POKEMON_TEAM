import type { ReactNode } from "react";

// The label strip of a graded-card slab: red border, condensed uppercase type, a cert number. It borrows
// the look only; there is no grading company's name or logo on it. The same label fills in on the grader
// (as a card is picked) and heads the result page (with the grade and the job ID as the cert number).

/** "2023 SCARLET & VIOLET #253" for the sets the demo knows; otherwise the card id. */
const SET_LINE: Record<string, string> = { sv01: "2023 Scarlet & Violet" };

export function setLine(cardId: string | null, number: string | null): string | null {
  if (!cardId) return null;
  const set = cardId.split("-")[0];
  const n = number ?? cardId.split("-")[1] ?? "";
  return SET_LINE[set] ? `${SET_LINE[set]} #${n}` : cardId;
}

export const rarityLine = (rarity: string | null | undefined) => (rarity ? rarity.replace(/_/g, " ") : null);

interface Props {
  /** Card name, rendered as the page heading when `heading` is set. */
  name: ReactNode;
  set: string | null;
  rarity: string | null;
  /** Right column, top: the grade ("PSA 9 est."), a final state ("No grade", "Stopped"), or a dash before grading. */
  grade: ReactNode;
  /** The job ID, shown as the cert number; null shows a dash. */
  cert: string | null;
  heading?: boolean;
  muted?: boolean;
}

export function SlabLabel({ name, set, rarity, grade, cert, heading = false, muted = false }: Props) {
  const Name = heading ? "h1" : "p";
  return (
    <div className={`slab ${muted ? "is-empty" : ""}`}>
      <div className="slab-left">
        <p className="slab-line">{set ?? "No card selected"}</p>
        <Name className="slab-name">{name}</Name>
        <p className="slab-line">{rarity ?? " "}</p>
      </div>
      <div className="slab-right">
        <p className={`slab-grade ${grade === "—" ? "is-blank" : ""}`}>{grade}</p>
        <p className="slab-cert">
          Cert # <span className="mono">{cert ?? "—"}</span>
        </p>
      </div>
    </div>
  );
}
