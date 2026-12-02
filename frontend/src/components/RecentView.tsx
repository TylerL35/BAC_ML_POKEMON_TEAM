import { useEffect, useState } from "react";
import { money } from "../lib/format";
import { ago, clearRecent, readRecent, removeRecent, type RecentJob } from "../lib/recent";
import { CardImage } from "./CardImage";

/** Keeps a component in step with the saved list (this tab and others). */
export function useRecent(): RecentJob[] {
  const [list, setList] = useState(readRecent);
  useEffect(() => {
    const sync = () => setList(readRecent());
    window.addEventListener("cardlab-recent", sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener("cardlab-recent", sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  return list;
}

function gradeText(j: RecentJob): string {
  if (j.status === "failed") return "Stopped";
  if (j.status !== "done") return "Grading…";
  if (j.grade != null) return `PSA ${j.grade} est.`;
  return "Can't tell";
}

export function RecentView({ onOpen, onGrade, onBack }: { onOpen: (id: string) => void; onGrade: () => void; onBack: () => void }) {
  const list = useRecent();
  const [cert, setCert] = useState("");

  return (
    <section className="recent">
      <header className="recent-head">
        <button type="button" className="back-link" onClick={onBack}>← Back</button>
        <h1 className="display">Recent results</h1>
      </header>

      {list.length === 0 ? (
        <div className="recent-empty">
          <p>No results yet. Cards you grade show up here.</p>
          <button className="primary" onClick={onGrade}>Grade a card</button>
        </div>
      ) : (
        <>
          <ul className="recent-list">
            {list.map((j) => (
              <li key={j.id} className="recent-row">
                <button type="button" className="recent-open" onClick={() => onOpen(j.id)}>
                  {j.cardId ? <CardImage cardId={j.cardId} loading="lazy" /> : <span className="recent-noimg" aria-hidden />}
                  <span className="recent-name">
                    {j.name}
                    <span className="mono muted">Cert # {j.id}</span>
                  </span>
                  <span className={`recent-grade ${j.grade != null ? "is-graded" : ""}`}>{gradeText(j)}</span>
                  <span className="recent-ev mono">{j.ev != null ? money(j.ev, j.currency) : "—"}</span>
                  <span className="recent-when muted">{ago(j.savedAt)}</span>
                </button>
                <button type="button" className="recent-remove" aria-label={`Remove ${j.name} (${j.id})`} onClick={() => removeRecent(j.id)}>
                  ×
                </button>
              </li>
            ))}
          </ul>
          <button type="button" className="secondary" onClick={() => clearRecent()}>Clear all</button>
        </>
      )}

      <form className="recent-cert" onSubmit={(e) => { e.preventDefault(); if (cert.trim()) onOpen(cert.trim()); }}>
        <label htmlFor="cert-id" className="step-label">Open a result by cert #</label>
        <div className="open-job">
          <input id="cert-id" placeholder="cert # (job ID), from another computer" value={cert} onChange={(e) => setCert(e.target.value)} />
          <button className="secondary" type="submit" disabled={!cert.trim()}>Open</button>
        </div>
      </form>
    </section>
  );
}
