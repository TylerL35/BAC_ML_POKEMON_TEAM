import { useState } from "react";
import { fileUrl } from "../api/client";
import type { JobResult, Region } from "../api/types";
import { pct } from "../lib/format";
import { attentionOn, REGION_GRID, REGION_LABEL, reasonText } from "../lib/read";

export function CloseUps({ doc }: { doc: JobResult }) {
  // Only photos where at least one close-up could be cut; an unregistered photo reports nine "not_registered" rows.
  const withRegions = doc.photos.map((p, i) => ({ p, i })).filter(({ p }) => p.regions.some((r) => r.image));
  const [pick, setPick] = useState(0);
  const current = withRegions[Math.min(pick, withRegions.length - 1)];
  const weights = current ? attentionOn(doc, current.i) : null;

  return (
    <section className="section">
      <header className="section-head">
        <h2>Close-ups</h2>
        <p className="muted">The nine spots a grader inspects, laid out where they sit on the card.</p>
        {withRegions.length > 1 && (
          <div className="seg">
            {withRegions.map(({ p, i }, k) => (
              <button key={i} className={k === pick ? "on" : ""} onClick={() => setPick(k)}>
                {p.side === "unknown" ? `Photo ${i + 1}` : `${p.side[0].toUpperCase()}${p.side.slice(1)}`}
              </button>
            ))}
          </div>
        )}
      </header>

      {!current ? (
        <p className="muted">
          {doc.job.status === "running" ? "Cutting out corners and edges…" : "No close-ups: the grader couldn't find a single card outline in these photos."}
        </p>
      ) : (
        <div className="regions">
          {REGION_GRID.map((name, k) => {
            const r = current.p.regions.find((x) => x.name === name);
            return r ? (
              <Tile key={`${current.i}-${name}`} jobId={doc.job.id} r={r} attention={weights?.get(name) ?? null} delay={k} />
            ) : (
              <div key={name} />
            );
          })}
        </div>
      )}
    </section>
  );
}

function Tile({ jobId, r, attention, delay }: { jobId: string; r: Region; attention: number | null; delay: number }) {
  return (
    <figure className={`tile tile-${r.name.split("_")[0]} ${r.gradable ? "" : "is-off"}`} style={{ animationDelay: `${delay * 70}ms` }}>
      {r.image ? <img src={fileUrl(jobId, r.image)} alt={REGION_LABEL[r.name]} loading="lazy" /> : <div className="tile-blank" />}
      <figcaption>
        <span className="tile-name">{REGION_LABEL[r.name]}</span>
        {r.gradable ? (
          <span className="tile-vals mono">
            {[r.whitening_frac != null && `whitening ${pct(r.whitening_frac, 1)}`, attention != null && `attention ${pct(attention)}`]
              .filter(Boolean)
              .join(" · ") || "measured"}
          </span>
        ) : (
          <span className="tile-vals warn">skipped: {reasonText(r.reason)}</span>
        )}
      </figcaption>
      {attention != null && (
        <span className="tile-att" aria-hidden>
          <span style={{ width: `${Math.min(1, attention * 3) * 100}%` }} />
        </span>
      )}
    </figure>
  );
}
