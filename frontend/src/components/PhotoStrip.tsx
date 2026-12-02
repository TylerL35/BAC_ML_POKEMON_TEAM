import { fileUrl } from "../api/client";
import type { JobResult } from "../api/types";
import { pct, titleCase } from "../lib/format";
import { reasonText } from "../lib/read";

export function PhotoStrip({ doc }: { doc: JobResult }) {
  return (
    <section className="section">
      <header className="section-head">
        <h2>How each photo was read</h2>
        <p className="muted">Original, the outline the grader found, and the centering measurement.</p>
      </header>
      {doc.photos.map((p, i) => (
        <div className="photo-row" key={i}>
          <div className="photo-meta">
            <h3>
              Photo {i + 1} <span className="muted">{p.side === "unknown" ? "" : `· ${p.side}`}</span>
            </h3>
            {p.registered ? (
              <p className="small muted">
                Found {p.holder && p.holder !== "none" && p.holder !== "unknown" ? `in a ${p.holder}` : "the card"} · fit{" "}
                {pct(p.register_quality)}
              </p>
            ) : (
              <p className="small warn">Not used: {reasonText(p.reason)}</p>
            )}
            {p.centering.reason && p.registered && <p className="small muted">Centering: {reasonText(p.centering.reason)}</p>}
          </div>
          <div className="photo-pics">
            <Pic jobId={doc.job.id} name={p.images.original} caption="Original" />
            <Pic jobId={doc.job.id} name={p.images.outline} caption="Outline found" />
            <Pic jobId={doc.job.id} name={p.centering.overlay} caption={p.centering.psa_ratio_lr ? `Centering ${p.centering.psa_ratio_lr}${p.centering.psa_ratio_tb ? ` · ${p.centering.psa_ratio_tb}` : ""}` : "Centering"} />
          </div>
        </div>
      ))}
      <p className="small muted">{titleCase(doc.job.input.kind)} job · {doc.job.input.n_photos} photo{doc.job.input.n_photos === 1 ? "" : "s"}</p>
    </section>
  );
}

function Pic({ jobId, name, caption }: { jobId: string; name: string | null; caption: string }) {
  return (
    <figure className="pic">
      {name ? <img src={fileUrl(jobId, name)} alt={caption} loading="lazy" /> : <div className="pic-missing">not available</div>}
      <figcaption>{caption}</figcaption>
    </figure>
  );
}
