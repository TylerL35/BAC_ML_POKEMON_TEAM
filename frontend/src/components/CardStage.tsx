import { useState } from "react";
import { fileUrl } from "../api/client";
import type { JobResult, RegionName } from "../api/types";
import { pct } from "../lib/format";
import { attention, frontPhoto, likelyGrade, reached, REGION_LABEL, topAttention } from "../lib/read";

// Everything on the card is drawn in millimetres: a standard card is 63 x 88 mm, which is also what the
// grader measures borders in, so centering lines and attention glows land where the grader looked.
const W = 63;
const H = 88;
const R = 3; // corner radius, mm

// Where each region's glow sits, from cardlab/regions.py: corners are 0.14*H squares centred on the corner,
// edges are 0.06*H bands centred on the edge, the surface is the central 60% x 60%.
const GLOW: Record<RegionName, { cx: number; cy: number; rx: number; ry: number }> = {
// Glows sit just inside the card so a corner isn't three-quarters clipped away.
  corner_tl: { cx: 6, cy: 6, rx: 11, ry: 11 },
  corner_tr: { cx: W - 6, cy: 6, rx: 11, ry: 11 },
  corner_bl: { cx: 6, cy: H - 6, rx: 11, ry: 11 },
  corner_br: { cx: W - 6, cy: H - 6, rx: 11, ry: 11 },
  edge_t: { cx: W / 2, cy: 2.5, rx: 22, ry: 5 },
  edge_b: { cx: W / 2, cy: H - 2.5, rx: 22, ry: 5 },
  edge_l: { cx: 2.5, cy: H / 2, rx: 5, ry: 30 },
  edge_r: { cx: W - 2.5, cy: H / 2, rx: 5, ry: 30 },
  surface_art: { cx: W / 2, cy: H / 2, rx: 18, ry: 25 },
};

interface Props {
  doc: JobResult | null;
  preview: string | null;
  referenceSrc: string | null;
  title: string;
  number: string | null;
}

export function CardStage({ doc, preview, referenceSrc, title, number }: Props) {
  const [showHeat, setShowHeat] = useState(true);
  const registered = reached(doc, "registered");
  const graded = doc?.job.status === "done" && !!doc.grade;
  const working = !doc || doc.job.status === "queued" || doc.job.status === "running";

  const front = doc ? frontPhoto(doc) : null;
  const canon = front?.photo.images.canon ?? null;
  const original = front?.photo.images.original ?? null;
  // Before the card is cut out, show the uploaded photo; afterwards, the flattened card.
  const src =
    registered && canon ? fileUrl(doc!.job.id, canon)
    : preview ?? (registered && original ? fileUrl(doc!.job.id, original) : null);
  const flattened = registered && !!canon;

  const borders = front?.photo.centering.borders_mm ?? null;
  const heat = graded && doc ? attention(doc) : null;
  const top = graded && doc ? topAttention(doc) : null;
  const max = heat ? Math.max(...heat.values()) : 0;
  const grade = graded && doc?.grade?.can_tell ? likelyGrade(doc) : null;

  return (
    <figure className={`slab ${working ? "is-working" : ""}`}>
      <div className="slab-label">
        <div className="slab-label-text">
          <span className="slab-title">{title}</span>
          <span className="slab-sub">{number ? `No. ${number} · ` : ""}Scarlet &amp; Violet</span>
        </div>
        <div className={`slab-grade ${grade ? "is-in" : ""}`}>
          <span>{graded ? (grade ? "Est." : "N/A") : "Grade"}</span>
          <b>{grade ?? (graded ? "?" : "—")}</b>
        </div>
      </div>

      <div className="slab-well">
        <div className={`card-frame ${flattened ? "is-flat" : "is-photo"}`}>
          {src ? (
            <img key={src} className="card-img" src={src} alt={flattened ? "the card, cut out and flattened" : "your photo"} />
          ) : referenceSrc ? (
            <img className="card-img is-ghost" src={referenceSrc} alt="" />
          ) : (
            <div className="card-blank" />
          )}

          {flattened && (
            <svg className="card-overlay" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden>
              <defs>
                <radialGradient id="glow">
                  <stop offset="0" stopColor="var(--heat)" stopOpacity="0.85" />
                  <stop offset="0.55" stopColor="var(--heat)" stopOpacity="0.35" />
                  <stop offset="1" stopColor="var(--heat)" stopOpacity="0" />
                </radialGradient>
                <clipPath id="card-clip">
                  <rect x="0" y="0" width={W} height={H} rx={R} />
                </clipPath>
              </defs>

              <rect className="outline-draw" x="0.4" y="0.4" width={W - 0.8} height={H - 0.8} rx={R} pathLength={100} />

              {borders && (
                <g className="centering-lines">
                  <line x1={borders[0]} y1="0" x2={borders[0]} y2={H} style={{ animationDelay: "0.1s" }} />
                  <line x1={W - borders[1]} y1="0" x2={W - borders[1]} y2={H} style={{ animationDelay: "0.2s" }} />
                  <line x1="0" y1={borders[2]} x2={W} y2={borders[2]} style={{ animationDelay: "0.3s" }} />
                  <line x1="0" y1={H - borders[3]} x2={W} y2={H - borders[3]} style={{ animationDelay: "0.4s" }} />
                </g>
              )}

              {heat && showHeat && (
                <g className="heat" clipPath="url(#card-clip)">
                  {[...heat].map(([name, share], i) => {
                    const g = GLOW[name];
                    return (
                      <ellipse key={name} cx={g.cx} cy={g.cy} rx={g.rx} ry={g.ry} fill="url(#glow)"
                        style={{ opacity: max > 0 ? share / max : 0, animationDelay: `${0.15 * i}s` }} />
                    );
                  })}
                </g>
              )}
            </svg>
          )}

          {working && <div className="scanline" aria-hidden />}
        </div>
      </div>

      <figcaption className="slab-caption">
        {top ? (
          <>
            <span>
              Model looked hardest at the <b>{REGION_LABEL[top.name].toLowerCase()}</b> ({pct(top.share)} of its attention)
            </span>
            <button className="link" onClick={() => setShowHeat((v) => !v)}>{showHeat ? "Hide" : "Show"} heatmap</button>
          </>
        ) : flattened && borders ? (
          <span>Dashed lines mark the measured borders</span>
        ) : working ? (
          <span>{registered ? "Measuring…" : "Finding the card in the photo…"}</span>
        ) : null}
      </figcaption>
    </figure>
  );
}
