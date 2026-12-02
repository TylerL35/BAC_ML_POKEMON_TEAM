import { useState } from "react";
import { fileUrl } from "../api/client";
import type { JobResult, RegionName } from "../api/types";
import { pct } from "../lib/format";
import { CardImage } from "./CardImage";
import { attentionImage, attentionLabel, attentionOn, frontPhoto, reached, topAttention } from "../lib/read";

// Everything is drawn in millimetres: a card is 63 x 88 mm, which is what the grader measures borders in,
// so the border lines and attention glows land where the grader looked. The stage adds an 8 mm margin
// around the card for printer's crop marks and dimension labels.
const W = 63;
const H = 88;
const M = 8;
const R = 3; // card corner radius, mm

// Glow centres from cardlab/regions.py (corners are 0.14*H squares, edges 0.06*H bands, surface the middle 60%),
// pulled just inside the card so a corner glow isn't mostly clipped away.
const GLOW: Record<RegionName, { cx: number; cy: number; rx: number; ry: number }> = {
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

// Printer's crop marks: two short lines off each corner, outside the card.
const CROP: [number, number, number, number][] = [
  [-M + 1, 0, -2, 0], [0, -M + 1, 0, -2],
  [W + 2, 0, W + M - 1, 0], [W, -M + 1, W, -2],
  [-M + 1, H, -2, H], [0, H + 2, 0, H + M - 1],
  [W + 2, H, W + M - 1, H], [W, H + 2, W, H + M - 1],
];

const mm = (v: number) => v.toFixed(2);

interface Props {
  doc: JobResult | null;
  preview: string | null;
  /** The card being graded, for its picture while the photo isn't in yet. */
  cardId: string | null;
}

type HeatView = "drawn" | "grader" | "off";

export function CardStage({ doc, preview, cardId }: Props) {
  const [view, setView] = useState<HeatView>("drawn");
  const registered = reached(doc, "registered");
  const graded = doc?.job.status === "done" && !!doc.grade;
  const working = !doc || doc.job.status === "queued" || doc.job.status === "running";

  const front = doc ? frontPhoto(doc) : null;
  const canon = front?.photo.images.canon ?? null;
  const original = front?.photo.images.original ?? null;
  const flattened = registered && !!canon;
  // Before the card is cut out, show the uploaded photo; afterwards, the flattened card.
  const photoSrc = flattened ? fileUrl(doc!.job.id, canon!) : preview ?? (registered && original ? fileUrl(doc!.job.id, original) : null);

  const b = front?.photo.centering.borders_mm ?? null;
  const heat = graded && doc && front ? attentionOn(doc, front.index) : null;
  const top = graded && doc ? topAttention(doc) : null;
  const max = heat ? Math.max(...heat.values()) : 0;
  // The grader's own overlay picture, offered only when it belongs to the photo on stage.
  const overlay = graded && doc && front ? attentionImage(doc) : null;
  const ownOverlay = overlay && (overlay.photoIndex === null || overlay.photoIndex === front!.index) ? overlay.name : null;
  const showingGrader = view === "grader" && !!ownOverlay && flattened;
  const src = showingGrader ? fileUrl(doc!.job.id, ownOverlay!) : photoSrc;
  // The switch under the card: plain card, our drawn heatmap, or the grader's own overlay picture.
  const views: [HeatView, string][] = [
    ["off", "Card"],
    ...(heat ? [["drawn", "Heatmap"] as [HeatView, string]] : []),
    ...(ownOverlay && flattened ? [["grader", "Grader's overlay"] as [HeatView, string]] : []),
  ];
  const active: HeatView = views.some(([k]) => k === view) ? view : "off";

  return (
    <figure className={`well ${working ? "is-working" : ""} ${flattened ? "is-flat" : ""}`}>
      <div className="stage">
        <div className="stage-card">
          {src ? (
            <img key={src} className="stage-img" src={src} alt={showingGrader ? "The grader's attention overlay on the card" : flattened ? "The card, cut out of the photo and flattened" : "Your photo"} />
          ) : cardId ? (
            <CardImage className="stage-img is-ghost" cardId={cardId} />
          ) : null}
          {working && <div className="scanline" aria-hidden />}
        </div>

        <svg className="stage-overlay" viewBox={`${-M} ${-M} ${W + 2 * M} ${H + 2 * M}`} aria-hidden>
          <defs>
            <radialGradient id="glow">
              <stop offset="0" stopColor="var(--accent)" stopOpacity="0.75" />
              <stop offset="0.6" stopColor="var(--accent)" stopOpacity="0.28" />
              <stop offset="1" stopColor="var(--accent)" stopOpacity="0" />
            </radialGradient>
            <clipPath id="card-clip">
              <rect x="0" y="0" width={W} height={H} rx={R} />
            </clipPath>
          </defs>

          {flattened && (
            <>
              <g className="crop">
                {CROP.map(([x1, y1, x2, y2], i) => (
                  <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} style={{ animationDelay: `${Math.floor(i / 2) * 60}ms` }} />
                ))}
              </g>

              {b && (
                <g className="rulers">
                  <line className="r" x1={b[0]} y1="0" x2={b[0]} y2={H} style={{ animationDelay: "350ms" }} />
                  <line className="r" x1={W - b[1]} y1="0" x2={W - b[1]} y2={H} style={{ animationDelay: "450ms" }} />
                  <line className="r" x1="0" y1={b[2]} x2={W} y2={b[2]} style={{ animationDelay: "550ms" }} />
                  <line className="r" x1="0" y1={H - b[3]} x2={W} y2={H - b[3]} style={{ animationDelay: "650ms" }} />
                  <g className="dims" style={{ animationDelay: "750ms" }}>
                    {/* bottom margin, clear of the corner crop marks */}
                    <text x="5" y={H + 5.2}>L {mm(b[0])}</text>
                    <text x={W - 5} y={H + 5.2} textAnchor="end">R {mm(b[1])}</text>
                    {/* right margin, set vertically like a dimension on a drawing */}
                    <text transform={`translate(${W + 4.6} 14) rotate(90)`} textAnchor="middle">T {mm(b[2])}</text>
                    <text transform={`translate(${W + 4.6} ${H - 14}) rotate(90)`} textAnchor="middle">B {mm(b[3])}</text>
                  </g>
                </g>
              )}

              {heat && view === "drawn" && (
                <g className="heat" clipPath="url(#card-clip)">
                  {[...heat].map(([name, share], i) => {
                    const g = GLOW[name];
                    return (
                      <ellipse key={name} cx={g.cx} cy={g.cy} rx={g.rx} ry={g.ry} fill="url(#glow)"
                        style={{ opacity: max > 0 ? share / max : 0, animationDelay: `${120 * i}ms` }} />
                    );
                  })}
                </g>
              )}
            </>
          )}
        </svg>
      </div>

      <figcaption className="well-caption">
        {top ? (
          <>
            <span>
              Weighed most on the grade:{" "}
              <span className="nowrap">
                <b>{attentionLabel(top)}</b>, <span className="mono">{pct(top.weight)}</span>
              </span>
            </span>
            {views.length > 1 && (
              <span className="seg seg-small" role="group" aria-label="What the card shows">
                {views.map(([key, label]) => (
                  <button key={key} className={active === key ? "on" : ""} aria-pressed={active === key} onClick={() => setView(key)}>
                    {label}
                  </button>
                ))}
              </span>
            )}
          </>
        ) : flattened && b ? (
          <span>Border widths in millimetres, as measured</span>
        ) : working ? (
          <span>{registered ? "Measuring…" : "Looking for the card in the photo…"}</span>
        ) : !flattened && registered ? (
          <span>The grader couldn't cut a single card out of this photo</span>
        ) : null}
      </figcaption>
    </figure>
  );
}
