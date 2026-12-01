import type { JobResult, SideCentering } from "../api/types";
import { pct } from "../lib/format";

// PSA's published centering tolerance for a 10: about 55/45-60/40 on the front, 75/25 on the back.
const PSA10_MAX = { front: 0.6, back: 0.75 };

export function CenteringPanel({ doc }: { doc: JobResult }) {
  const c = doc.centering;
  const sides = (["front", "back"] as const).filter((s) => c?.[s]);

  return (
    <section className="section">
      <header className="section-head">
        <h2>Centering</h2>
        <p className="muted">How evenly the borders sit around the art. 50/50 is perfect.</p>
      </header>
      {sides.length === 0 ? (
        <p className="muted">{doc.job.step === "registered" || doc.job.step === "centering" ? "Measuring…" : "Couldn't measure centering from these photos."}</p>
      ) : (
        <div className="centering">
          {sides.map((side) => (
            <Side key={side} side={side} c={c![side]!} />
          ))}
        </div>
      )}
    </section>
  );
}

function Side({ side, c }: { side: "front" | "back"; c: SideCentering }) {
  const worst = Math.max(c.lr, 1 - c.lr, c.tb ?? 0.5, 1 - (c.tb ?? 0.5));
  const ok = worst <= PSA10_MAX[side];
  return (
    <div className="centering-side">
      <h3>{side === "front" ? "Front" : "Back"}</h3>
      <Axis label="Left / right" ratio={c.psa_ratio_lr} share={c.lr} />
      {c.tb != null && c.psa_ratio_tb ? <Axis label="Top / bottom" ratio={c.psa_ratio_tb} share={c.tb} /> : <p className="muted small">Top / bottom not measured</p>}
      <p className={`small ${ok ? "good" : "warn"}`}>
        {ok ? "Within" : "Outside"} PSA 10 tolerance ({side === "front" ? "≈60/40" : "75/25"})
        {c.confidence != null && <span className="muted"> · confidence <span className="mono">{pct(c.confidence)}</span></span>}
      </p>
    </div>
  );
}

function Axis({ label, ratio, share }: { label: string; ratio: string; share: number }) {
  return (
    <div className="axis">
      <span className="axis-label">{label}</span>
      <div className="axis-track" aria-hidden>
        <span className="axis-mid" />
        <span className="axis-dot" style={{ left: `${share * 100}%` }} />
      </div>
      <b className="axis-ratio mono">{ratio}</b>
    </div>
  );
}
