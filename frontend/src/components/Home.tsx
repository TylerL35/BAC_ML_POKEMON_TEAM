import { useRef, useState } from "react";

const TITLE = "Cardlab";

// Timing for the one transition: the white button grows to cover the screen, the grader is swapped in
// underneath, then the white veil fades away to reveal it. Matches DESIGN.md's motion durations.
const GROW_MS = 560;
const REVEAL_MS = 320;
const GROW_EASE = "cubic-bezier(0.7, 0, 0.2, 1)";

const reducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

/** The red homepage: the title and one white button that expands into the grader. */
export function Home({ onStart }: { onStart: () => void }) {
  const button = useRef<HTMLButtonElement>(null);
  const [leaving, setLeaving] = useState(false);

  const start = () => {
    if (leaving) return;
    setLeaving(true);
    const el = button.current;
    if (!el || reducedMotion() || typeof document.body.animate !== "function") return onStart();

    // A white veil drawn exactly over the button, then clipped open to the whole window. It lives on
    // <body>, so it stays on top while React swaps the homepage for the grader.
    const r = el.getBoundingClientRect();
    const w = window.innerWidth;
    const h = window.innerHeight;
    const veil = document.createElement("div");
    veil.className = "veil";
    veil.setAttribute("aria-hidden", "true");
    document.body.append(veil);

    const grow = veil.animate(
      [
        { clipPath: `inset(${r.top}px ${w - r.right}px ${h - r.bottom}px ${r.left}px round 4px)` },
        { clipPath: "inset(0px 0px 0px 0px round 0px)" },
      ],
      { duration: GROW_MS, easing: GROW_EASE, fill: "forwards" },
    );
    grow.finished
      .then(() => {
        onStart();
        return veil.animate([{ opacity: 1 }, { opacity: 0 }], { duration: REVEAL_MS, easing: "ease-out", fill: "forwards" }).finished;
      })
      .catch(() => onStart())
      .finally(() => veil.remove());
  };

  return (
    <main className={`home ${leaving ? "is-leaving" : ""}`}>
      <div className="home-inner">
        <h1 className="home-title" aria-label={TITLE}>
          {[...TITLE].map((ch, i) => (
            <span key={i} aria-hidden style={{ animationDelay: `${80 + i * 45}ms` }}>
              {ch}
            </span>
          ))}
        </h1>
        <button ref={button} type="button" className="home-button" onClick={start}>
          <span>Grade my card</span>
        </button>
      </div>
    </main>
  );
}
