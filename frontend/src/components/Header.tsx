import type { Health } from "../api/types";

export function Header({ health, offline, onHome }: { health: Health | null; offline: boolean; onHome: () => void }) {
  const status = offline ? "offline" : health ? "online" : "connecting";
  return (
    <header className="masthead">
      <button className="wordmark" onClick={onHome} aria-label="Cardlab home">
        <span className="wordmark-name">Cardlab</span>
        <span className="wordmark-sub">Pokémon card grading · Scarlet &amp; Violet</span>
      </button>
      <div className="masthead-right">
        <span className="tag tag-experimental">Experimental</span>
        <span className={`service service-${status}`} title={health?.bundle_id}>
          <i aria-hidden />
          {offline ? "Grading service offline" : health ? `Model ${health.model}` : "Connecting…"}
        </span>
      </div>
    </header>
  );
}
