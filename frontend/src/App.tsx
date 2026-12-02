import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import type { CardEntry, Health } from "./api/types";
import { Home } from "./components/Home";
import { JobView } from "./components/JobView";
import { RecentView } from "./components/RecentView";
import { SubmitView } from "./components/SubmitView";

// Four screens, each with its own address so the browser's back button moves between them:
//   /            the homepage (every visit to the main address starts here)
//   /?grade      the grader: pick a card, add photos or an eBay link
//   /?job=<id>   a job: live progress, then the result
//   /?recent     recent results saved in this browser
type Screen = { kind: "home" } | { kind: "grader" } | { kind: "recent" } | { kind: "job"; id: string };

function screenFromUrl(): Screen {
  const q = new URLSearchParams(window.location.search);
  const job = q.get("job");
  if (job) return { kind: "job", id: job };
  if (q.has("recent")) return { kind: "recent" };
  return q.has("grade") ? { kind: "grader" } : { kind: "home" };
}

/** A card's number as an integer, for the picker's order ("016" and 16 both sort as 16). */
function cardNumber(card: CardEntry): number {
  const number = Number(card.number);
  return Number.isFinite(number) ? number : Number.MAX_SAFE_INTEGER;
}

/** The service's whole card list, in card-number order; ties fall back to the id so it is stable. */
function byCardNumber(a: CardEntry, b: CardEntry): number {
  return cardNumber(a) - cardNumber(b) || a.card_id.localeCompare(b.card_id);
}

function urlFor(screen: Screen): string {
  const url = new URL(window.location.href);
  url.search =
    screen.kind === "job" ? `?job=${encodeURIComponent(screen.id)}` : screen.kind === "grader" ? "?grade" : screen.kind === "recent" ? "?recent" : "";
  return url.toString();
}

export function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [cards, setCards] = useState<CardEntry[] | null>(null);
  const [screen, setScreen] = useState<Screen>(screenFromUrl);
  // Local previews of the uploaded photos, so the card shows on stage before the server has cut it out.
  const [previews, setPreviews] = useState<string[]>([]);

  // Loaded while the homepage is up, so the grader opens with its card list ready.
  useEffect(() => {
    const ctrl = new AbortController();
    api.health(ctrl.signal).then(setHealth, () => {}); // only used to know whether eBay links are enabled
    // Every card the grader serves, in card-number order: the whole /v1/cards list, not just the
    // 72-card demo roster (src/lib/roster.ts still supplies the mock and the public-image fallback).
    api.cards(ctrl.signal).then(
      (list) => setCards([...list].sort(byCardNumber)),
      () => !ctrl.signal.aborted && setCards([]),
    );
    return () => ctrl.abort();
  }, []);

  // How many screens deep we are inside the app, so "Back" can tell a real previous page from a fresh link.
  const depth = useRef(0);

  useEffect(() => {
    const onPop = () => {
      depth.current = Math.max(0, depth.current - 1);
      setScreen(screenFromUrl());
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const go = useCallback((next: Screen) => {
    depth.current += 1;
    setScreen(next);
    window.history.pushState(null, "", urlFor(next));
    window.scrollTo({ top: 0 });
  }, []);

  const openJob = useCallback(
    (id: string, photos: File[] = []) => {
      setPreviews((old) => {
        old.forEach((u) => URL.revokeObjectURL(u));
        return photos.map((f) => URL.createObjectURL(f));
      });
      go({ kind: "job", id });
    },
    [go],
  );

  if (screen.kind === "home") return <Home onStart={() => go({ kind: "grader" })} />;

  return (
    <>
      <main className="page">
        {screen.kind === "job" ? (
          <JobView key={screen.id} jobId={screen.id} cards={cards ?? []} previews={previews}
            onNew={() => go({ kind: "grader" })} onRecent={() => go({ kind: "recent" })} />
        ) : screen.kind === "recent" ? (
          <RecentView onOpen={(id) => openJob(id)} onGrade={() => go({ kind: "grader" })}
            onBack={() => (depth.current > 0 ? window.history.back() : go({ kind: "grader" }))} />
        ) : (
          <SubmitView cards={cards} ebayEnabled={health?.ebay_input ?? false} onSubmitted={openJob} onRecent={() => go({ kind: "recent" })} />
        )}
      </main>
    </>
  );
}
