import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import type { CardEntry, Health } from "./api/types";
import { Header } from "./components/Header";
import { JobView } from "./components/JobView";
import { SubmitView } from "./components/SubmitView";

const jobFromUrl = () => new URLSearchParams(window.location.search).get("job");

export function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [cards, setCards] = useState<CardEntry[] | null>(null);
  const [jobId, setJobId] = useState<string | null>(jobFromUrl);
  // Local previews of the uploaded photos, so the card shows on stage before the server has cut it out.
  const [previews, setPreviews] = useState<string[]>([]);

  useEffect(() => {
    const ctrl = new AbortController();
    api.health(ctrl.signal).then(setHealth, () => !ctrl.signal.aborted && setOffline(true));
    api.cards(ctrl.signal).then(setCards, () => !ctrl.signal.aborted && setCards([]));
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    const onPop = () => setJobId(jobFromUrl());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const openJob = useCallback((id: string | null, photos: File[] = []) => {
    setPreviews((old) => {
      old.forEach((u) => URL.revokeObjectURL(u));
      return photos.map((f) => URL.createObjectURL(f));
    });
    setJobId(id);
    const url = new URL(window.location.href);
    if (id) url.searchParams.set("job", id);
    else url.searchParams.delete("job");
    window.history.pushState(null, "", url);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  return (
    <>
      <Header health={health} offline={offline} onHome={() => openJob(null)} />
      <main className="page">
        {jobId ? (
          <JobView key={jobId} jobId={jobId} cards={cards ?? []} previews={previews} onNew={() => openJob(null)} />
        ) : (
          <SubmitView cards={cards} ebayEnabled={health?.ebay_input ?? false} onSubmitted={openJob} />
        )}
      </main>
      <footer className="footer">
        BAC Pokémon Team · grades are experimental and shown with the model's measured accuracy
      </footer>
    </>
  );
}
