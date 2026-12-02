import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, EBAY_URL } from "../api/client";
import type { CardEntry } from "../api/types";
import { titleCase } from "../lib/format";
import { CardImage } from "./CardImage";

const MAX_PHOTOS = 12;
const MAX_BYTES = 20 * 1024 * 1024;

interface Props {
  cards: CardEntry[] | null;
  ebayEnabled: boolean;
  onSubmitted: (jobId: string, photos?: File[]) => void;
}

export function SubmitView({ cards, ebayEnabled, onSubmitted }: Props) {
  const [tab, setTab] = useState<"photos" | "ebay">("photos");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="submit">
      <div className="submit-intro">
        <h1 className="display">Grade a card from photos</h1>
        <p className="lede">
          The grader finds the card in your photo, measures how evenly its borders are cut, looks closely at every
          corner and edge, and estimates the PSA grade it would get. Then it prices each possible grade.
        </p>
        <p className="lede-note">
          Works on the 72 Double Rare and higher cards from Scarlet &amp; Violet base. The grade is a rough estimate from an
          experimental model.
        </p>
      </div>

      <div className="submit-form">
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={tab === "photos"} className={tab === "photos" ? "on" : ""} onClick={() => setTab("photos")}>
            Upload photos
          </button>
          <button role="tab" aria-selected={tab === "ebay"} className={tab === "ebay" ? "on" : ""} onClick={() => setTab("ebay")}>
            eBay listing
          </button>
        </div>

        {tab === "photos" ? (
          <PhotosForm cards={cards} busy={busy} onSubmit={(card, files) =>
            run(async () => onSubmitted((await api.submitPhotos(card, files)).job_id, files))} />
        ) : (
          <EbayForm enabled={ebayEnabled} busy={busy} onSubmit={(url) =>
            run(async () => onSubmitted((await api.submitEbay(url)).job_id))} />
        )}

        {error && <p className="form-error" role="alert">{error}</p>}
        <OpenJob onOpen={(id) => onSubmitted(id)} />
      </div>
    </section>
  );
}

function PhotosForm({ cards, busy, onSubmit }: { cards: CardEntry[] | null; busy: boolean; onSubmit: (cardId: string, files: File[]) => void }) {
  const [query, setQuery] = useState("");
  const [picked, setPicked] = useState<CardEntry | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [fileError, setFileError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const matches = useMemo(() => {
    if (!cards) return [];
    const q = query.trim().toLowerCase();
    if (!q) return cards;
    return cards.filter((c) => `${c.name ?? ""} ${c.number ?? ""} ${c.card_id}`.toLowerCase().includes(q));
  }, [cards, query]);

  const thumbs = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files]);
  useEffect(() => () => thumbs.forEach((u) => URL.revokeObjectURL(u)), [thumbs]);

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    const incoming = [...list].filter((f) => f.type.startsWith("image/"));
    const tooBig = incoming.find((f) => f.size > MAX_BYTES);
    const next = [...files, ...incoming.filter((f) => f.size <= MAX_BYTES)].slice(0, MAX_PHOTOS);
    setFileError(
      tooBig ? `${tooBig.name} is over 20 MB.` : files.length + incoming.length > MAX_PHOTOS ? "Up to 12 photos." : null,
    );
    setFiles(next);
  };

  return (
    <form className="form" onSubmit={(e) => { e.preventDefault(); if (picked && files.length) onSubmit(picked.card_id, files); }}>
      <div className="field">
        <label htmlFor="card-search">Which card is it?</label>
        {picked ? (
          <div className="picked">
            <CardImage cardId={picked.card_id} alt={picked.name ?? picked.card_id} />
            <div>
              <div className="picked-name">{picked.name ?? picked.card_id}</div>
              <div className="muted">
                {picked.card_id} · {picked.rarity ? titleCase(picked.rarity).toLowerCase().replace(/^./, (c) => c.toUpperCase()) : "—"}
              </div>
            </div>
            <button type="button" className="link" onClick={() => setPicked(null)}>Change</button>
          </div>
        ) : (
          <>
            <input id="card-search" type="search" placeholder="Search by name or number, e.g. Miraidon or 253"
              value={query} onChange={(e) => setQuery(e.target.value)} autoComplete="off" />
            <p className="picker-count muted">
              {cards && cards.length > 0 && (query.trim() ? `${matches.length} of ${cards.length} cards` : `${cards.length} cards`)}
            </p>
            <div className="picker" role="listbox" aria-label="Cards the grader knows">
              {cards === null && <p className="muted pad">Loading the card list…</p>}
              {cards?.length === 0 && <p className="muted pad">Couldn't load the card list from the grading service.</p>}
              {matches.map((c) => (
                <button type="button" role="option" aria-selected={false} key={c.card_id} onClick={() => setPicked(c)}>
                  <CardImage cardId={c.card_id} loading="lazy" />
                  <span className="picker-name">{c.name ?? c.card_id}</span>
                  <span className="picker-meta mono">{c.number ?? "—"}</span>
                </button>
              ))}
              {cards && cards.length > 0 && matches.length === 0 && <p className="muted pad">No card matches “{query}”.</p>}
            </div>
          </>
        )}
      </div>

      <div className="field">
        <label>Photos <span className="muted">front first, then back, up to 12</span></label>
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); addFiles(e.dataTransfer.files); }}
          onClick={() => input.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        >
          {files.length === 0 ? (
            <p>Drop photos here or <u>browse</u></p>
          ) : (
            <div className="thumbs">
              {thumbs.map((u, i) => (
                <figure key={u}>
                  <img src={u} alt={`photo ${i + 1}`} />
                  <figcaption>{i === 0 ? "Front" : i === 1 ? "Back" : `#${i + 1}`}</figcaption>
                  <button type="button" aria-label={`remove photo ${i + 1}`}
                    onClick={(e) => { e.stopPropagation(); setFiles(files.filter((_, j) => j !== i)); }}>×</button>
                </figure>
              ))}
            </div>
          )}
          <input ref={input} type="file" accept="image/jpeg,image/png" multiple hidden
            onChange={(e) => { addFiles(e.target.files); e.target.value = ""; }} />
        </div>
        {fileError && <p className="form-error">{fileError}</p>}
      </div>

      <button className="primary" type="submit" disabled={busy || !picked || files.length === 0}>
        {busy ? "Sending…" : "Grade this card"}
      </button>
    </form>
  );
}

function EbayForm({ enabled, busy, onSubmit }: { enabled: boolean; busy: boolean; onSubmit: (url: string) => void }) {
  const [url, setUrl] = useState("");
  const valid = EBAY_URL.test(url.trim());
  return (
    <form className="form" onSubmit={(e) => { e.preventDefault(); if (valid) onSubmit(url.trim()); }}>
      <div className="field">
        <label htmlFor="ebay-url">Paste a listing link</label>
        <input id="ebay-url" type="url" inputMode="url" placeholder="https://www.ebay.com/itm/366749903594"
          value={url} onChange={(e) => setUrl(e.target.value)} disabled={!enabled} />
        <p className="muted small">
          {enabled
            ? "The grader downloads the listing's photos and works out which card it is from the title."
            : "eBay links are turned off: the grading service is running without eBay keys. Photo upload still works."}
        </p>
      </div>
      <button className="primary" type="submit" disabled={!enabled || busy || !valid}>
        {busy ? "Sending…" : "Grade this listing"}
      </button>
    </form>
  );
}

function OpenJob({ onOpen }: { onOpen: (id: string) => void }) {
  const [id, setId] = useState("");
  return (
    <form className="open-job" onSubmit={(e) => { e.preventDefault(); if (id.trim()) onOpen(id.trim()); }}>
      <label htmlFor="job-id">Reopen an earlier result</label>
      <input id="job-id" placeholder="job ID" value={id} onChange={(e) => setId(e.target.value)} />
      <button className="secondary" type="submit" disabled={!id.trim()}>Open</button>
    </form>
  );
}
