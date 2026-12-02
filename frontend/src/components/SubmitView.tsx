import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, ApiError, EBAY_URL } from "../api/client";
import type { CardEntry } from "../api/types";
import { CardImage } from "./CardImage";
import { useRecent } from "./RecentView";
import { rarityLine, setLine, SlabLabel } from "./SlabLabel";

const MAX_PHOTOS = 12;
const MAX_BYTES = 20 * 1024 * 1024;

interface Props {
  cards: CardEntry[] | null;
  ebayEnabled: boolean;
  onSubmitted: (jobId: string, photos?: File[]) => void;
  onRecent: () => void;
}

interface Photos {
  front: File | null;
  back: File | null;
  extra: File[];
}
const NO_PHOTOS: Photos = { front: null, back: null, extra: [] };
const allPhotos = (p: Photos) => [p.front, p.back, ...p.extra].filter((f): f is File => !!f);

/**
 * The grader. Left: where the card goes (front and back photo slots, card-shaped). Right: the slab label
 * that fills in as you pick, the card picker, and the grade button.
 */
export function SubmitView({ cards, ebayEnabled, onSubmitted, onRecent }: Props) {
  const recent = useRecent();
  const [tab, setTab] = useState<"photos" | "ebay">("photos");
  const [picked, setPicked] = useState<CardEntry | null>(null);
  const [photos, setPhotos] = useState<Photos>(NO_PHOTOS);
  const [url, setUrl] = useState("");
  const [fileError, setFileError] = useState<string | null>(null);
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

  /** Put dropped or picked files into `slot` first, then any empty slot, then the extras (12 at most). */
  const place = (list: FileList | null, slot: keyof Photos) => {
    if (!list) return;
    const images = [...list].filter((f) => f.type.startsWith("image/"));
    const tooBig = images.find((f) => f.size > MAX_BYTES);
    const queue = images.filter((f) => f.size <= MAX_BYTES);
    const next: Photos = { ...photos, extra: [...photos.extra] };
    if (slot !== "extra" && queue.length) next[slot] = queue.shift()!;
    if (!next.front && queue.length) next.front = queue.shift()!;
    if (!next.back && queue.length) next.back = queue.shift()!;
    next.extra.push(...queue);
    const room = MAX_PHOTOS - (next.front ? 1 : 0) - (next.back ? 1 : 0);
    const over = next.extra.length > room;
    next.extra = next.extra.slice(0, Math.max(0, room));
    setPhotos(next);
    setFileError(tooBig ? `${tooBig.name} is over 20 MB.` : over ? "Up to 12 photos." : null);
  };

  const validUrl = EBAY_URL.test(url.trim());
  const canGrade = tab === "photos" ? !!picked && !!photos.front : ebayEnabled && validUrl;

  const submit = () => {
    if (busy || !canGrade) return;
    if (tab === "photos") {
      const files = allPhotos(photos);
      run(async () => onSubmitted((await api.submitPhotos(picked!.card_id, files)).job_id, files));
    } else {
      run(async () => onSubmitted((await api.submitEbay(url.trim())).job_id));
    }
  };

  return (
    <form className="grader" onSubmit={(e) => { e.preventDefault(); submit(); }}>
      <div className="grader-bed">
        <div className="tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === "photos"} className={tab === "photos" ? "on" : ""} onClick={() => setTab("photos")}>
            Upload photos
          </button>
          <button type="button" role="tab" aria-selected={tab === "ebay"} className={tab === "ebay" ? "on" : ""} onClick={() => setTab("ebay")}>
            eBay listing
          </button>
          <button type="button" className="tabs-aside link" onClick={onRecent}>
            {recent.length > 0 ? `Recent results (${recent.length})` : "Recent results"}
          </button>
        </div>

        {tab === "photos" ? (
          <>
            <StepLabel n="01">Photos, front then back</StepLabel>
            <div className="slots">
              <Slot label="Front" file={photos.front} onFiles={(l) => place(l, "front")} onClear={() => setPhotos({ ...photos, front: null })} />
              <Slot label="Back" hint="optional" file={photos.back} onFiles={(l) => place(l, "back")} onClear={() => setPhotos({ ...photos, back: null })} />
            </div>
            <Extras files={photos.extra} onFiles={(l) => place(l, "extra")}
              onRemove={(i) => setPhotos({ ...photos, extra: photos.extra.filter((_, j) => j !== i) })} />
            {fileError && <p className="form-error">{fileError}</p>}
          </>
        ) : (
          <>
            <StepLabel n="01" htmlFor="ebay-url">Listing link</StepLabel>
            <input id="ebay-url" type="url" inputMode="url" placeholder="https://www.ebay.com/itm/366749903594"
              value={url} onChange={(e) => setUrl(e.target.value)} disabled={!ebayEnabled} />
            <p className="muted small">
              {ebayEnabled
                ? "The grader downloads the listing's photos and works out which card it is from the title."
                : "eBay links are turned off: the grading service is running without eBay keys. Photo upload still works."}
            </p>
            <div className="slots is-listing" aria-hidden>
              <div className="slot is-static"><span className="slot-text">The listing's photos land here</span></div>
            </div>
          </>
        )}
      </div>

      <div className="grader-controls">
        {tab === "photos" ? (
          <SlabLabel
            name={picked?.name ?? "Pick a card"}
            set={setLine(picked?.card_id ?? null, picked?.number ?? null)}
            rarity={rarityLine(picked?.rarity)}
            grade="—"
            cert={null}
            muted={!picked}
          />
        ) : (
          <SlabLabel name="From the listing title" set="eBay listing" rarity={null} grade="—" cert={null} muted />
        )}

        {tab === "photos" && (
          <div className="gstep">
            <StepLabel n="02" htmlFor="card-search">Which card is it?</StepLabel>
            <CardPicker cards={cards} picked={picked} onPick={setPicked} />
          </div>
        )}

        <div className="gstep">
          <StepLabel n={tab === "photos" ? "03" : "02"}>Grade</StepLabel>
          <button className="primary wide" type="submit" disabled={busy || !canGrade}>
            {busy ? "Sending…" : tab === "photos" ? "Grade this card" : "Grade this listing"}
          </button>
          {tab === "photos" && !canGrade && !busy && (
            <p className="muted small">{!photos.front && !picked ? "Add a front photo and pick the card." : !photos.front ? "Add a front photo." : "Pick the card."}</p>
          )}
          {error && <p className="form-error" role="alert">{error}</p>}
        </div>

      </div>
    </form>
  );
}

function StepLabel({ n, htmlFor, children }: { n: string; htmlFor?: string; children: ReactNode }) {
  const body = (
    <>
      <span className="step-no">{n}</span> {children}
    </>
  );
  return htmlFor ? (
    <label className="step-label" htmlFor={htmlFor}>{body}</label>
  ) : (
    <p className="step-label">{body}</p>
  );
}

function CardPicker({ cards, picked, onPick }: { cards: CardEntry[] | null; picked: CardEntry | null; onPick: (c: CardEntry | null) => void }) {
  const [query, setQuery] = useState("");
  const matches = useMemo(() => {
    if (!cards) return [];
    const q = query.trim().toLowerCase();
    if (!q) return cards;
    return cards.filter((c) => `${c.name ?? ""} ${c.number ?? ""} ${c.card_id}`.toLowerCase().includes(q));
  }, [cards, query]);

  if (picked) {
    return (
      <div className="picked">
        <CardImage cardId={picked.card_id} alt={picked.name ?? picked.card_id} />
        <span className="picked-name">{picked.name ?? picked.card_id}</span>
        <span className="mono muted">{picked.number}</span>
        <button type="button" className="link" onClick={() => onPick(null)}>Change</button>
      </div>
    );
  }
  return (
    <>
      <div className="search-row">
        <input id="card-search" type="search" placeholder="Search by name or number, e.g. Miraidon or 253"
          value={query} onChange={(e) => setQuery(e.target.value)} autoComplete="off" />
        <span className="picker-count mono">
          {cards && cards.length > 0 && (query.trim() ? `${matches.length} of ${cards.length} cards` : `${cards.length} cards`)}
        </span>
      </div>
      <div className="picker" role="listbox" aria-label="Cards the grader knows">
        {cards === null && <p className="muted pad">Loading the card list…</p>}
        {cards?.length === 0 && <p className="muted pad">Couldn't load the card list from the grading service.</p>}
        {matches.map((c) => (
          <button type="button" role="option" aria-selected={false} key={c.card_id} onClick={() => onPick(c)}>
            <CardImage cardId={c.card_id} loading="lazy" />
            <span className="picker-name">{c.name ?? c.card_id}</span>
            <span className="picker-meta mono">{c.number ?? "—"}</span>
          </button>
        ))}
        {cards && cards.length > 0 && matches.length === 0 && <p className="muted pad">No card matches “{query}”.</p>}
      </div>
    </>
  );
}

function useObjectUrl(file: File | null): string | null {
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  return url;
}

/** A card-shaped drop target (63 x 88 mm) with a faint card outline: you place the card on the bed. */
function Slot({ label, hint, file, onFiles, onClear }: { label: string; hint?: string; file: File | null; onFiles: (l: FileList | null) => void; onClear: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const src = useObjectUrl(file);

  return (
    <figure className="slot-wrap">
      <div
        className={`slot ${src ? "has-photo" : ""} ${dragging ? "dragging" : ""}`}
        role="button"
        tabIndex={0}
        aria-label={`${label} photo${src ? ", added" : ""}`}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.current?.click(); } }}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); onFiles(e.dataTransfer.files); }}
      >
        {src ? <img src={src} alt={`${label} photo`} /> : <span className="slot-text">Drop the {label.toLowerCase()} here<br />or click to browse</span>}
        <input ref={input} type="file" accept="image/jpeg,image/png" multiple={label === "Front"} hidden
          onChange={(e) => { onFiles(e.target.files); e.target.value = ""; }} />
      </div>
      <figcaption>
        <span>
          {label}
          {hint && !src && <span className="muted"> · {hint}</span>}
        </span>
        {src && (
          <button type="button" className="link" aria-label={`Remove ${label.toLowerCase()} photo`} onClick={onClear}>Remove</button>
        )}
      </figcaption>
    </figure>
  );
}

function Extras({ files, onFiles, onRemove }: { files: File[]; onFiles: (l: FileList | null) => void; onRemove: (i: number) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const thumbs = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files]);
  useEffect(() => () => thumbs.forEach((u) => URL.revokeObjectURL(u)), [thumbs]);
  return (
    <div className="extras">
      {thumbs.map((u, i) => (
        <figure key={u}>
          <img src={u} alt={`photo ${i + 3}`} />
          <button type="button" aria-label={`remove photo ${i + 3}`} onClick={() => onRemove(i)}>×</button>
        </figure>
      ))}
      <button type="button" className="link" onClick={() => input.current?.click()}>+ Add more photos</button>
      <span className="muted small">up to 12 in all</span>
      <input ref={input} type="file" accept="image/jpeg,image/png" multiple hidden
        onChange={(e) => { onFiles(e.target.files); e.target.value = ""; }} />
    </div>
  );
}
