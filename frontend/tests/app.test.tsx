import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import lot from "../fixtures/example-ebay-lot.json";
import cantTell from "../fixtures/grader/examples/done-cant-tell.json";
import pricingError from "../fixtures/grader/examples/done-pricing-error.json";
import slab from "../fixtures/grader/examples/done-slab-price.json";
import running from "../fixtures/grader/examples/running.json";
import { App } from "../src/App";
import { rosterEntries } from "../src/lib/roster";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

// What the grader's /v1/cards sends: its 93-card roster (here the 72 demo cards plus one plain Rare),
// shuffled so the picker has to put it in card-number order itself.
const PLAIN_RARE = { card_id: "sv01-016", number: "016", name: "Meowscarada", rarity: "rare", reference_url: "/v1/cards/sv01-016/reference" };
const CARDS = [PLAIN_RARE, ...rosterEntries().reverse()];

const HEALTH = { service: "cardlab", schema_version: "1.1", bundle_id: "b", model: "2026-11-30", ebay_input: false };

function fakeService(jobs: Record<string, unknown>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.endsWith("/v1/health")) return json(HEALTH);
    if (url.endsWith("/v1/cards")) return json(CARDS);
    const id = /\/v1\/jobs\/([^/]+)$/.exec(url)?.[1];
    if (id && jobs[id]) return json(jobs[id]);
    return json({ error: "not_found" }, 404);
  });
}

beforeEach(() => {
  localStorage.clear();
  window.history.replaceState(null, "", "/?grade");
  window.matchMedia = vi.fn().mockReturnValue({ matches: true }) as unknown as typeof window.matchMedia; // no count-up
  window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("homepage", () => {
  it("is what the site's main address opens: the title and one button, no grader yet", async () => {
    fakeService({});
    window.history.replaceState(null, "", "/");
    render(<App />);
    await act(async () => {});
    expect(screen.getByRole("heading", { level: 1, name: "Cardlab" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Grade my card" })).toBeTruthy();
    expect(screen.queryByRole("option")).toBeNull();
    expect(screen.queryByText(/Built by the BAC/)).toBeNull(); // just the title and the button
  });

  it("opens the grader from the button, and the back button returns home", async () => {
    fakeService({});
    window.history.replaceState(null, "", "/");
    render(<App />);
    await act(async () => {});

    fireEvent.click(screen.getByRole("button", { name: "Grade my card" })); // reduced motion: no animation in tests
    await act(async () => {});
    expect(window.location.search).toBe("?grade");
    expect(screen.getAllByRole("option")).toHaveLength(CARDS.length);

    window.history.replaceState(null, "", "/");
    await act(async () => window.dispatchEvent(new PopStateEvent("popstate")));
    expect(screen.getByRole("button", { name: "Grade my card" })).toBeTruthy();
  });

  it("plays the expand animation when motion is allowed, then shows the grader", async () => {
    fakeService({});
    window.history.replaceState(null, "", "/");
    window.matchMedia = vi.fn().mockReturnValue({ matches: false }) as unknown as typeof window.matchMedia;
    const steps: string[] = [];
    HTMLElement.prototype.animate = vi.fn(function (this: HTMLElement, frames: Keyframe[]) {
      steps.push("clipPath" in frames[0] ? "grow" : "reveal");
      expect(document.querySelector(".veil")).toBe(this);
      return { finished: Promise.resolve() } as unknown as Animation;
    }) as unknown as typeof HTMLElement.prototype.animate;
    render(<App />);
    await act(async () => {});

    fireEvent.click(screen.getByRole("button", { name: "Grade my card" }));
    await act(async () => {});
    expect(steps).toEqual(["grow", "reveal"]);
    expect(screen.getAllByRole("option")).toHaveLength(CARDS.length);
    expect(document.querySelector(".veil")).toBeNull(); // the white veil is cleaned up
    delete (HTMLElement.prototype as Partial<HTMLElement>).animate;
  });

  it("still opens a result link directly, skipping the homepage", async () => {
    fakeService({ "done-slab-price": slab });
    window.history.replaceState(null, "", "/?job=done-slab-price");
    render(<App />);
    await act(async () => {});
    expect(screen.getByRole("heading", { level: 1, name: "Sprigatito" })).toBeTruthy();
  });
});

describe("App", () => {
  it("offers every card the grader serves, in card-number order, with a picture each", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});

    // The service's whole list, sorted by number -- not the app's own 72-card demo roster.
    const expected = CARDS.map((c) => c.number!).sort((a, b) => Number(a) - Number(b));
    const options = screen.getAllByRole("option");
    expect(options).toHaveLength(CARDS.length);
    expect(screen.getByText(`${CARDS.length} cards`)).toBeTruthy();
    expect(options.map((o) => o.querySelector(".picker-meta")?.textContent)).toEqual(expected);
    // The plain Rare the grader serves and the demo roster does not: offered now, in its place.
    expect(screen.getByRole("option", { name: /Meowscarada/ })).toBeTruthy();
    expect(options.findIndex((o) => o.textContent?.includes("Meowscarada"))).toBe(
      expected.indexOf(PLAIN_RARE.number),
    );
    for (const o of options) expect(o.querySelector("img")?.getAttribute("src")).toMatch(/^\/v1\/cards\/sv01-\d{3}\/reference$/);

    fireEvent.change(screen.getByPlaceholderText(/Search by name/), { target: { value: "koraidon" } });
    expect(screen.getAllByRole("option")).toHaveLength(4);
    expect(screen.getByText(`4 of ${CARDS.length} cards`)).toBeTruthy();
  });

  it("falls back to public pictures, one host after another, when the grader has no reference image", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});
    const img = screen.getByRole("option", { name: /Meowscarada/ }).querySelector("img")!;
    fireEvent.error(img);
    expect(img.getAttribute("src")).toBe("https://assets.tcgdex.net/en/sv/sv01/016/high.webp");
    fireEvent.error(img);
    expect(img.getAttribute("src")).toBe("https://images.pokemontcg.io/sv1/16.png");
    fireEvent.error(img); // nothing left to try: stays put instead of looping
    expect(img.getAttribute("src")).toBe("https://images.pokemontcg.io/sv1/16.png");
  });

  it("fills the slab label in as a card is picked, and empties it again on Change", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});
    const slab = () => document.querySelector(".slab")!;
    expect(slab().textContent).toMatch(/No card selected.*Pick a card.*—.*Cert #\s*—/);
    expect(slab().textContent).not.toMatch(/Pending/);
    expect(slab().classList.contains("is-empty")).toBe(true);

    fireEvent.change(screen.getByPlaceholderText(/Search by name/), { target: { value: "253" } });
    fireEvent.click(screen.getByRole("option", { name: /Miraidon ex/ }));
    expect(slab().textContent).toMatch(/2023 Scarlet & Violet #253.*Miraidon ex.*hyper rare/);
    expect(document.querySelector(".slab-grade")!.textContent).toBe("—"); // no status until there's a real grade
    expect(slab().classList.contains("is-empty")).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: "Change" }));
    expect(slab().textContent).toMatch(/Pick a card/);
  });

  it("fills front, then back, then extra photos from one multi-file drop, in that order", async () => {
    fakeService({});
    URL.createObjectURL = vi.fn((f: Blob) => `blob:${(f as File).name}`);
    URL.revokeObjectURL = vi.fn();
    render(<App />);
    await act(async () => {});
    const files = ["a.jpg", "b.jpg", "c.jpg"].map((n) => new File(["x"], n, { type: "image/jpeg" }));
    fireEvent.drop(screen.getByRole("button", { name: "Front photo" }), { dataTransfer: { files } });

    expect(screen.getByAltText("Front photo").getAttribute("src")).toBe("blob:a.jpg");
    expect(screen.getByAltText("Back photo").getAttribute("src")).toBe("blob:b.jpg");
    expect(screen.getByAltText("photo 3").getAttribute("src")).toBe("blob:c.jpg");

    fireEvent.click(screen.getByRole("button", { name: "Remove front photo" }));
    expect(screen.queryByAltText("Front photo")).toBeNull();
    expect(screen.getByText("Add a front photo and pick the card.")).toBeTruthy();
  });

  it("only enables grading once a card and a photo are chosen, and shows the picked card large", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});

    const grade = screen.getByRole("button", { name: "Grade this card" }) as HTMLButtonElement;
    expect(grade.disabled).toBe(true);

    fireEvent.change(screen.getByPlaceholderText(/Search by name/), { target: { value: "254" } });
    fireEvent.click(screen.getByRole("option", { name: /Koraidon ex/ }));
    expect(grade.disabled).toBe(true);
    expect(screen.getByAltText("Koraidon ex").getAttribute("src")).toBe("/v1/cards/sv01-254/reference");

    URL.createObjectURL = vi.fn(() => "blob:x");
    URL.revokeObjectURL = vi.fn();
    const file = new File(["x"], "front.jpg", { type: "image/jpeg" });
    fireEvent.change(document.querySelector('input[type="file"]')!, { target: { files: [file] } });
    expect(grade.disabled).toBe(false);
  });

  it("turns eBay input off when the service has no eBay keys", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});
    fireEvent.click(screen.getByRole("tab", { name: "eBay listing" }));
    expect((screen.getByPlaceholderText(/ebay\.com\/itm/) as HTMLInputElement).disabled).toBe(true);
    expect(screen.getByText(/without eBay keys/)).toBeTruthy();
  });

  async function open(id: string, doc: unknown) {
    fakeService({ [id]: doc });
    window.history.replaceState(null, "", `/?job=${id}`);
    render(<App />);
    await act(async () => {});
  }

  it("renders the grader's finished example: value, grade, attention, centering, close-ups", async () => {
    await open("done-slab-price", slab);

    expect(screen.getByRole("heading", { level: 1, name: "Sprigatito" })).toBeTruthy();
    expect(document.querySelector(".slab")!.textContent).toMatch(/PSA 10\s*est\..*Cert #\s*done-slab-price/);
    expect(screen.queryByText(/Example result/)).toBeNull();
    expect(screen.queryByText(/Built by the BAC/)).toBeNull();
    expect(screen.getByText("$98.97")).toBeTruthy();
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 10/);
    expect(screen.queryByText(/Experimental\./)).toBeNull();
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 10/);
    expect(screen.queryByText(/right \d+% of the time/)).toBeNull(); // no stale accuracy, any model
    expect(screen.getByText(/Weighed most on the grade:/).textContent).toMatch(/front top-left corner, 18%/);
    expect(screen.getByRole("button", { name: "Heatmap", pressed: true })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Card", pressed: false })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Grader's overlay" })).toBeTruthy();
    expect(screen.getByText("57/43")).toBeTruthy();
    expect(screen.getAllByText("Top-left corner").length).toBeGreaterThan(0);
    expect(screen.getByText(/whitening 2\.1% · attention 18%/)).toBeTruthy();
    expect(screen.queryByText(/Grading…/)).toBeNull(); // progress hides once graded
  });

  it("swaps in the grader's attention picture on request", async () => {
    await open("done-slab-price", slab);
    fireEvent.click(screen.getByRole("button", { name: "Grader's overlay" }));
    const img = screen.getByAltText("The grader's attention overlay on the card") as HTMLImageElement;
    expect(screen.getByRole("button", { name: "Grader's overlay", pressed: true })).toBeTruthy();
    expect(document.querySelector(".heat")).toBeNull(); // the drawn heatmap steps aside
    expect(img.src).toMatch(/\/v1\/jobs\/3f2a1c9d8b7e4a6f9c0d5e2b1a4f7c83\/files\/p0_attention\.jpg$/);
  });

  it("shows live progress for the grader's running example, with no grade or price yet", async () => {
    await open("running", running);
    expect(screen.getByText(/Grading…/)).toBeTruthy();
    expect(screen.queryByText("Expected value if graded")).toBeNull();
    expect(screen.getByText("57/43")).toBeTruthy(); // centering is in already
  });

  it("keeps the grade when the grader's pricing call failed", async () => {
    await open("done-pricing-error", pricingError);
    expect(screen.getByText("Price unavailable")).toBeTruthy();
    expect(screen.getByText(/ValueError/)).toBeTruthy();
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 10/);
  });

  it("explains the grader's can't-tell example", async () => {
    await open("done-cant-tell", cantTell);
    expect(screen.getByText("Can't tell from these photos")).toBeTruthy();
    expect(screen.getByText(/couldn't find a single card outline/)).toBeTruthy();
    expect(screen.queryByText(/Weighed most/)).toBeNull();
  });

  it("explains an unidentified lot listing instead of grading it", async () => {
    fakeService({ "example-ebay-lot": lot });
    window.history.replaceState(null, "", "/?job=example-ebay-lot");
    render(<App />);
    await act(async () => {});

    expect(screen.getByRole("heading", { level: 1, name: "Card not identified" })).toBeTruthy();
    expect(screen.getByText("Can't tell from these photos")).toBeTruthy();
    expect(screen.getByText(/couldn't find a single card outline/)).toBeTruthy();
    expect(screen.getByText(/Not used: more than one card/)).toBeTruthy();
  });

  it("goes from a result straight back to the grader with \"Grade another card\"", async () => {
    await open("done-slab-price", slab);
    fireEvent.click(screen.getByRole("button", { name: "Grade another card" }));
    await act(async () => {});
    expect(window.location.search).toBe("?grade");
    expect(screen.getAllByRole("option")).toHaveLength(CARDS.length);
  });

  it("shows what the card is worth paying for raw, right under the expected value", async () => {
    await open("done-slab-price", slab);
    const buy = document.querySelector(".buy")!;
    expect(buy.textContent).toMatch(/Good buy\s*under \$67/);
    expect(buy.textContent).toMatch(/Fair\s*\$67–\$81/);
    expect(buy.textContent).toMatch(/Overpriced\s*above \$81/);
    expect(buy.textContent).toMatch(/minus \$25 grading, ±10%/);
    expect(document.querySelector(".grade-verdict")).toBeNull(); // no ungraded price from pricing yet
  });

  it("says whether grading is worth it once pricing sends an ungraded price", async () => {
    const d = structuredClone(slab) as { price: Record<string, unknown> };
    d.price.price_raw = 40;
    await open("done-slab-price", d);
    expect(document.querySelector(".grade-verdict")!.textContent).toMatch(/Worth grading\. Graded, it's worth ~\$34 more than selling it raw at \$40\.00/);
  });

  it("says which photos it couldn't use, near the top", async () => {
    await open("done-cant-tell", cantTell);
    expect(screen.getByText(/Couldn't use photo 1: no card found in the photo\./)).toBeTruthy();
  });

  it("warns when the grader says the card is outside what it supports", async () => {
    const d = structuredClone(slab) as { card: Record<string, unknown> };
    d.card.in_scope = false;
    await open("done-slab-price", d);
    expect(screen.getByText(/isn't one the grader supports/)).toBeTruthy();
  });

  it("keeps every opened result in Recent results, linked from the grader and the result", async () => {
    await open("done-slab-price", slab);
    fireEvent.click(screen.getByRole("button", { name: "Recent results" }));
    await act(async () => {});
    expect(window.location.search).toBe("?recent");
    const row = screen.getByRole("button", { name: /^Sprigatito/ });
    expect(row.textContent).toMatch(/Cert # done-slab-price.*PSA 10 est\..*\$98\.97.*just now/);

    fireEvent.click(screen.getByRole("button", { name: "Remove Sprigatito (done-slab-price)" }));
    expect(screen.getByText(/No results yet/)).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Open a result by cert #"), { target: { value: "done-slab-price" } });
    fireEvent.click(screen.getByRole("button", { name: "Open" }));
    await act(async () => {});
    expect(window.location.search).toBe("?job=done-slab-price");

    // Back from Recent results returns to the page you came from.
    fireEvent.click(screen.getByRole("button", { name: "Recent results" }));
    await act(async () => {});
    expect(window.location.search).toBe("?recent");
    const back = vi.spyOn(window.history, "back").mockImplementation(() => {
      window.history.replaceState(null, "", "/?job=done-slab-price");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    fireEvent.click(screen.getByRole("button", { name: "← Back" }));
    await act(async () => {});
    expect(back).toHaveBeenCalled();
    expect(screen.getByRole("heading", { level: 1, name: "Sprigatito" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Grade another card" }));
    await act(async () => {});
    expect(screen.getByRole("button", { name: "Recent results (1)" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Recent results (1)" }));
    await act(async () => {});
    fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
    expect(screen.getByText(/No results yet/)).toBeTruthy();
  });

  it("says so when a job id doesn't exist", async () => {
    fakeService({});
    window.history.replaceState(null, "", "/?job=missing");
    render(<App />);
    await act(async () => {});
    expect(screen.getByText("Couldn't open that job")).toBeTruthy();
  });
});
