import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import lot from "../fixtures/example-ebay-lot.json";
import cantTell from "../fixtures/grader/examples/done-cant-tell.json";
import pricingError from "../fixtures/grader/examples/done-pricing-error.json";
import slab from "../fixtures/grader/examples/done-slab-price.json";
import running from "../fixtures/grader/examples/running.json";
import { App } from "../src/App";
import { ROSTER, rosterEntries } from "../src/lib/roster";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

// What the grader's /v1/cards sends: its 93-card roster, so also plain Rares the picker leaves out.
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
  window.history.replaceState(null, "", "/");
  window.matchMedia = vi.fn().mockReturnValue({ matches: true }) as unknown as typeof window.matchMedia; // no count-up
  window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("App", () => {
  it("offers all 72 roster cards, in card-number order, with a picture each", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});

    const options = screen.getAllByRole("option");
    expect(options).toHaveLength(72);
    expect(screen.getByText("72 cards")).toBeTruthy();
    expect(options.map((o) => o.querySelector(".picker-meta")?.textContent)).toEqual(ROSTER.map((c) => c.number));
    expect(screen.queryByText("Meowscarada")).toBeNull(); // a plain Rare the grader knows but the demo leaves out
    for (const o of options) expect(o.querySelector("img")?.getAttribute("src")).toMatch(/^\/v1\/cards\/sv01-\d{3}\/reference$/);

    fireEvent.change(screen.getByPlaceholderText(/Search by name/), { target: { value: "koraidon" } });
    expect(screen.getAllByRole("option")).toHaveLength(4);
    expect(screen.getByText("4 of 72 cards")).toBeTruthy();
  });

  it("falls back to public pictures, one host after another, when the grader has no reference image", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});
    const img = screen.getAllByRole("option")[0].querySelector("img")!;
    fireEvent.error(img);
    expect(img.getAttribute("src")).toBe("https://assets.tcgdex.net/en/sv/sv01/019/high.webp");
    fireEvent.error(img);
    expect(img.getAttribute("src")).toBe("https://images.pokemontcg.io/sv1/19.png");
    fireEvent.error(img); // nothing left to try: stays put instead of looping
    expect(img.getAttribute("src")).toBe("https://images.pokemontcg.io/sv1/19.png");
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
    expect(screen.getByText(/Example result from the grader's test files/)).toBeTruthy();
    expect(screen.getByText("$98.97")).toBeTruthy();
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 10/);
    expect(screen.getByText(/Experimental\./)).toBeTruthy();
    expect(screen.getByText(/Weighed most on the grade:/).textContent).toMatch(/front top-left corner, 18%/);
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

  it("says so when a job id doesn't exist", async () => {
    fakeService({});
    window.history.replaceState(null, "", "/?job=missing");
    render(<App />);
    await act(async () => {});
    expect(screen.getByText("Couldn't open that job")).toBeTruthy();
  });
});
