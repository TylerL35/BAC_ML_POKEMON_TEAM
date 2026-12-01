import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import cards from "../fixtures/cards.json";
import example from "../fixtures/example-miraidon.json";
import lot from "../fixtures/example-ebay-lot.json";
import { App } from "../src/App";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const HEALTH = { service: "cardlab", schema_version: "1", bundle_id: "b", model: "2026-11-30", ebay_input: false };

function fakeService(jobs: Record<string, unknown>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.endsWith("/v1/health")) return json(HEALTH);
    if (url.endsWith("/v1/cards")) return json(cards);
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
  it("lists the in-scope cards and only enables grading once a card and a photo are chosen", async () => {
    fakeService({});
    render(<App />);
    await act(async () => {});

    const grade = screen.getByRole("button", { name: "Grade this card" }) as HTMLButtonElement;
    expect(grade.disabled).toBe(true);

    fireEvent.change(screen.getByPlaceholderText(/Search by name/), { target: { value: "koraidon" } });
    fireEvent.click(screen.getByRole("option", { name: /Koraidon ex/ }));
    expect(grade.disabled).toBe(true);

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

  it("renders a finished job: value, slab grade, attention, centering, close-ups and photos", async () => {
    fakeService({ "example-miraidon": example });
    window.history.replaceState(null, "", "/?job=example-miraidon");
    render(<App />);
    await act(async () => {});

    expect(screen.getByRole("heading", { level: 1, name: "Miraidon ex" })).toBeTruthy();
    expect(screen.getByText("$167.53")).toBeTruthy();
    expect(screen.getByText(/looked hardest at the/).textContent).toMatch(/bottom-left corner/);
    expect(screen.getByText("53/47")).toBeTruthy();
    expect(screen.getAllByText("Bottom-left corner").length).toBeGreaterThan(0);
    expect(screen.getByText("How each photo was read")).toBeTruthy();
    expect(screen.queryByText(/Grading…/)).toBeNull(); // progress hides once graded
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
    expect(screen.getByText("We couldn't open that job")).toBeTruthy();
  });
});
