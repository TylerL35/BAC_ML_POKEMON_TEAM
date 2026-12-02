import { act, cleanup, render, renderHook, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import cantTellEx from "../fixtures/grader/examples/done-cant-tell.json";
import pricingErrorEx from "../fixtures/grader/examples/done-pricing-error.json";
import runningEx from "../fixtures/grader/examples/running.json";
import slabPriceEx from "../fixtures/grader/examples/done-slab-price.json";
import { api, ApiError } from "../src/api/client";
import type { JobResult } from "../src/api/types";
import { useJob } from "../src/api/useJob";
import { ValuePanel } from "../src/components/ValuePanel";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

// The grader's own example results (fixtures/grader/examples/), exactly as it sent them.
const slab = slabPriceEx as unknown as JobResult;
const pricingError = pricingErrorEx as unknown as JobResult;
const cantTell = cantTellEx as unknown as JobResult;

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("api client", () => {
  it("turns an API error body into a readable message with its code", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ error: "unknown_card", detail: "x" }, 400));
    const err = await api.submitPhotos("sv01-999", [new File(["x"], "a.jpg")]).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("unknown_card");
    expect(err.message).toMatch(/isn't one the grader knows/);
  });

  it("sends photos as multipart with card_id and repeated photos parts", async () => {
    const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ job_id: "a", status_url: "/v1/jobs/a" }, 202));
    await api.submitPhotos("sv01-253", [new File(["1"], "front.jpg"), new File(["2"], "back.jpg")]);
    const [url, init] = fetch.mock.calls[0];
    const body = init!.body as FormData;
    expect(url).toBe("/v1/jobs");
    expect(body.get("card_id")).toBe("sv01-253");
    expect(body.getAll("photos").map((f) => (f as File).name)).toEqual(["front.jpg", "back.jpg"]);
  });

  it("reports an unreachable service as offline", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(api.health()).rejects.toMatchObject({ code: "offline" });
  });
});

describe("useJob", () => {
  beforeEach(() => vi.useFakeTimers());

  it("polls every second and stops once the job is done", async () => {
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementationOnce(async () => json(runningEx))
      .mockImplementation(async () => json(slabPriceEx));

    const { result } = renderHook(() => useJob("abc"));
    await act(async () => {});
    expect(result.current.doc?.job.status).toBe("running");

    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(result.current.doc?.job.status).toBe("done");

    await act(async () => vi.advanceTimersByTimeAsync(5000));
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("gives up straight away on an unknown job", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ error: "not_found" }, 404));
    const { result } = renderHook(() => useJob("nope"));
    await act(async () => {});
    expect(result.current.error?.code).toBe("not_found");
  });
});

describe("ValuePanel", () => {
  beforeEach(() => {
    window.matchMedia = vi.fn().mockReturnValue({ matches: true }) as unknown as typeof window.matchMedia; // no count-up
  });

  it("shows the expected value, every grade's chance and price, and the grade", () => {
    render(<ValuePanel doc={slab} />);
    expect(screen.getByText("Expected value if graded")).toBeTruthy();
    expect(screen.getByText("$98.97")).toBeTruthy();
    expect(screen.getByText("65%")).toBeTruthy();
    expect(screen.getByText("$132.00")).toBeTruthy();
    expect(screen.getByText("$21.50")).toBeTruthy();
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 10 · prices as of Dec 1, 2026/);
    expect(document.querySelector("tr.is-likely th")?.textContent).toBe("PSA 10");
    // No accuracy figure anywhere: the model can be swapped without leaving a stale number on the page.
    expect(screen.queryByText(/right \d+% of the time/)).toBeNull();
  });

  it("keeps the grade odds and says pricing failed when price is an error entry", () => {
    render(<ValuePanel doc={pricingError} />);
    expect(screen.getByText("Price unavailable")).toBeTruthy();
    expect(screen.getByText(/pricing step failed on the grader \(ValueError\)/)).toBeTruthy();
    expect(screen.getByText("65%")).toBeTruthy();
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 10/);
    expect(screen.queryByText(/\$/)).toBeNull();
  });

  it("says pricing isn't connected when price is null on a gradable card", () => {
    const d = structuredClone(slab);
    d.price = null;
    render(<ValuePanel doc={d} />);
    expect(screen.getByText("No price")).toBeTruthy();
    expect(screen.getByText(/pricing isn't connected/)).toBeTruthy();
    expect(screen.getByText("24%")).toBeTruthy();
  });

  it("treats null prices as unknown, never as free, and shows the pricing reason", () => {
    const d = structuredClone(slab);
    d.price = { price_psa8: null, price_psa9: null, price_psa10: null, expected_value: null, currency: "USD", as_of: "2026-12-01", reason: "not in price table" };
    render(<ValuePanel doc={d} />);
    expect(screen.getByText(/no price for this card: not in price table/)).toBeTruthy();
    expect(screen.getAllByText("—")).toHaveLength(3);
    expect(screen.queryByText(/\$0/)).toBeNull();
  });

  it("uses the old grader's rounded score when there is no grade.grade (pre-1.1 jobs)", () => {
    const d = structuredClone(slab);
    Object.assign(d.grade!, { model_kind: "gbm", grade: null, score: 8.8, interval: [8.1, 9.4] });
    render(<ValuePanel doc={d} />);
    expect(screen.getByText(/Model's grade/).textContent).toMatch(/PSA 9 · score 8\.8 \(range 8\.1–9\.4\)/);
  });

  it("explains a can't-tell result instead of showing a number", () => {
    render(<ValuePanel doc={cantTell} />);
    expect(screen.getByText("Can't tell from these photos")).toBeTruthy();
    expect(screen.getByText(/No gradable tile: card outline too uncertain here/)).toBeTruthy();
    expect(screen.queryByText(/\$/)).toBeNull();
    expect(screen.queryByText(/Model's grade/)).toBeNull();
  });
});
