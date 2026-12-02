// Result schema 1.1: attention arrives as a per-photo item list, grade carries the model's own pick,
// and a failed pricing call comes back as `{ error }`. The four fixtures are the service's published
// examples, imported straight from docs/api/examples/ so the test reads the same files the API team ships.
import { cleanup, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import cantTellDoc from "../../docs/api/examples/done-cant-tell.json";
import pricingErrorDoc from "../../docs/api/examples/done-pricing-error.json";
import slabDoc from "../../docs/api/examples/done-slab-price.json";
import runningDoc from "../../docs/api/examples/running.json";
import type { JobResult } from "../src/api/types";
import { ValuePanel } from "../src/components/ValuePanel";
import { attention, expectedValue, likelyGrade, priceError, readPrice, topAttention } from "../src/lib/read";

const slab = slabDoc as unknown as JobResult;
const pricingError = pricingErrorDoc as unknown as JobResult;
const cantTell = cantTellDoc as unknown as JobResult;
const running = runningDoc as unknown as JobResult;

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("schema 1.1 result fixtures", () => {
  it("loads every example with the shape the app needs", () => {
    for (const doc of [slab, pricingError, cantTell, running]) {
      expect(doc.schema_version).toBe("1.1");
      expect(doc.job.status).toBeTruthy();
      expect(Array.isArray(doc.photos)).toBe(true);
      expect(doc.photos.length).toBeGreaterThan(0);
      expect(Array.isArray(doc.warnings)).toBe(true);
    }
    expect(slab.photos.some((p) => p.side === "front")).toBe(true);
  });

  it("reads the model's own grade instead of guessing from probabilities", () => {
    expect(likelyGrade(slab)).toBe(10);
    expect(likelyGrade(pricingError)).toBe(10);
    expect(likelyGrade(cantTell)).toBeNull();
    expect(likelyGrade(running)).toBeNull();
  });
});

describe("attention list (schema 1.1)", () => {
  it("sums front-side item weights by region", () => {
    const map = attention(slab)!;
    expect(map.size).toBeGreaterThan(0);
    expect(map.get("corner_tl")).toBeCloseTo(0.18, 6);
    expect(map.get("edge_b")).toBeCloseTo(0.14, 6);
    expect(map.get("corner_br")).toBeCloseTo(0.09, 6);
    expect(map.get("edge_r")).toBeCloseTo(0.07, 6);
    expect(map.get("corner_tr")).toBeCloseTo(0.04, 6);
    expect(map.get("surface_art")).toBeCloseTo(0.03, 6);
    expect(topAttention(slab)).toEqual({ name: "corner_tl", share: 0.18 });
  });

  it("ignores the back-side items", () => {
    const map = attention(slab)!;
    expect(map.has("edge_t")).toBe(false); // only the back photo's edge_t item carries weight
    expect(map.get("surface_art")).toBeCloseTo(0.03, 6); // 0.03 front, not 0.03 + 0.11 back
  });

  it("is null when the list is empty and the photos carry no attention", () => {
    expect(attention(cantTell)).toBeNull();
  });
});

describe("pricing (schema 1.1)", () => {
  it("reads the slab example's price block and expected value", () => {
    expect(readPrice(slab)?.expected_value).toBe(98.97);
    expect(slab.price).toMatchObject({ expected_value: 98.97 });
    expect(expectedValue(slab)).toBe(98.97);
    expect(priceError(slab)).toBeNull();
  });

  it("treats { error } as a price error rather than a price", () => {
    expect(readPrice(pricingError)).toBeNull();
    expect(priceError(pricingError)).toBe("ValueError");
    expect(expectedValue(pricingError)).toBeNull();
  });

  it("has neither price nor price error while the job is still running", () => {
    expect(slab.price).toBeTruthy();
    expect(running.price ?? null).toBeNull();
    expect(readPrice(running)).toBeNull();
    expect(priceError(running)).toBeNull();
    expect(expectedValue(running)).toBeNull();
  });
});

describe("ValuePanel with a pricing error", () => {
  it("says pricing is unavailable but still shows the grade odds", () => {
    window.matchMedia = vi.fn().mockReturnValue({ matches: true }) as unknown as typeof window.matchMedia; // no count-up
    render(createElement(ValuePanel, { doc: pricingError }));

    expect(screen.getByText("Pricing unavailable (ValueError)")).toBeTruthy();
    expect(screen.queryByText("No price yet")).toBeNull();
    expect(screen.getByText("PSA 10")).toBeTruthy();
    expect(screen.getByText("65%")).toBeTruthy();
    expect(screen.queryByText("$132.00")).toBeNull();
  });
});
