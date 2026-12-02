import { describe, expect, it } from "vitest";
import cantTellEx from "../fixtures/grader/examples/done-cant-tell.json";
import pricingErrorEx from "../fixtures/grader/examples/done-pricing-error.json";
import slabPriceEx from "../fixtures/grader/examples/done-slab-price.json";
import type { JobResult } from "../src/api/types";
import { ago, clearRecent, readRecent, removeRecent, saveRecent, summarize } from "../src/lib/recent";
import { buyRange, GRADING_FEE, gradingVerdict } from "../src/lib/verdict";

const slab = slabPriceEx as unknown as JobResult;
const withRaw = (raw: unknown): JobResult => {
  const d = structuredClone(slab);
  (d.price as Record<string, unknown>).price_raw = raw;
  return d;
};

describe("buy-price range", () => {
  it("is the expected value minus the $25 grading fee, +/-10%", () => {
    const r = buyRange(slab)!;
    expect(GRADING_FEE).toBe(25);
    expect(r.ev).toBe(98.97);
    expect(r.net).toBeCloseTo(73.97, 6);
    expect(r.low).toBeCloseTo(66.573, 3);
    expect(r.high).toBeCloseTo(81.367, 3);
    expect(r.currency).toBe("USD");
  });

  it("is absent without an expected value (pricing failed, can't tell)", () => {
    expect(buyRange(pricingErrorEx as unknown as JobResult)).toBeNull();
    expect(buyRange(cantTellEx as unknown as JobResult)).toBeNull();
  });

  it("reports a non-positive net when grading costs more than the graded value", () => {
    const d = structuredClone(slab);
    (d.price as Record<string, unknown>).expected_value = 20;
    expect(buyRange(d)!.net).toBe(-5);
  });
});

describe("worth grading?", () => {
  it("waits for the pricing team's ungraded price", () => {
    expect(gradingVerdict(slab)).toBeNull();
    expect(gradingVerdict(withRaw(null))).toBeNull();
    expect(gradingVerdict(withRaw("30"))).toBeNull();
  });

  it("compares the net graded value to the raw price, with +/-10% of raw as 'about even'", () => {
    // net is 73.97
    expect(gradingVerdict(withRaw(40))).toMatchObject({ kind: "worth", raw: 40 });
    expect(gradingVerdict(withRaw(40))!.gain).toBeCloseTo(33.97, 6);
    expect(gradingVerdict(withRaw(70))!.kind).toBe("even"); // gain 3.97 is within 7
    expect(gradingVerdict(withRaw(90))!.kind).toBe("not"); // gain -16.03 is beyond -9
  });
});

describe("recent results", () => {
  it("saves new results at the top and updates old ones in place", () => {
    clearRecent();
    saveRecent({ ...summarize(slab, null), id: "a", status: "running", grade: null });
    saveRecent({ ...summarize(slab, null), id: "b" });
    expect(readRecent().map((j) => j.id)).toEqual(["b", "a"]);
    const first = readRecent()[1].savedAt;
    saveRecent({ ...summarize(slab, null), id: "a" }); // "a" finished: same spot, same first-seen time
    expect(readRecent().map((j) => j.id)).toEqual(["b", "a"]);
    expect(readRecent()[1].savedAt).toBe(first);
    expect(readRecent()[1]).toMatchObject({ name: "Sprigatito", grade: 10, ev: 98.97, canTell: true, status: "done" });
    removeRecent("a");
    expect(readRecent().map((j) => j.id)).toEqual(["b"]);
  });

  it("survives a corrupted store", () => {
    localStorage.setItem("cardlab.recent.v1", "{not json");
    expect(readRecent()).toEqual([]);
  });

  it("says how long ago", () => {
    const now = 1_000_000_000;
    expect(ago(now - 10_000, now)).toBe("just now");
    expect(ago(now - 5 * 60_000, now)).toBe("5 min ago");
    expect(ago(now - 3 * 3_600_000, now)).toBe("3 h ago");
    expect(ago(now - 2 * 86_400_000, now)).toBe("2 days ago");
  });
});
