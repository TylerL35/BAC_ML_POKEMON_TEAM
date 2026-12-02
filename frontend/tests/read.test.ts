import { describe, expect, it } from "vitest";
import example from "../fixtures/example-miraidon.json";
import lot from "../fixtures/example-ebay-lot.json";
import type { JobResult } from "../src/api/types";
import { attention, expectedValue, frontPhoto, likelyGrade, reasonText, stepsDone, toRegionName, topAttention } from "../src/lib/read";

const done = example as unknown as JobResult;
const cantTell = lot as unknown as JobResult;
const clone = (d: JobResult): JobResult => structuredClone(d);

describe("expectedValue", () => {
  it("uses the pricing function's expected_value when present", () => {
    expect(expectedValue(done)).toBe(done.price!.expected_value);
  });

  it("weights per-grade prices by probability when expected_value is missing", () => {
    const d = clone(done);
    d.price!.expected_value = null;
    expect(expectedValue(d)).toBeCloseTo(0.17 * 58 + 0.47 * 96.5 + 0.36 * 312, 6);
  });

  it("is null when the grader has no price block (schema v1) or the card has no price", () => {
    const v1 = clone(done);
    delete v1.price;
    expect(expectedValue(v1)).toBeNull();
    expect(expectedValue(cantTell)).toBeNull();
  });
});

describe("attention", () => {
  it("reads per-region attention from front photos and finds the hottest region", () => {
    expect(topAttention(done)).toEqual({ name: "corner_bl", share: 0.24 });
  });

  it("prefers grade.attention and maps the pricing team's region names", () => {
    const d = clone(done);
    d.grade!.attention = { "front.edge_top": 0.3, edge_left: 0.1, "back.corner_tl": 0.9 };
    const map = attention(d)!;
    expect(map.get("edge_t")).toBe(0.3);
    expect(map.get("edge_l")).toBe(0.1);
    expect(map.has("corner_tl")).toBe(false); // back-side attention is not drawn on the front
  });

  it("is null when the result carries no attention", () => {
    const d = clone(done);
    for (const p of d.photos) for (const r of p.regions) delete r.attention;
    expect(attention(d)).toBeNull();
  });

  it("normalises region names", () => {
    expect(toRegionName("edge_bottom")).toBe("edge_b");
    expect(toRegionName("front.surface_art")).toBe("surface_art");
    expect(toRegionName("nonsense")).toBeNull();
  });
});

describe("reading a result", () => {
  it("picks the most likely grade from the probabilities", () => {
    expect(likelyGrade(done)).toBe(9);
  });

  it("uses the registered front photo for the card stage", () => {
    expect(frontPhoto(done)?.index).toBe(0);
    expect(frontPhoto(cantTell)?.photo.registered).toBe(false);
  });

  it("counts completed steps; a done job counts all five", () => {
    expect(stepsDone(done)).toBe(5);
    const d = clone(done);
    d.job.status = "running";
    d.job.step = "registered";
    expect(stepsDone(d)).toBe(2);
    d.job.status = "queued";
    d.job.step = null;
    expect(stepsDone(d)).toBe(0);
  });

  it("turns API reason codes into plain English", () => {
    expect(reasonText("cut_off")).toBe("card is cut off by the frame");
    expect(reasonText("glare 12%")).toBe("glare (12%)");
    expect(reasonText("some_new_code")).toBe("some new code");
    expect(reasonText(null)).toBeNull();
  });
});
