import { describe, expect, it } from "vitest";
import lotEx from "../fixtures/example-ebay-lot.json";
import cantTellEx from "../fixtures/grader/examples/done-cant-tell.json";
import pricingErrorEx from "../fixtures/grader/examples/done-pricing-error.json";
import slabPriceEx from "../fixtures/grader/examples/done-slab-price.json";
import runningEx from "../fixtures/grader/examples/running.json";
import type { JobResult } from "../src/api/types";
import {
  attentionImage,
  attentionLabel,
  attentionOn,
  frontPhoto,
  likelyGrade,
  priceState,
  reasonText,
  stepsDone,
  topAttention,
} from "../src/lib/read";

// The grader's example results, exactly as sent (fixtures/grader/examples/).
const slab = slabPriceEx as unknown as JobResult;
const pricingError = pricingErrorEx as unknown as JobResult;
const cantTell = cantTellEx as unknown as JobResult;
const running = runningEx as unknown as JobResult;
const clone = (d: JobResult): JobResult => structuredClone(d);

describe("priceState", () => {
  it("reads a filled price and its expected value", () => {
    const s = priceState(slab);
    expect(s.kind).toBe("priced");
    if (s.kind === "priced") {
      expect(s.ev).toBe(98.97);
      expect(s.price).toMatchObject({ price_psa8: 21.5, price_psa9: 45, price_psa10: 132, currency: "USD", as_of: "2026-12-01" });
    }
  });

  it("reports a pricing failure by its exception type", () => {
    expect(priceState(pricingError)).toEqual({ kind: "error", error: "ValueError" });
  });

  it("is 'none' when nothing was priced (can't tell, still running)", () => {
    expect(priceState(cantTell)).toEqual({ kind: "none" });
    expect(priceState(running)).toEqual({ kind: "none" });
  });

  it("treats a null or missing expected_value as unknown and never recomputes it", () => {
    const d = clone(slab);
    d.price = { ...(d.price as object), expected_value: null, reason: "stale" } as JobResult["price"];
    expect(priceState(d)).toMatchObject({ kind: "no_data", reason: "stale" });

    const bug = clone(slab);
    bug.price = { price_psa10: 132 } as unknown as JobResult["price"]; // the contract calls this a pricing bug
    expect(priceState(bug).kind).toBe("no_data");
  });
});

describe("grade", () => {
  it("uses GraderNet's decision in grade.grade, not the probabilities' argmax", () => {
    expect(likelyGrade(slab)).toBe(10);
    const d = clone(slab);
    d.grade!.grade = 9; // argmax(p + beta) can differ from argmax(p)
    expect(likelyGrade(d)).toBe(9);
  });

  it("is null when the grader can't tell or hasn't graded yet", () => {
    expect(likelyGrade(cantTell)).toBeNull();
    expect(likelyGrade(running)).toBeNull();
  });

  it("falls back to the rounded score only for the old grader", () => {
    const d = clone(slab);
    Object.assign(d.grade!, { model_kind: "gbm", grade: null, score: 9.4 });
    expect(likelyGrade(d)).toBe(9);
    Object.assign(d.grade!, { model_kind: "gradernet" });
    expect(likelyGrade(d)).toBeNull();
  });
});

describe("attention", () => {
  it("finds the region that weighed most, with its side", () => {
    const top = topAttention(slab)!;
    expect(top).toMatchObject({ photo_index: 0, region: "corner_tl", weight: 0.18 });
    expect(attentionLabel(top)).toBe("front top-left corner");
  });

  it("splits weights by photo, so the back's surface isn't drawn on the front", () => {
    const front = attentionOn(slab, 0)!;
    expect(front.get("corner_tl")).toBe(0.18);
    expect(front.get("edge_b")).toBe(0.14);
    expect(front.get("surface_art")).toBe(0.03);
    const back = attentionOn(slab, 1)!;
    expect(back.get("surface_art")).toBe(0.11);
    expect(back.get("edge_t")).toBe(0.05);
  });

  it("sorts heaviest first even if the list arrives unsorted", () => {
    const d = clone(slab);
    d.grade!.attention.reverse();
    expect(topAttention(d)?.weight).toBe(0.18);
  });

  it("is empty for a result without attention (old grader, can't tell)", () => {
    expect(topAttention(cantTell)).toBeNull();
    expect(attentionOn(cantTell, 0)).toBeNull();
    expect(attentionImage(cantTell)).toBeNull();
  });

  it("knows which photo the grader's overlay picture belongs to", () => {
    expect(attentionImage(slab)).toEqual({ name: "p0_attention.jpg", photoIndex: 0 });
  });
});

describe("reading a result", () => {
  it("uses the registered front photo for the card stage", () => {
    expect(frontPhoto(slab)?.index).toBe(0);
    expect(frontPhoto(cantTell)?.photo.registered).toBe(false);
    expect(frontPhoto(lotEx as unknown as JobResult)?.photo.registered).toBe(false);
  });

  it("counts completed steps; a done job counts all five", () => {
    expect(stepsDone(slab)).toBe(5);
    expect(stepsDone(running)).toBe(4); // step "regions" is the 4th of 5
    const d = clone(running);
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
