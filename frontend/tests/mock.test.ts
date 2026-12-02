import Ajv2020 from "ajv/dist/2020";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { loadResults, pickFixture } from "../mock/server";
import { snapshotAt, STEP_DONE_AT_S } from "../mock/snapshot";
import { STEPS, type JobResult } from "../src/api/types";

const FIXTURES = join(__dirname, "..", "fixtures");
const fixtures = loadResults();
const results = fixtures.map(({ name, doc }) => [name, doc] as const);
const schema = JSON.parse(readFileSync(join(FIXTURES, "grader", "result-v1.schema.json"), "utf8"));
const validate = new Ajv2020({ allErrors: true, strict: false }).compile(schema);

const TOP_KEYS = ["schema_version", "job", "card", "photos", "centering", "grade", "price", "warnings"];

describe("fixtures", () => {
  it("include all four of the grader's examples", () => {
    expect(fixtures.map((f) => f.name)).toEqual(
      expect.arrayContaining(["done-slab-price", "done-cant-tell", "running", "done-pricing-error"]),
    );
  });

  it.each(results)("%s is valid against the grader's result schema 1.1", (_, doc) => {
    const ok = validate(doc);
    expect(validate.errors ?? []).toEqual([]);
    expect(ok).toBe(true);
    const g = doc.grade;
    if (g?.p8 != null) expect(g.p8 + g.p9! + g.p10!).toBeCloseTo(1, 6);
  });
});

describe("mock job picking", () => {
  it("plays the grader's priced example for its card, and our lot for eBay links", () => {
    expect(pickFixture(fixtures, { ebay: false, cardId: "sv01-001" })?.name).toBe("done-slab-price");
    expect(pickFixture(fixtures, { ebay: false, cardId: "sv01-253" })?.name).toBe("example-miraidon");
    expect(pickFixture(fixtures, { ebay: true, cardId: null })?.name).toBe("example-ebay-lot");
  });
});

describe("mock job replay", () => {
  const final = results.find(([f]) => f === "done-slab-price")![1] as JobResult;
  const at = (s: keyof typeof STEP_DONE_AT_S) => snapshotAt(final, STEP_DONE_AT_S[s]);

  it("starts queued with every section empty", () => {
    const s = snapshotAt(final, 0);
    expect(s.job).toMatchObject({ status: "queued", step: null, attempts: 0 });
    expect(s).toMatchObject({ card: null, photos: [], centering: null, grade: null, price: null, warnings: [] });
    for (const k of TOP_KEYS) expect(s).toHaveProperty(k);
  });

  it("fills in sections in the order docs/api/v1.md describes", () => {
    expect(at("fetched").photos).toEqual([]);

    const reg = at("registered");
    expect(reg.job.step).toBe("centering"); // centering lands together with registered
    expect(reg.card).not.toBeNull();
    expect(reg.photos[0].centering.lr).not.toBeNull();
    expect(reg.photos[0].regions).toEqual([]);
    expect(reg.centering).toBeNull();

    const regions = at("regions");
    expect(regions.photos[0].regions).toHaveLength(9);
    expect(regions.centering).not.toBeNull();
    expect(regions.grade).toBeNull();

    expect(at("graded")).toBe(final);
  });

  it("matches the grader's own running example at the regions step", () => {
    const running = results.find(([f]) => f === "running")![1];
    const mid = at("regions");
    expect(mid.job).toMatchObject({ status: running.job.status, step: running.job.step });
    expect(mid.grade).toBe(running.grade);
    expect(mid.price).toBe(running.price);
    expect(validate(mid)).toBe(true);
  });

  it("only reports timings for finished steps", () => {
    expect(Object.keys(at("regions").job.timings_s).sort()).toEqual(["centering", "fetched", "regions", "registered"]);
    expect(STEPS.every((s) => s in final.job.timings_s)).toBe(true);
  });
});
