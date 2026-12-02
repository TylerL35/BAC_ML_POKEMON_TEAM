import Ajv2020 from "ajv/dist/2020";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { REGION_BOX, drawJobFile } from "../mock/pictures";
import { asCard, loadResults, pickFixture } from "../mock/server";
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

describe("mock re-labels the result as the picked card", () => {
  const slab = fixtures.find((f) => f.name === "done-slab-price")!.doc;

  it("swaps in the picked card's id, number and name, and leaves the fixture untouched", () => {
    const doc = asCard(slab, "sv01-253");
    expect(doc.card).toMatchObject({ id: "sv01-253", number: "253", name: "Miraidon ex", in_scope: true });
    expect(doc.job.input.card_id).toBe("sv01-253");
    expect(slab.card!.id).toBe("sv01-001");
    expect(validate(doc)).toBe(true);
  });

  it("keeps eBay results and unknown cards as they are", () => {
    const lot = fixtures.find((f) => f.name === "example-ebay-lot")!.doc;
    expect(asCard(lot, "sv01-253")).toBe(lot);
    expect(asCard(slab, "sv01-999")).toBe(slab);
  });
});

describe("mock pictures", () => {
  const slab = fixtures.find((f) => f.name === "done-slab-price")!.doc;
  const picture = Buffer.from("not really a webp");
  const viewBox = (svg: string) => /viewBox="([^"]+)"/.exec(svg)![1].split(" ").map(Number);

  it("crops each close-up with the grader's geometry (corners 0.14 H, edges 0.06 H, surface 60%)", () => {
    expect(viewBox(drawJobFile("p0_region_corner_tl.jpg", slab, picture)!)).toEqual([-61.6, -61.6, 123.2, 123.2]);
    expect(viewBox(drawJobFile("p0_region_edge_r.jpg", slab, picture)!)).toEqual([603.6, 0, 52.8, 880]);
    expect(viewBox(drawJobFile("p0_region_surface_art.jpg", slab, picture)!)).toEqual(REGION_BOX.surface_art);
  });

  it("draws the front from the card picture and the back as a stand-in", () => {
    expect(drawJobFile("p0_canon.jpg", slab, picture)).toContain("data:image/webp;base64,");
    expect(drawJobFile("p0_canon.jpg", slab, Buffer.from("\x89PNG....", "latin1"))).toContain("data:image/png;base64,");
    expect(drawJobFile("p1_canon.jpg", slab, picture)).not.toContain("data:image/webp");
    expect(drawJobFile("p1_canon.jpg", slab, picture)).toContain("card back (mock)");
  });

  it("puts the measured borders on the centering picture and the attention on the overlay", () => {
    expect(drawJobFile("p0_centering.jpg", slab, picture)).toContain('x1="40"'); // left border 4.0 mm
    expect((drawJobFile("p0_attention.jpg", slab, picture)!.match(/<ellipse/g) ?? []).length).toBe(6); // front entries
  });

  it("refuses names the grader wouldn't write", () => {
    expect(drawJobFile("../secret.jpg", slab, picture)).toBeNull();
    expect(drawJobFile("p0_region_nope.jpg", slab, picture)).toBeNull();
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
