import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { snapshotAt, STEP_DONE_AT_S } from "../mock/snapshot";
import { REGION_NAMES, STEPS, type JobResult } from "../src/api/types";

const FIXTURES = join(__dirname, "..", "fixtures");
const results = readdirSync(FIXTURES)
  .filter((f) => f.endsWith(".json") && f !== "cards.json")
  .map((f) => [f, JSON.parse(readFileSync(join(FIXTURES, f), "utf8")) as JobResult] as const);

const TOP_KEYS = ["schema_version", "job", "card", "photos", "centering", "grade", "warnings"];

describe("fixtures", () => {
  it.each(results)("%s has the v1 result shape", (_, doc) => {
    for (const k of TOP_KEYS) expect(doc).toHaveProperty(k);
    expect(doc.schema_version).toBe("1");
    expect(doc.grade?.experimental).toBe(true);
    for (const p of doc.photos) expect(p.regions.map((r) => r.name)).toEqual([...REGION_NAMES]);
    const g = doc.grade!;
    if (g.p8 != null) expect(g.p8 + g.p9! + g.p10!).toBeCloseTo(1, 6);
  });
});

describe("mock job replay", () => {
  const final = results.find(([f]) => f === "example-miraidon.json")![1];
  const at = (s: keyof typeof STEP_DONE_AT_S) => snapshotAt(final, STEP_DONE_AT_S[s]);

  it("starts queued with every section empty", () => {
    const s = snapshotAt(final, 0);
    expect(s.job).toMatchObject({ status: "queued", step: null, attempts: 0 });
    expect(s).toMatchObject({ card: null, photos: [], centering: null, grade: null, warnings: [] });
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

  it("only reports timings for finished steps", () => {
    expect(Object.keys(at("regions").job.timings_s).sort()).toEqual(["centering", "fetched", "regions", "registered"]);
    expect(STEPS.every((s) => s in final.job.timings_s)).toBe(true);
  });
});
