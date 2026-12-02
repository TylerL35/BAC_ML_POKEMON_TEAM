// Dev-only stand-in for the grading service (`npm run dev:mock`), so the frontend can be built and
// demoed without Docker or models. It replays the result files in fixtures/ (the grader's own examples
// in fixtures/grader/examples/, plus ours) one step at a time, the same way the real service fills a
// job in. Pictures come from fixtures/files/<name> when present (gitignored), otherwise a placeholder.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { join } from "node:path";
import type { Plugin } from "vite";
import { snapshotAt } from "./snapshot.ts";
import type { JobResult } from "../src/api/types.ts";

const FIXTURES = join(import.meta.dirname, "..", "fixtures");
const RESULT_DIRS = [join(FIXTURES, "grader", "examples"), FIXTURES];

export interface Fixture {
  /** File name without .json; `?job=<name>` opens it. The grader's examples share one job.id, so ids can't be used. */
  name: string;
  doc: JobResult;
}

export function loadResults(): Fixture[] {
  return RESULT_DIRS.flatMap((dir) =>
    readdirSync(dir)
      .filter((f) => f.endsWith(".json") && f !== "cards.json")
      .map((f) => ({ name: f.slice(0, -5), doc: JSON.parse(readFileSync(join(dir, f), "utf8")) as JobResult })),
  ).filter(({ doc }) => doc.schema_version && doc.job);
}

// Which fixture a new mock job plays: a finished, priced one when there is a choice.
const rank = ({ doc }: Fixture) =>
  (doc.job.status === "done" ? 0 : 4) + (doc.grade?.can_tell ? 0 : 2) + (doc.price && !("error" in doc.price) ? 0 : 1);

export function pickFixture(results: Fixture[], input: { ebay: boolean; cardId: string | null }): Fixture | undefined {
  const byRank = [...results].sort((a, b) => rank(a) - rank(b));
  return (
    byRank.find(({ doc }) => (input.ebay ? doc.job.input.kind === "ebay" : doc.job.input.card_id === input.cardId)) ??
    byRank.find(({ doc }) => doc.job.input.kind === (input.ebay ? "ebay" : "photos")) ??
    byRank[0]
  );
}

const send = (res: ServerResponse, status: number, body: unknown) => {
  res.statusCode = status;
  res.setHeader("content-type", "application/json");
  res.end(JSON.stringify(body));
};

function placeholder(name: string): string {
  const region = /_region_(\w+)\.jpg$/.exec(name)?.[1];
  const label = region ? region.replace("_", " ") : name.replace(/^p\d+_|\.jpg$/g, "");
  // Neutral stand-in so the mock never brings colour or type of its own into the design.
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 630 880" width="630" height="880">
  <rect width="630" height="880" rx="30" fill="#d9dee2"/>
  <rect x="30" y="30" width="570" height="820" rx="12" fill="#b9c1c7"/>
  <rect x="64" y="120" width="502" height="370" rx="4" fill="#cfd5da"/>
  <text x="315" y="640" font-family="Helvetica, Arial, sans-serif" font-size="34" text-anchor="middle" fill="#5c6670">mock · ${label}</text>
</svg>`;
}

interface MockJob {
  doc: JobResult;
  started: number;
}

export function cardlabMock(): Plugin {
  const jobs = new Map<string, MockJob>();
  let counter = 0;

  return {
    name: "cardlab-mock",
    configureServer(server) {
      server.middlewares.use(async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
        const url = new URL(req.url ?? "/", "http://mock");
        const path = url.pathname;
        if (!path.startsWith("/v1/")) return next();
        const results = loadResults();

        if (path === "/v1/health") {
          return send(res, 200, { service: "cardlab (mock)", schema_version: "1.1", bundle_id: "mock-fixtures", model: "mock", ebay_input: true });
        }
        if (path === "/v1/cards") {
          return send(res, 200, JSON.parse(readFileSync(join(FIXTURES, "cards.json"), "utf8")));
        }

        let m = /^\/v1\/cards\/([^/]+)\/reference$/.exec(path);
        if (m) return servePicture(res, `reference_${m[1]}.webp`, m[1]);

        if (path === "/v1/jobs" && req.method === "POST") {
          const isJson = (req.headers["content-type"] ?? "").includes("application/json");
          const body = await readBody(req);
          // Pick the fixture that matches the input kind (and card, for photos).
          const cardId = isJson ? null : /name="card_id"\r\n\r\n([^\r]+)/.exec(body)?.[1] ?? null;
          const pick = pickFixture(results, { ebay: isJson, cardId });
          if (!pick) return send(res, 500, { error: "no_fixtures", detail: "add a result JSON to fixtures/" });
          const id = `mock${(++counter).toString().padStart(4, "0")}${Date.now().toString(16)}`;
          jobs.set(id, { doc: pick.doc, started: Date.now() });
          return send(res, 202, { job_id: id, status_url: `/v1/jobs/${id}` });
        }

        m = /^\/v1\/jobs\/([^/]+)\/files\/([^/]+)$/.exec(path);
        if (m) {
          if (!/^p\d+_[\w]+\.jpg$/.test(m[2])) return send(res, 404, { error: "not_found" });
          return servePicture(res, m[2], m[1]);
        }

        m = /^\/v1\/jobs\/([^/]+)$/.exec(path);
        if (m) {
          const live = jobs.get(m[1]);
          if (live) {
            const elapsed = (Date.now() - live.started) / 1000;
            const snap = snapshotAt(live.doc, elapsed);
            return send(res, 200, { ...snap, job: { ...snap.job, id: m[1] } });
          }
          // A fixture's file name opens it as-is (like reopening an old job); `running` stays mid-flight.
          const saved = results.find((f) => f.name === m![1]);
          return saved ? send(res, 200, saved.doc) : send(res, 404, { error: "not_found" });
        }
        return send(res, 404, { error: "not_found" });
      });
      server.config.logger.info("  cardlab mock API on /v1 (replaying fixtures/*.json)", { timestamp: false });
    },
  };
}

function servePicture(res: ServerResponse, name: string, scope: string) {
  for (const candidate of [join(FIXTURES, "files", scope, name), join(FIXTURES, "files", name)]) {
    if (existsSync(candidate)) {
      res.setHeader("content-type", name.endsWith(".webp") ? "image/webp" : "image/jpeg");
      return res.end(readFileSync(candidate));
    }
  }
  res.setHeader("content-type", "image/svg+xml");
  res.end(placeholder(name));
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("latin1")));
  });
}
