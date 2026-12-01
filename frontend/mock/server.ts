// Dev-only stand-in for the grading service (`npm run dev:mock`), so the frontend can be built and
// demoed without Docker or models. It replays the finished result files in fixtures/ one step at a
// time, the same way the real service fills a job in. Pictures come from fixtures/files/<name> when
// present (gitignored), otherwise a drawn placeholder.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { join } from "node:path";
import type { Plugin } from "vite";
import { snapshotAt } from "./snapshot.ts";
import type { JobResult } from "../src/api/types.ts";

const FIXTURES = join(import.meta.dirname, "..", "fixtures");

function loadResults(): JobResult[] {
  return readdirSync(FIXTURES)
    .filter((f) => f.endsWith(".json") && f !== "cards.json")
    .map((f) => JSON.parse(readFileSync(join(FIXTURES, f), "utf8")) as JobResult)
    .filter((doc) => doc.schema_version && doc.job);
}

const send = (res: ServerResponse, status: number, body: unknown) => {
  res.statusCode = status;
  res.setHeader("content-type", "application/json");
  res.end(JSON.stringify(body));
};

function placeholder(name: string): string {
  const region = /_region_(\w+)\.jpg$/.exec(name)?.[1];
  const label = region ? region.replace("_", " ") : name.replace(/^p\d+_|\.jpg$/g, "");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 630 880" width="630" height="880">
  <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#e9d9b8"/><stop offset=".5" stop-color="#c9b28a"/><stop offset="1" stop-color="#8f7a5a"/></linearGradient></defs>
  <rect width="630" height="880" rx="30" fill="#f4e7c8"/>
  <rect x="32" y="32" width="566" height="816" rx="14" fill="url(#g)"/>
  <rect x="70" y="130" width="490" height="360" rx="6" fill="#fbf6ea" opacity=".55"/>
  <text x="315" y="96" font-family="Georgia" font-size="34" text-anchor="middle" fill="#3b3326">placeholder</text>
  <text x="315" y="600" font-family="Georgia" font-size="40" text-anchor="middle" fill="#3b3326">${label}</text>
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
          return send(res, 200, { service: "cardlab (mock)", schema_version: "1", bundle_id: "mock-fixtures", model: "mock", ebay_input: true });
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
          const pick =
            results.find((d) => (isJson ? d.job.input.kind === "ebay" : d.job.input.card_id === cardId)) ??
            results.find((d) => d.job.input.kind === (isJson ? "ebay" : "photos")) ??
            results[0];
          if (!pick) return send(res, 500, { error: "no_fixtures", detail: "add a result JSON to fixtures/" });
          const id = `mock${(++counter).toString().padStart(4, "0")}${Date.now().toString(16)}`;
          jobs.set(id, { doc: pick, started: Date.now() });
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
          // A fixture's own id opens its finished result directly (like reopening an old job).
          const saved = results.find((d) => d.job.id === m![1]);
          return saved ? send(res, 200, saved) : send(res, 404, { error: "not_found" });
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
