// Dev-only stand-in for the grading service (`npm run dev:mock`), so the frontend can be built and
// demoed without Docker or models. It replays the result files in fixtures/ (the grader's own examples
// in fixtures/grader/examples/, plus ours) one step at a time, the same way the real service fills a
// job in, re-labelled as the card the user picked. Pictures are drawn from that card's real picture
// (see pictures.ts); a file in fixtures/files/<name> (git-ignored) is served instead when present.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { join } from "node:path";
import type { Plugin } from "vite";
import { cardPicture, drawJobFile, drawReference, imageType } from "./pictures.ts";
import { snapshotAt } from "./snapshot.ts";
import { ROSTER, rosterEntries } from "../src/lib/roster.ts";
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
      .filter((f) => f.endsWith(".json"))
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

/** The fixture's result, re-labelled as `cardId` so the page shows the card that was picked. */
export function asCard(doc: JobResult, cardId: string | null): JobResult {
  const card = ROSTER.find((c) => c.card_id === cardId);
  if (!card || doc.job.input.kind !== "photos") return doc;
  const out = structuredClone(doc);
  out.job.input.card_id = card.card_id;
  out.card = {
    id: card.card_id,
    number: card.number,
    name: card.name,
    in_scope: true,
    title_other_set: false,
    warning: null,
    resolved_by: "card_id",
  };
  return out;
}

const send = (res: ServerResponse, status: number, body: unknown) => {
  res.statusCode = status;
  res.setHeader("content-type", "application/json");
  res.end(JSON.stringify(body));
};

const sendSvg = (res: ServerResponse, body: string) => {
  res.setHeader("content-type", "image/svg+xml");
  res.setHeader("cache-control", "no-store");
  res.end(body);
};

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
        // A job is either one submitted to this mock, or a result file opened by its file name.
        const findDoc = (id: string): JobResult | null => {
          const live = jobs.get(id);
          if (live) return live.doc;
          const saved = results.find((f) => f.name === id);
          return saved ? { ...saved.doc, job: { ...saved.doc.job, id } } : null;
        };

        if (path === "/v1/health") {
          return send(res, 200, { service: "cardlab (mock)", schema_version: "1.1", bundle_id: "mock-fixtures", model: "mock", ebay_input: true });
        }
        if (path === "/v1/cards") return send(res, 200, rosterEntries());

        let m = /^\/v1\/cards\/([^/]+)\/reference$/.exec(path);
        if (m) {
          const picture = await cardPicture(decodeURIComponent(m[1]));
          if (picture) {
            res.setHeader("content-type", imageType(picture));
            return res.end(picture);
          }
          return sendSvg(res, drawReference(null));
        }

        if (path === "/v1/jobs" && req.method === "POST") {
          const isJson = (req.headers["content-type"] ?? "").includes("application/json");
          const body = await readBody(req);
          const cardId = isJson ? null : /name="card_id"\r\n\r\n([^\r]+)/.exec(body)?.[1] ?? null;
          if (cardId && !ROSTER.some((c) => c.card_id === cardId)) {
            return send(res, 400, { error: "unknown_card", detail: cardId });
          }
          const pick = pickFixture(results, { ebay: isJson, cardId });
          if (!pick) return send(res, 500, { error: "no_fixtures", detail: "add a result JSON to fixtures/" });
          const id = `mock${(++counter).toString().padStart(4, "0")}${Date.now().toString(16)}`;
          jobs.set(id, { doc: asCard(pick.doc, cardId), started: Date.now() });
          return send(res, 202, { job_id: id, status_url: `/v1/jobs/${id}` });
        }

        m = /^\/v1\/jobs\/([^/]+)\/files\/([^/]+)$/.exec(path);
        if (m) {
          const [, jobId, name] = m;
          for (const file of [join(FIXTURES, "files", jobId, name), join(FIXTURES, "files", name)]) {
            if (/^p\d+_\w+\.jpg$/.test(name) && existsSync(file)) {
              res.setHeader("content-type", "image/jpeg");
              return res.end(readFileSync(file));
            }
          }
          const doc = findDoc(jobId);
          const cardId = doc?.card?.id ?? doc?.job.input.card_id ?? null;
          const drawn = drawJobFile(name, doc, cardId ? await cardPicture(cardId) : null);
          return drawn ? sendSvg(res, drawn) : send(res, 404, { error: "not_found" });
        }

        m = /^\/v1\/jobs\/([^/]+)$/.exec(path);
        if (m) {
          const live = jobs.get(m[1]);
          if (live) {
            const elapsed = (Date.now() - live.started) / 1000;
            const snap = snapshotAt(live.doc, elapsed);
            return send(res, 200, { ...snap, job: { ...snap.job, id: m[1] } });
          }
          // A result file's name opens it as-is (like reopening an old job); `running` stays mid-flight.
          const saved = findDoc(m[1]);
          return saved ? send(res, 200, saved) : send(res, 404, { error: "not_found" });
        }
        return send(res, 404, { error: "not_found" });
      });
      server.config.logger.info("  cardlab mock API on /v1 (replaying fixtures/*.json)", { timestamp: false });
    },
  };
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("latin1")));
  });
}
