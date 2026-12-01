// Rebuild what GET /v1/jobs/{id} returns part-way through a job, from the finished document.
// Follows the fill order in docs/api/v1.md ("How step advances").
import type { JobResult, JobStep } from "../src/api/types.ts";
import { STEPS } from "../src/api/types.ts";

/** Seconds after submission at which the mock completes each step. Centering lands with registered. */
export const STEP_DONE_AT_S: Record<JobStep, number> = {
  fetched: 1.0,
  registered: 3.0,
  centering: 3.0,
  regions: 5.5,
  graded: 8.0,
};

export const completedSteps = (elapsedS: number) => STEPS.filter((s) => elapsedS >= STEP_DONE_AT_S[s]).length;

export function snapshotAt(final: JobResult, elapsedS: number): JobResult {
  const completed = completedSteps(elapsedS);
  if (final.job.status !== "done" || completed === STEPS.length) return final;

  const has = (s: JobStep) => completed > STEPS.indexOf(s);
  const timings: Partial<Record<JobStep, number>> = {};
  for (const s of STEPS) if (has(s) && final.job.timings_s[s] != null) timings[s] = final.job.timings_s[s];

  return {
    ...final,
    job: {
      ...final.job,
      status: completed === 0 ? "queued" : "running",
      step: completed === 0 ? null : STEPS[completed - 1],
      attempts: completed === 0 ? 0 : 1,
      timings_s: timings,
    },
    card: has("registered") ? final.card : null,
    photos: has("registered") ? final.photos.map((p) => ({ ...p, regions: has("regions") ? p.regions : [] })) : [],
    centering: has("regions") ? final.centering : null,
    grade: null,
    warnings: [],
    price: null,
  };
}
