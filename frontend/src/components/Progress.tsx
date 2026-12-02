import type { ApiError } from "../api/client";
import { STEPS, type JobResult } from "../api/types";
import { seconds } from "../lib/format";
import { failText, stepLabel, stepsDone } from "../lib/read";

const STEP_HINT = {
  fetched: "Photos received",
  registered: "Card located and flattened",
  centering: "Border widths measured",
  regions: "Corners, edges and surface cut out",
  graded: "Grade estimated",
} as const;

export function Progress({ doc, error }: { doc: JobResult | null; error: ApiError | null }) {
  const done = stepsDone(doc);
  const status = doc?.job.status ?? "queued";
  const failed = status === "failed";
  if (status === "done" && !error) return null; // the result speaks for itself once graded

  return (
    <section className="progress" aria-live="polite">
      <ol>
        {STEPS.map((s, i) => {
          const state = i < done ? "done" : i === done ? (failed ? "fail" : "now") : "todo";
          return (
            <li key={s} className={`step step-${state}`}>
              <span className="step-mark" aria-hidden />
              <span className="step-name">{stepLabel(s)}</span>
              <span className="step-hint">{state === "fail" ? "Stopped here" : STEP_HINT[s]}</span>
              <span className="step-time mono">{seconds(doc?.job.timings_s[s])}</span>
            </li>
          );
        })}
      </ol>
      <p className="progress-status">
        {failed
          ? failText(doc?.job.reason ?? null) + " Whatever was measured is shown below."
          : error
            ? `Lost contact with the grading service: ${error.message}`
            : status === "queued"
              ? "Waiting in line…"
              : "Grading… this can take up to a minute on a laptop."}
      </p>
    </section>
  );
}
