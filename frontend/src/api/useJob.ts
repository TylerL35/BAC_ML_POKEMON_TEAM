import { useEffect, useState } from "react";
import { api, ApiError } from "./client";
import type { JobResult } from "./types";

const POLL_MS = 1000; // the API asks for one read per second
const MAX_NETWORK_RETRIES = 5;

export const isFinished = (doc: JobResult | null) => doc?.job.status === "done" || doc?.job.status === "failed";

/** Polls GET /v1/jobs/{id} every second until the job is done or failed. */
export function useJob(jobId: string | null): { doc: JobResult | null; error: ApiError | null } {
  const [doc, setDoc] = useState<JobResult | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    setDoc(null);
    setError(null);
    if (!jobId) return;

    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let misses = 0;

    const tick = async () => {
      try {
        const next = await api.job(jobId, ctrl.signal);
        if (ctrl.signal.aborted) return;
        misses = 0;
        setDoc(next);
        setError(null);
        if (!isFinished(next)) timer = setTimeout(tick, POLL_MS);
      } catch (e) {
        if (ctrl.signal.aborted) return;
        const err = e instanceof ApiError ? e : new ApiError("unknown", 0, String(e));
        // A 404 is final; a dropped connection gets a few retries before we give up.
        if (err.status === 404 || ++misses > MAX_NETWORK_RETRIES) setError(err);
        else timer = setTimeout(tick, POLL_MS * misses);
      }
    };
    tick();

    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [jobId]);

  return { doc, error };
}
