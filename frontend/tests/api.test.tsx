import { act, cleanup, render, renderHook, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import example from "../fixtures/example-miraidon.json";
import lot from "../fixtures/example-ebay-lot.json";
import { api, ApiError } from "../src/api/client";
import type { JobResult } from "../src/api/types";
import { useJob } from "../src/api/useJob";
import { ValuePanel } from "../src/components/ValuePanel";

const done = example as unknown as JobResult;
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("api client", () => {
  it("turns an API error body into a readable message with its code", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ error: "unknown_card", detail: "x" }, 400));
    const err = await api.submitPhotos("sv01-999", [new File(["x"], "a.jpg")]).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("unknown_card");
    expect(err.message).toMatch(/isn't one of the 93 cards/);
  });

  it("sends photos as multipart with card_id and repeated photos parts", async () => {
    const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ job_id: "a", status_url: "/v1/jobs/a" }, 202));
    await api.submitPhotos("sv01-253", [new File(["1"], "front.jpg"), new File(["2"], "back.jpg")]);
    const [url, init] = fetch.mock.calls[0];
    const body = init!.body as FormData;
    expect(url).toBe("/v1/jobs");
    expect(body.get("card_id")).toBe("sv01-253");
    expect(body.getAll("photos").map((f) => (f as File).name)).toEqual(["front.jpg", "back.jpg"]);
  });

  it("reports an unreachable service as offline", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(api.health()).rejects.toMatchObject({ code: "offline" });
  });
});

describe("useJob", () => {
  beforeEach(() => vi.useFakeTimers());

  it("polls every second and stops once the job is done", async () => {
    const running = { ...done, job: { ...done.job, status: "running", step: "registered" }, grade: null };
    const fetch = vi
      .spyOn(globalThis, "fetch")
      .mockImplementationOnce(async () => json(running))
      .mockImplementation(async () => json(done));

    const { result } = renderHook(() => useJob("abc"));
    await act(async () => {});
    expect(result.current.doc?.job.status).toBe("running");

    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(result.current.doc?.job.status).toBe("done");

    await act(async () => vi.advanceTimersByTimeAsync(5000));
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("gives up straight away on an unknown job", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ error: "not_found" }, 404));
    const { result } = renderHook(() => useJob("nope"));
    await act(async () => {});
    expect(result.current.error?.code).toBe("not_found");
  });
});

describe("ValuePanel", () => {
  it("shows the expected value, every grade's chance, and the model's accuracy", () => {
    render(<ValuePanel doc={done} />);
    expect(screen.getByText("Expected value if graded")).toBeTruthy();
    expect(screen.getByText("47%")).toBeTruthy();
    expect(screen.getByText("$312.00")).toBeTruthy();
    expect(screen.getByText("43%")).toBeTruthy(); // exact accuracy, shown next to the grade
  });

  it("still shows grade odds when pricing isn't connected", () => {
    const v1 = structuredClone(done);
    delete v1.price;
    render(<ValuePanel doc={v1} />);
    expect(screen.getByText("No price yet")).toBeTruthy();
    expect(screen.getByText(/pricing model isn't connected/)).toBeTruthy();
    expect(screen.getByText("36%")).toBeTruthy();
  });

  it("explains a can't-tell result instead of showing a number", () => {
    render(<ValuePanel doc={lot as unknown as JobResult} />);
    expect(screen.getByText("Can't tell from these photos")).toBeTruthy();
    expect(screen.getByText(/lot of several cards/)).toBeTruthy();
    expect(screen.queryByText(/\$/)).toBeNull();
  });
});
