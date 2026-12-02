import { describe, expect, it } from "vitest";
import { initialJobState, jobReducer } from "../jobMachine.ts";

describe("jobMachine state reducer", () => {
  it("transitions from idle -> running -> succeed and blocks stale progress updates once idle", () => {
    const started = jobReducer(initialJobState, {
      type: "START",
      target: "cloud",
      initialPct: 12,
      stageDetail: "Uploading...",
    });
    expect(started.phase).toBe("running");
    expect(started.processing).toBe(true);
    expect(started.activeTarget).toBe("cloud");
    expect(started.progressPct).toBe(12);

    const progressed = jobReducer(started, {
      type: "PROGRESS",
      pct: 65,
      detail: "Removing music…",
    });
    expect(progressed.progressPct).toBe(65);
    expect(progressed.stageDetail).toBe("Removing music…");

    const ticked = jobReducer(progressed, { type: "TICK_ELAPSED", elapsedSec: 4.5 });
    expect(ticked.elapsedLive).toBe(4.5);

    const done = jobReducer(ticked, { type: "SUCCEED" });
    expect(done.phase).toBe("idle");
    expect(done.processing).toBe(false);
    expect(done.activeTarget).toBeNull();
    expect(done.progressPct).toBe(100);
    expect(done.stageDetail).toBe("Done!");

    // Stale async progress callback after completion must be ignored
    const afterStale = jobReducer(done, {
      type: "PROGRESS",
      pct: 40,
      detail: "Stale progress",
    });
    expect(afterStale).toBe(done);
  });

  it("handles cloud fallback target switch, error retry flag, cancel, and clear notices", () => {
    const s1 = jobReducer(initialJobState, { type: "START", target: "cloud" });
    const s2 = jobReducer(s1, { type: "FALLBACK_NOTICE", notice: "Switched to device" });
    const s3 = jobReducer(s2, { type: "SWITCH_TARGET", target: "device", pct: 10 });
    expect(s3.activeTarget).toBe("device");
    expect(s3.fallbackNotice).toBe("Switched to device");
    expect(s3.progressPct).toBe(10);

    const failed = jobReducer(s3, {
      type: "FAIL",
      errorMsg: "Cloud quota reached",
      cloudErrorCanRetryLocal: true,
    });
    expect(failed.phase).toBe("error");
    expect(failed.processing).toBe(false);
    expect(failed.cloudErrorCanRetryLocal).toBe(true);

    const cleared = jobReducer(failed, { type: "CLEAR_NOTICES" });
    expect(cleared.phase).toBe("idle");
    expect(cleared.errorMsg).toBeNull();
    expect(cleared.fallbackNotice).toBeNull();
    expect(cleared.cloudErrorCanRetryLocal).toBe(false);

    const running = jobReducer(cleared, { type: "START", target: "device" });
    const cancelled = jobReducer(running, { type: "CANCEL" });
    expect(cancelled.phase).toBe("idle");
    expect(cancelled.processing).toBe(false);
    expect(cancelled.activeTarget).toBeNull();
  });
});
