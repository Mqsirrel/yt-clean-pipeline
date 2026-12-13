export type JobTarget = "device" | "cloud";

interface JobStateBase {
  progressPct: number;
  stageDetail: string;
  elapsedLive: number;
  fallbackNotice: string | null;
}

export type JobState =
  | (JobStateBase & {
      phase: "idle";
      processing: false;
      activeTarget: null;
      errorMsg: null;
      cloudErrorCanRetryLocal: false;
    })
  | (JobStateBase & {
      phase: "running";
      processing: true;
      activeTarget: JobTarget;
      errorMsg: null;
      cloudErrorCanRetryLocal: false;
    })
  | (JobStateBase & {
      phase: "error";
      processing: false;
      activeTarget: null;
      errorMsg: string;
      cloudErrorCanRetryLocal: boolean;
    });

export const initialJobState: JobState = {
  phase: "idle",
  processing: false,
  activeTarget: null,
  progressPct: 0,
  stageDetail: "",
  elapsedLive: 0,
  fallbackNotice: null,
  errorMsg: null,
  cloudErrorCanRetryLocal: false,
};

export type JobAction =
  | {
      type: "START";
      target: JobTarget;
      initialPct?: number;
      stageDetail?: string;
    }
  | {
      type: "SWITCH_TARGET";
      target: JobTarget;
      pct?: number;
      stageDetail?: string;
    }
  | { type: "PROGRESS"; pct: number; detail: string }
  | { type: "FALLBACK_NOTICE"; notice: string | null }
  | { type: "TICK_ELAPSED"; elapsedSec: number }
  | { type: "SUCCEED" }
  | {
      type: "FAIL";
      errorMsg: string;
      cloudErrorCanRetryLocal?: boolean;
    }
  | { type: "CANCEL" }
  | {
      type: "SET_ERROR";
      errorMsg: string | null;
      cloudErrorCanRetryLocal?: boolean;
    }
  | { type: "CLEAR_NOTICES" };

function clampPct(pct: number): number {
  if (!Number.isFinite(pct)) return 0;
  return Math.max(0, Math.min(100, pct));
}

function clampElapsed(elapsedSec: number): number {
  if (!Number.isFinite(elapsedSec) || elapsedSec < 0) return 0;
  return elapsedSec;
}

/**
 * Pure state machine for active separation/remux jobs and transient error/fallback banners.
 * Discriminated union guarantees impossible states (e.g., error + processing=true) cannot be constructed.
 */
export function jobReducer(state: JobState, action: JobAction): JobState {
  switch (action.type) {
    case "START":
      return {
        phase: "running",
        processing: true,
        activeTarget: action.target,
        progressPct: clampPct(action.initialPct ?? 5),
        stageDetail: action.stageDetail ?? "Reading audio…",
        elapsedLive: 0,
        fallbackNotice: null,
        errorMsg: null,
        cloudErrorCanRetryLocal: false,
      };
    case "SWITCH_TARGET":
      if (state.phase !== "running") return state;
      return {
        ...state,
        activeTarget: action.target,
        progressPct: action.pct !== undefined ? clampPct(action.pct) : state.progressPct,
        stageDetail: action.stageDetail ?? state.stageDetail,
      };
    case "PROGRESS":
      if (state.phase !== "running") return state;
      return {
        ...state,
        progressPct: clampPct(action.pct),
        stageDetail: action.detail,
      };
    case "FALLBACK_NOTICE":
      return {
        ...state,
        fallbackNotice: action.notice,
      };
    case "TICK_ELAPSED":
      if (state.phase !== "running") return state;
      return {
        ...state,
        elapsedLive: clampElapsed(action.elapsedSec),
      };
    case "SUCCEED":
      return {
        phase: "idle",
        processing: false,
        activeTarget: null,
        progressPct: 100,
        stageDetail: "Done!",
        elapsedLive: state.elapsedLive,
        fallbackNotice: state.fallbackNotice,
        errorMsg: null,
        cloudErrorCanRetryLocal: false,
      };
    case "FAIL":
      return {
        phase: "error",
        processing: false,
        activeTarget: null,
        progressPct: state.progressPct,
        stageDetail: state.stageDetail,
        elapsedLive: state.elapsedLive,
        fallbackNotice: state.fallbackNotice,
        errorMsg: action.errorMsg || "Separation failed.",
        cloudErrorCanRetryLocal: Boolean(action.cloudErrorCanRetryLocal),
      };
    case "CANCEL":
      return {
        phase: "idle",
        processing: false,
        activeTarget: null,
        progressPct: state.progressPct,
        stageDetail: state.stageDetail,
        elapsedLive: state.elapsedLive,
        fallbackNotice: state.fallbackNotice,
        errorMsg: null,
        cloudErrorCanRetryLocal: false,
      };
    case "SET_ERROR":
      if (action.errorMsg) {
        return {
          phase: "error",
          processing: false,
          activeTarget: null,
          progressPct: state.progressPct,
          stageDetail: state.stageDetail,
          elapsedLive: state.elapsedLive,
          fallbackNotice: state.fallbackNotice,
          errorMsg: action.errorMsg,
          cloudErrorCanRetryLocal: Boolean(action.cloudErrorCanRetryLocal),
        };
      }
      if (state.phase === "running") {
        return state;
      }
      return {
        phase: "idle",
        processing: false,
        activeTarget: null,
        progressPct: state.progressPct,
        stageDetail: state.stageDetail,
        elapsedLive: state.elapsedLive,
        fallbackNotice: state.fallbackNotice,
        errorMsg: null,
        cloudErrorCanRetryLocal: false,
      };
    case "CLEAR_NOTICES":
      if (state.phase === "running") {
        return {
          ...state,
          fallbackNotice: null,
        };
      }
      return {
        phase: "idle",
        processing: false,
        activeTarget: null,
        progressPct: state.progressPct,
        stageDetail: state.stageDetail,
        elapsedLive: state.elapsedLive,
        fallbackNotice: null,
        errorMsg: null,
        cloudErrorCanRetryLocal: false,
      };
  }
}
