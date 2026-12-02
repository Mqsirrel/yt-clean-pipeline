export type JobPhase = "idle" | "running" | "error";
export type JobTarget = "device" | "cloud";

export interface JobState {
  phase: JobPhase;
  processing: boolean;
  activeTarget: JobTarget | null;
  progressPct: number;
  stageDetail: string;
  elapsedLive: number;
  fallbackNotice: string | null;
  errorMsg: string | null;
  cloudErrorCanRetryLocal: boolean;
}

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

/**
 * Pure state machine for active separation/remux jobs and transient error/fallback banners.
 */
export function jobReducer(state: JobState, action: JobAction): JobState {
  switch (action.type) {
    case "START":
      return {
        ...state,
        phase: "running",
        processing: true,
        activeTarget: action.target,
        progressPct: action.initialPct ?? 5,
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
        progressPct: action.pct ?? state.progressPct,
        stageDetail: action.stageDetail ?? state.stageDetail,
      };
    case "PROGRESS":
      if (state.phase !== "running") return state;
      return {
        ...state,
        progressPct: action.pct,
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
        elapsedLive: action.elapsedSec,
      };
    case "SUCCEED":
      return {
        ...state,
        phase: "idle",
        processing: false,
        activeTarget: null,
        progressPct: 100,
        stageDetail: "Done!",
      };
    case "FAIL":
      return {
        ...state,
        phase: "error",
        processing: false,
        activeTarget: null,
        errorMsg: action.errorMsg,
        cloudErrorCanRetryLocal: Boolean(action.cloudErrorCanRetryLocal),
      };
    case "CANCEL":
      return {
        ...state,
        phase: "idle",
        processing: false,
        activeTarget: null,
      };
    case "SET_ERROR":
      return {
        ...state,
        phase: action.errorMsg ? "error" : "idle",
        errorMsg: action.errorMsg,
        cloudErrorCanRetryLocal: Boolean(action.cloudErrorCanRetryLocal),
      };
    case "CLEAR_NOTICES":
      return {
        ...state,
        phase: state.processing ? "running" : "idle",
        errorMsg: null,
        fallbackNotice: null,
        cloudErrorCanRetryLocal: false,
      };
  }
}
