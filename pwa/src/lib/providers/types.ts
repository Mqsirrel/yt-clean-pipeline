import type { RemuxResult } from "../media.ts";

export type JobEngineLabel = "On-device" | "Cloud boost" | "Colab GPU";

export type ProgressFn = (pct: number, detail: string) => void;

export interface ProviderOutcome {
  remuxed: RemuxResult;
  engineLabel: JobEngineLabel;
}
