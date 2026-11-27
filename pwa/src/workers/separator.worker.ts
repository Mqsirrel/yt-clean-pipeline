/// <reference lib="webworker" />
import {
  createSeparatorCore,
  type CacheCheckResult,
  type OfflineModelId,
  type WorkerRequest,
} from "./separatorCore.ts";

export type { CacheCheckResult, OfflineModelId, WorkerRequest };

const core = createSeparatorCore();

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  void core.handleMessage(event.data, (payload, transfers) => {
    if (transfers && transfers.length > 0) {
      self.postMessage(payload, transfers);
    } else {
      self.postMessage(payload);
    }
  });
};
