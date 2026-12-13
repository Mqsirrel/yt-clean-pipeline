import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  isColabReadyStatus,
  type ColabControllerStatus,
  type ColabReadyStatus,
  type ColabWakeResponse,
} from "../colabClient.ts";
import type { HFPreset } from "../hfSpace.ts";
import { assertValidManifest, MODELS_MANIFEST } from "../modelsManifest.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const contractsDir = resolve(__dirname, "../../../../contracts");

interface JsonSchemaLike {
  required?: string[];
  properties?: Record<
    string,
    {
      type?: string | string[];
      enum?: unknown[];
      minimum?: number;
      maximum?: number;
    }
  >;
  definitions?: Record<string, JsonSchemaLike>;
}

function assertMatchesSchema(payload: Record<string, unknown>, schema: JsonSchemaLike): void {
  for (const key of schema.required ?? []) {
    expect(payload).toHaveProperty(key);
    expect(payload[key]).not.toBeUndefined();
  }
  for (const [key, prop] of Object.entries(schema.properties ?? {})) {
    if (!(key in payload) || payload[key] === undefined) continue;
    const val = payload[key];
    const allowed = Array.isArray(prop.type) ? prop.type : prop.type ? [prop.type] : [];
    if (allowed.length > 0) {
      const actual =
        val === null ? "null" : typeof val === "number" && Number.isInteger(val) ? "integer" : typeof val;
      const matches = allowed.includes(actual) || (allowed.includes("number") && actual === "integer");
      expect(matches, `Field ${key} expected ${allowed.join("|")}, got ${actual}`).toBe(true);
    }
    if (prop.enum) {
      expect(prop.enum).toContain(val);
    }
    if (typeof val === "number") {
      if (prop.minimum !== undefined) expect(val).toBeGreaterThanOrEqual(prop.minimum);
      if (prop.maximum !== undefined) expect(val).toBeLessThanOrEqual(prop.maximum);
    }
  }
}

describe("cross-language API contracts & manifest validation", () => {
  it("validates TS ColabControllerStatus and ColabWakeResponse shapes against colab-status.schema.json", () => {
    const schema = JSON.parse(
      readFileSync(resolve(contractsDir, "colab-status.schema.json"), "utf8")
    ) as JsonSchemaLike;

    const sleeping: ColabControllerStatus = {
      status: "sleeping",
      gpuTier: "T4",
      gpuName: "",
      modelReady: false,
      activeJobs: 0,
      queueDepth: 0,
      idleRemainingSec: 0,
      idleTimeoutSec: 720,
      usageSummary: "",
      oauthOk: true,
      oauthMessage: "ok",
      lastError: null,
    };
    const wake: ColabWakeResponse = {
      status: "ready",
      tunnelUrl: "https://abc.trycloudflare.com",
      sessionToken: "tok_123",
      gpuTier: "T4",
      gpuName: "Tesla T4",
      modelReady: true,
      activeJobs: 0,
      queueDepth: 0,
      idleTimeoutSec: 720,
      usageSummary: "0h",
      coldStart: true,
    };

    assertMatchesSchema(sleeping as unknown as Record<string, unknown>, schema);
    assertMatchesSchema(wake as unknown as Record<string, unknown>, schema);

    const ready: ColabReadyStatus = {
      status: "ready",
      tunnelUrl: wake.tunnelUrl,
      sessionToken: wake.sessionToken,
    };
    expect(isColabReadyStatus(ready)).toBe(true);
    expect(isColabReadyStatus(sleeping)).toBe(false);
    expect(isColabReadyStatus({ status: "ready" })).toBe(false);
  });

  it("validates colab-tunnel-job.schema.json definitions", () => {
    const schema = JSON.parse(
      readFileSync(resolve(contractsDir, "colab-tunnel-job.schema.json"), "utf8")
    ) as JsonSchemaLike;

    assertMatchesSchema(
      {
        ok: true,
        bootId: "boot1",
        pid: 1234,
        gpuName: "Tesla T4",
        gpuTier: "T4",
        modelReady: true,
        roformerReady: false,
        vadReady: true,
        activeJobs: 0,
        activeJobAgeSec: 0,
        queueDepth: 0,
        idleSec: 10,
        idleTimeoutSec: 720,
      },
      schema.definitions!.health
    );

    assertMatchesSchema(
      {
        jobId: "abc123",
        status: "queued",
        queuePosition: 0,
        gpuName: "Tesla T4",
      },
      schema.definitions!.jobCreate
    );

    assertMatchesSchema(
      {
        jobId: "abc123",
        status: "done",
        pct: 100,
        detail: "Done!",
        queuePosition: 0,
        elapsedSec: 4.2,
        modelUsed: "DBS-TIGER-DnR",
        gpuName: "Tesla T4",
        error: null,
      },
      schema.definitions!.jobStatus
    );
  });

  it("matches HFPreset literals and rejects malformed models.manifest.json", () => {
    const presets: HFPreset[] = ["speech_sfx", "speech_sfx_turbo", "speech_only"];
    expect(presets).toHaveLength(3);

    expect(assertValidManifest(MODELS_MANIFEST).version).toBe(1);
    expect(() => assertValidManifest(null)).toThrow();
    expect(() => assertValidManifest({ version: 2, models: {} })).toThrow();
    expect(() => assertValidManifest({ version: 1, models: { spleeter: { id: "wrong" } } })).toThrow();
  });
});
