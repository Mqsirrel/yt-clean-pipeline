import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  crossfadeWindowInto,
  encodeWavBlob,
  mixAndNormalizeStems,
  sanitizeFinitePcmInPlace,
  sanitizeStem,
} from "../audioMath.ts";
import { initialJobState, jobReducer, type JobAction, type JobState } from "../jobMachine.ts";
import { MODEL_IDS } from "../modelsManifest.ts";
import { redactSecrets } from "../redact.ts";
import { resolveProcessingPlan, type RoutingInput } from "../smartRouter.ts";
import type { CacheCheckResult, OfflineModelId } from "../../workers/separator.worker.ts";

function assertJobStateInvariants(state: JobState): void {
  expect(Number.isFinite(state.progressPct)).toBe(true);
  expect(state.progressPct).toBeGreaterThanOrEqual(0);
  expect(state.progressPct).toBeLessThanOrEqual(100);
  expect(Number.isFinite(state.elapsedLive)).toBe(true);
  expect(state.elapsedLive).toBeGreaterThanOrEqual(0);

  if (state.phase === "running") {
    expect(state.processing).toBe(true);
    expect(state.activeTarget === "device" || state.activeTarget === "cloud").toBe(true);
    expect(state.errorMsg).toBeNull();
    expect(state.cloudErrorCanRetryLocal).toBe(false);
  } else if (state.phase === "error") {
    expect(state.processing).toBe(false);
    expect(state.activeTarget).toBeNull();
    expect(typeof state.errorMsg).toBe("string");
    expect((state.errorMsg ?? "").length).toBeGreaterThan(0);
  } else {
    expect(state.phase).toBe("idle");
    expect(state.processing).toBe(false);
    expect(state.activeTarget).toBeNull();
    expect(state.errorMsg).toBeNull();
    expect(state.cloudErrorCanRetryLocal).toBe(false);
  }
}

const jobActionArb: fc.Arbitrary<JobAction> = fc.oneof(
  fc.record({
    type: fc.constant("START" as const),
    target: fc.constantFrom("device" as const, "cloud" as const),
    initialPct: fc.option(fc.double({ min: -50, max: 150 }), { nil: undefined }),
    stageDetail: fc.option(fc.string({ maxLength: 30 }), { nil: undefined }),
  }),
  fc.record({
    type: fc.constant("SWITCH_TARGET" as const),
    target: fc.constantFrom("device" as const, "cloud" as const),
    pct: fc.option(fc.double({ min: -50, max: 150 }), { nil: undefined }),
    stageDetail: fc.option(fc.string({ maxLength: 30 }), { nil: undefined }),
  }),
  fc.record({
    type: fc.constant("PROGRESS" as const),
    pct: fc.double({ min: -100, max: 200 }),
    detail: fc.string({ maxLength: 40 }),
  }),
  fc.record({
    type: fc.constant("FALLBACK_NOTICE" as const),
    notice: fc.option(fc.string({ maxLength: 40 }), { nil: null }),
  }),
  fc.record({
    type: fc.constant("TICK_ELAPSED" as const),
    elapsedSec: fc.double({ min: -10, max: 5000 }),
  }),
  fc.constant({ type: "SUCCEED" as const }),
  fc.record({
    type: fc.constant("FAIL" as const),
    errorMsg: fc.string({ maxLength: 40 }),
    cloudErrorCanRetryLocal: fc.option(fc.boolean(), { nil: undefined }),
  }),
  fc.constant({ type: "CANCEL" as const }),
  fc.record({
    type: fc.constant("SET_ERROR" as const),
    errorMsg: fc.option(fc.string({ maxLength: 40 }), { nil: null }),
    cloudErrorCanRetryLocal: fc.option(fc.boolean(), { nil: undefined }),
  }),
  fc.constant({ type: "CLEAR_NOTICES" as const })
);

describe("property-based & model-based invariants", () => {
  it("jobReducer preserves all discriminated state invariants across arbitrary action sequences", () => {
    fc.assert(
      fc.property(fc.array(jobActionArb, { maxLength: 40 }), (actions) => {
        let state: JobState = initialJobState;
        assertJobStateInvariants(state);
        for (const action of actions) {
          state = jobReducer(state, action);
          assertJobStateInvariants(state);
        }
      }),
      { numRuns: 150 }
    );
  });

  it("redactSecrets strips embedded tokens/keys and respects maxLen", () => {
    const tokenArb = fc.stringMatching(/^[A-Za-z0-9_-]{8,24}$/);
    fc.assert(
      fc.property(
        tokenArb,
        fc.string({ maxLength: 30 }),
        fc.integer({ min: 10, max: 240 }),
        (secret, prefix, maxLen) => {
          const samples = [
            `${prefix} hf_${secret} done`,
            `${prefix} Bearer ${secret} failed`,
            `${prefix} x-session-token: ${secret} err`,
            `https://example.com/?token=${secret}&colab=https%3A%2F%2F${secret}`,
          ];
          for (const raw of samples) {
            const out = redactSecrets(raw, maxLen);
            expect(out.length).toBeLessThanOrEqual(maxLen);
            expect(out).not.toContain(secret);
          }
        }
      ),
      { numRuns: 100 }
    );
  });

  it("audioMath DSP preserves WAV byte length, unity crossfade, finite outputs, and safe stems", () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 2 }),
        fc.integer({ min: 64, max: 512 }),
        fc.constantFrom(16000, 44100, 48000),
        (channels, frames, sampleRate) => {
          const pcm = Array.from({ length: channels }, () => new Float32Array(frames).fill(0.25));
          const blob = encodeWavBlob(pcm, sampleRate);
          expect(blob.size).toBe(44 + frames * channels * 2);

          // Inject non-finite poison samples and verify mixAndNormalizeStems sanitizes output
          pcm[0][0] = Number.NaN;
          pcm[0][frames - 1] = Number.POSITIVE_INFINITY;
          const mixed = mixAndNormalizeStems(pcm, null, {
            preset: "speech_only",
            sfxGain: 0,
            loudnorm: false,
            sampleRate,
          });
          for (const ch of mixed) {
            for (let i = 0; i < ch.length; i++) {
              expect(Number.isFinite(ch[i])).toBe(true);
            }
          }
        }
      ),
      { numRuns: 50 }
    );

    // Unity overlap-add invariant for constant 1.0 windows
    fc.assert(
      fc.property(
        fc.integer({ min: 32, max: 128 }),
        fc.integer({ min: 4, max: 24 }),
        (winLen, fade) => {
          const safeFade = Math.min(fade, Math.floor(winLen / 3));
          const step = winLen - safeFade;
          const total = winLen + step;
          const dest = [new Float32Array(total)];
          const w1 = [new Float32Array(winLen).fill(1)];
          const w2 = [new Float32Array(winLen).fill(1)];
          crossfadeWindowInto(dest, w1, 0, 0, safeFade);
          crossfadeWindowInto(dest, w2, step, safeFade, 0);
          for (let i = 0; i < total; i++) {
            expect(Math.abs(dest[0][i] - 1)).toBeLessThan(1e-5);
          }
        }
      ),
      { numRuns: 40 }
    );

    expect(sanitizeFinitePcmInPlace([new Float32Array([0.1, Number.NaN, -Infinity])])).toBe(2);

    fc.assert(
      fc.property(fc.string({ maxLength: 140 }), (filename) => {
        const stem = sanitizeStem(filename);
        expect(stem.length).toBeGreaterThan(0);
        expect(stem.length).toBeLessThanOrEqual(100);
        expect(/[\\/:*?"<>|]/.test(stem)).toBe(false);
      }),
      { numRuns: 80 }
    );
  });

  it("resolveProcessingPlan never routes offline jobs to cloud and always emits valid models", () => {
    const cacheArb: fc.Arbitrary<CacheCheckResult> = fc.record({
      spleeter: fc.boolean(),
      mdx: fc.boolean(),
      kim: fc.boolean(),
      mrx: fc.boolean(),
      tiger: fc.boolean(),
      vocft: fc.boolean(),
      insthq5: fc.boolean(),
      scnet: fc.boolean(),
      roformer: fc.boolean(),
      dual_prior: fc.boolean(),
      vad: fc.boolean(),
      mad: fc.boolean(),
      gtcrn: fc.boolean(),
      webgpu: fc.boolean(),
      allCached: fc.boolean(),
    });

    const inputArb: fc.Arbitrary<RoutingInput> = fc.record({
      mode: fc.constantFrom("auto" as const, "device" as const, "cloud" as const),
      quality: fc.constantFrom("balanced" as const, "high" as const),
      preset: fc.constantFrom("speech_sfx" as const, "speech_only" as const),
      durationSec: fc.integer({ min: 1, max: 7200 }),
      isOnline: fc.boolean(),
      hasCloudSpace: fc.boolean(),
      hasColabController: fc.boolean(),
      hasColabDirect: fc.boolean(),
      colabWarm: fc.boolean(),
      cacheStatus: cacheArb,
      lang: fc.constantFrom("en" as const, "ar" as const),
      isMobile: fc.boolean(),
      safeLowRam: fc.boolean(),
      desktopRoformer: fc.boolean(),
    });

    const validIds = new Set<OfflineModelId>([...MODEL_IDS, "dual_prior"]);
    fc.assert(
      fc.property(inputArb, (input) => {
        const plan = resolveProcessingPlan(input);
        expect(validIds.has(plan.offlineModel)).toBe(true);
        expect(validIds.has(plan.fallbackOfflineModel)).toBe(true);
        expect(Number.isFinite(plan.estimatedSec)).toBe(true);
        expect(plan.estimatedSec).toBeGreaterThan(0);

        if (!input.isOnline || input.mode === "device") {
          expect(plan.target).toBe("device");
          expect(plan.cloudProvider).toBeNull();
        }
        if (plan.target === "cloud") {
          expect(input.isOnline).toBe(true);
          expect(plan.blockedOffline).toBe(false);
          expect(plan.cloudProvider === "colab" || plan.cloudProvider === "hf").toBe(true);
        } else {
          expect(plan.cloudProvider).toBeNull();
        }
      }),
      { numRuns: 200 }
    );
  });
});
