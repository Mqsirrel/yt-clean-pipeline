import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ALL_FORMATS, BlobSource, Input } from "mediabunny";
import { describe, expect, it, vi } from "vitest";
import { extractCompressedAudio, inspectMediaFile, remuxWithCleanM4a } from "../media.ts";
import {
  createSeparatorCore,
  getSameOriginModelUrl,
  resolveSafeWasmThreads,
} from "../../workers/separatorCore.ts";

describe("separatorCore worker engine", () => {
  it("caps WASM thread count based on crossOriginIsolated & core count", () => {
    expect(resolveSafeWasmThreads(false, 16)).toBe(1);
    expect(resolveSafeWasmThreads(true, 1)).toBe(1);
    expect(resolveSafeWasmThreads(true, 4)).toBe(2);
    expect(resolveSafeWasmThreads(true, 8)).toBe(4);
    expect(resolveSafeWasmThreads(true, 16)).toBe(4);
  });

  it("reuses one persistent ONNX session across chunks and frees only on release_session", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const modelUrl = getSameOriginModelUrl("mrx", baseUrl);
    const fakeBytes = new Uint8Array([1, 2, 3, 4]);
    const freeSpy = vi.fn();

    const cacheMap = new Map<string, Response>([
      [modelUrl, new Response(fakeBytes, { status: 200 })],
    ]);
    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))),
      put: vi.fn(async (key: RequestInfo | URL, res: Response) => {
        cacheMap.set(String(key), res);
      }),
      delete: vi.fn(async (key: RequestInfo | URL) => cacheMap.delete(String(key))),
    } as unknown as Cache;

    const loadSession = vi.fn(
      async (_bytes?: unknown, _opts?: { backend?: string; threads?: number }) => ({
        inputs: [{ name: "mag", dims: [1, 10, 10], type: "float32" as const }],
        outputs: [{ name: "mask" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: freeSpy,
      })
    );

    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      const s = await opts.session?.("mrx", opts);
      s?.free?.(); // Simulate separate() calling free() after every chunk
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => false,
      isCrossOriginIsolated: () => true,
      getHardwareConcurrency: () => 8,
      computeSha256: async () =>
        "d876c92d224f5d8cd2207d528b23369da895a6de71fb24132416fcb16f9f8424",
    });

    const sent: unknown[] = [];
    const post = (payload: unknown) => sent.push(payload);

    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "c1",
        channelData: [new Float32Array(1000).fill(0.2)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_sfx",
        sfxGain: 1.0,
        loudnorm: false,
        baseUrl,
      },
      post
    );
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "c2",
        channelData: [new Float32Array(1000).fill(0.3)],
        sampleRate: 44100,
        model: "mrx",
        preset: "speech_only",
        sfxGain: 0.0,
        loudnorm: false,
        baseUrl,
      },
      post
    );

    expect(loadSession).toHaveBeenCalledTimes(1);
    expect(loadSession.mock.calls[0]?.[1]?.threads).toBe(4);
    expect(freeSpy).toHaveBeenCalledTimes(0);
    expect(core.hasActiveSession()).toBe(true);

    await core.handleMessage({ type: "release_session" }, post);
    expect(freeSpy).toHaveBeenCalledTimes(1);
    expect(core.hasActiveSession()).toBe(false);
  });

  it("evicts corrupted cache entries on SHA-256 mismatch and falls back from WebGPU to WASM", async () => {
    const baseUrl = "https://yt-clean.mqrin.workers.dev/";
    const tigerUrl = getSameOriginModelUrl("tiger", baseUrl);
    const badBytes = new Uint8Array([9, 9, 9]);
    const goodBytes = new Uint8Array([7, 7, 7]);
    const EXPECTED_TIGER_SHA =
      "2189859ac7e89cf4d9d284c6f393e737aaa2b3233ed7ee424ad622012bce7bca";

    const cacheMap = new Map<string, Response>([
      [tigerUrl, new Response(badBytes, { status: 200 })],
    ]);
    const delSpy = vi.fn(async (key: RequestInfo | URL) => cacheMap.delete(String(key)));
    const putSpy = vi.fn(async (key: RequestInfo | URL, res: Response) => {
      cacheMap.set(String(key), res);
    });

    const fakeCache = {
      match: vi.fn(async (key: RequestInfo | URL) => cacheMap.get(String(key))),
      put: putSpy,
      delete: delSpy,
    } as unknown as Cache;

    const fetchFn = vi.fn(async () => new Response(goodBytes, { status: 200 }));
    const loadSession = vi.fn(async (_bytes, opts) => {
      if (opts?.backend === "webgpu") {
        throw new Error("Simulated WebGPU driver failure");
      }
      return {
        inputs: [{ name: "mix_spec", dims: [1, 2, 1025, 1034], type: "float32" as const }],
        outputs: [{ name: "out" }],
        backend: "wasm" as const,
        run: vi.fn(async () => ({})),
        free: vi.fn(),
      };
    });

    const separateFn = vi.fn(async (audio: Float32Array[], opts) => {
      await opts.session?.("tiger", opts);
      return {
        stems: {
          dialogue: audio.map((c) => new Float32Array(c)),
          effects: audio.map(() => new Float32Array(audio[0].length)),
        },
        sampleRate: 44100,
        residual: audio.map(() => new Float32Array(audio[0].length)),
      };
    });

    const core = createSeparatorCore({
      loadSession: loadSession as never,
      separateFn: separateFn as never,
      fetchFn: fetchFn as never,
      openCache: async () => fakeCache,
      hasWebGpu: async () => true,
      resolveWebGpuWasm: async () => ({
        mjs: `${baseUrl}ort/asyncify.mjs`,
        wasm: "blob:asyncify",
        revoke: vi.fn(),
      }),
      computeSha256: async (bytes) =>
        bytes[0] === 7 ? EXPECTED_TIGER_SHA : "000000000000badhash",
    });

    const messages: Array<Record<string, unknown>> = [];
    await core.handleMessage(
      {
        type: "separate_chunk",
        id: "t1",
        channelData: [new Float32Array(800).fill(0.1)],
        sampleRate: 44100,
        model: "tiger",
        preset: "speech_sfx",
        sfxGain: 1.0,
        loudnorm: false,
        baseUrl,
      },
      (p) => messages.push(p as Record<string, unknown>)
    );

    expect(delSpy).toHaveBeenCalledWith(tigerUrl);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(putSpy).toHaveBeenCalledTimes(1);
    expect(loadSession).toHaveBeenCalledTimes(2);
    expect(loadSession.mock.calls[0][1].backend).toBe("webgpu");
    expect(loadSession.mock.calls[1][1].backend).toBe("wasm");
    expect(messages.at(-1)?.type).toBe("chunk_done");
    expect(messages.at(-1)?.backendUsed).toBe("wasm");
  });
});

describe("media.ts real MP4 inspection & audio extraction", () => {
  it("inspects MP4 tracks, extracts audio-only M4A, and writes single-track MP4", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ytclean-media-"));
    try {
      const srcMp4 = join(dir, "sample.mp4");
      const cleanM4a = join(dir, "clean.m4a");
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "color=c=blue:s=64x64:d=0.5",
          "-f",
          "lavfi",
          "-i",
          "sine=f=330:d=0.5",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-shortest",
          srcMp4,
        ],
        { stdio: "ignore" }
      );
      execFileSync(
        "ffmpeg",
        ["-y", "-f", "lavfi", "-i", "sine=f=660:d=0.5", "-c:a", "aac", cleanM4a],
        { stdio: "ignore" }
      );

      const file = new File([readFileSync(srcMp4)], "sample.mp4", { type: "video/mp4" });
      const info = await inspectMediaFile(file);
      expect(info.hasVideo).toBe(true);
      expect(info.hasAudio).toBe(true);
      expect(info.videoCodec).toBe("avc");
      expect(info.audioCodec).toBe("aac");
      expect(info.durationSec).toBeGreaterThan(0.3);

      const extracted = await extractCompressedAudio(file);
      expect(extracted.hasVideo).toBe(true);
      const extInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(extracted.audioBlob),
      });
      try {
        expect(await extInput.getVideoTracks()).toHaveLength(0);
        expect(await extInput.getAudioTracks()).toHaveLength(1);
      } finally {
        extInput.dispose();
      }

      const single = await remuxWithCleanM4a(
        file,
        new Blob([readFileSync(cleanM4a)], { type: "audio/mp4" }),
        "sample",
        undefined,
        { dualTrack: false }
      );
      const singleInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(single.blob),
      });
      try {
        expect(await singleInput.getVideoTracks()).toHaveLength(1);
        expect(await singleInput.getAudioTracks()).toHaveLength(1);
      } finally {
        singleInput.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
