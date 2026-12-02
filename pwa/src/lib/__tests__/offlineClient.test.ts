import { describe, expect, it } from "vitest";
import { OfflineSeparatorClient } from "../offlineClient.ts";
import { getFastRealFft } from "../../workers/fastFft.ts";
import { getSmoothRealFft } from "../../workers/smoothFft.ts";
import { createSeparatorCore, clearEnginePools } from "../../workers/separatorCore.ts";
import { separateMdxChunk } from "../../workers/mdxFastEngine.ts";
import { separateSpleeterChunk } from "../../workers/spleeterFastEngine.ts";
import { separateMrxChunkFused } from "../../workers/mrxFastEngine.ts";
import type { OrtSession } from "../../workers/ortSession.ts";

class MockSeparatorWorker {
  private listeners = new Map<string, Set<(ev: unknown) => void>>();
  public posted: Array<Record<string, unknown>> = [];
  public terminated = false;
  private onPost: (msg: Record<string, unknown>, worker: MockSeparatorWorker) => void;

  constructor(onPost: (msg: Record<string, unknown>, worker: MockSeparatorWorker) => void) {
    this.onPost = onPost;
  }

  addEventListener(type: string, fn: (ev: unknown) => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(fn);
  }

  removeEventListener(type: string, fn: (ev: unknown) => void) {
    this.listeners.get(type)?.delete(fn);
  }

  emitMessage(data: unknown) {
    const ev = { data } as MessageEvent;
    for (const fn of this.listeners.get("message") ?? []) fn(ev);
  }

  postMessage(msg: Record<string, unknown>) {
    this.posted.push(msg);
    this.onPost(msg, this);
  }

  terminate() {
    this.terminated = true;
  }
}

describe("offlineClient correlation IDs & separatorCore clearEnginePools()", () => {
  it("routes concurrent and out-of-order checkCache, prefetch, separateChunk, and releaseSession strictly by correlation id", async () => {
    let worker!: MockSeparatorWorker;
    const client = new OfflineSeparatorClient({
      getBaseUrl: () => "https://yt-clean.local/",
      workerFactory: () => {
        worker = new MockSeparatorWorker(() => {});
        return worker as unknown as Worker;
      },
    });

    const pCache1 = client.checkCache();
    const pPrefetch = client.prefetch("mdx");
    const pCache2 = client.checkCache();
    const pChunk = client.separateChunk({
      channelData: [new Float32Array([0.1, -0.1])],
      sampleRate: 44100,
      model: "spleeter",
      preset: "speech_only",
      sfxGain: 0,
    });

    expect(worker.posted.map((m) => m.type)).toEqual([
      "check_cache",
      "prefetch",
      "check_cache",
      "separate_chunk",
    ]);
    const [mCache1, mPrefetch, mCache2, mChunk] = worker.posted;
    expect(typeof mCache1.id).toBe("string");
    expect(typeof mPrefetch.id).toBe("string");
    expect(typeof mCache2.id).toBe("string");
    expect(mCache1.id).not.toBe(mCache2.id);

    // Emit responses out of order and verify zero cross-talk
    worker.emitMessage({
      type: "cache_status",
      id: mCache2.id,
      status: { spleeter: false, mdx: true, kim: false, mrx: false, tiger: false, webgpu: true },
    });
    // Unmatched / stale message with wrong id must be ignored
    worker.emitMessage({
      type: "error",
      id: "stale_999",
      message: "should be ignored",
    });
    worker.emitMessage({
      type: "prefetch_progress",
      id: mPrefetch.id,
      model: "mdx",
      loaded: 50,
      total: 100,
    });
    worker.emitMessage({
      type: "cache_status",
      id: mPrefetch.id,
      status: { spleeter: false, mdx: true, kim: false, mrx: false, tiger: false, webgpu: true },
    });
    worker.emitMessage({
      type: "cache_status",
      id: mCache1.id,
      status: { spleeter: true, mdx: false, kim: false, mrx: false, tiger: false, webgpu: false },
    });
    worker.emitMessage({
      type: "chunk_done",
      id: mChunk.id,
      channelData: [new Float32Array([0.25, -0.25])],
      sampleRate: 44100,
      backendUsed: "wasm",
    });

    expect((await pCache2).mdx).toBe(true);
    expect((await pCache1).spleeter).toBe(true);
    expect((await pPrefetch).mdx).toBe(true);
    expect((await pChunk).channelData[0][0]).toBeCloseTo(0.25, 4);

    const pRel = client.releaseSession();
    const mRel = worker.posted.at(-1)!;
    expect(mRel.type).toBe("release_session");
    expect(typeof mRel.id).toBe("string");
    worker.emitMessage({ type: "session_released", id: mRel.id });
    await pRel;
  });

  it("echoes correlation id on check_cache/release_session/error and clears engine pools on release_session", async () => {
    const core = createSeparatorCore({
      openCache: async () => null,
      hasWebGpu: async () => false,
    });

    // Populate FFT & engine pools before releasing
    const f1 = getFastRealFft(1024);
    const s1 = getSmoothRealFft(7680);
    const makeMockSession = (
      inputs: OrtSession["inputs"],
      outputs: OrtSession["outputs"],
      runImpl: OrtSession["run"]
    ): OrtSession => ({
      backend: "wasm",
      inputs,
      outputs,
      run: runImpl,
      runWithConsumer: async (feeds, consumer, outputNames) =>
        consumer(await runImpl(feeds, outputNames)),
      free: () => {},
    });

    const dummyMdxSession = makeMockSession(
      [{ name: "input", dims: [1, 4, 2048, 256] }],
      [{ name: "output" }],
      async (feeds) => {
        const inp = feeds.input as { data: Float32Array; dims: number[] };
        return { output: { data: new Float32Array(inp.data.length), dims: [...inp.dims], type: "float32" } };
      }
    );
    const dummySpleeterSession = makeMockSession(
      [{ name: "x", dims: [1, 2, 64, 1024] }],
      [{ name: "y" }],
      async (feeds) => {
        const inp = feeds.x as { data: Float32Array; dims: number[] };
        return { y: { data: new Float32Array(inp.data.length), dims: [...inp.dims], type: "float32" } };
      }
    );
    const dummyMrxSession = makeMockSession(
      [{ name: "in0" }, { name: "in1" }, { name: "in2" }],
      [{ name: "out0" }, { name: "out1" }, { name: "out2" }],
      async (feeds) => {
        const res: Record<string, { data: Float32Array; dims: number[]; type: "float32" }> = {};
        const entries = Object.values(feeds);
        entries.forEach((f, idx) => {
          const [T, F] = f.dims;
          res[`out${idx}`] = {
            data: new Float32Array(3 * F * T),
            dims: [3, F, T],
            type: "float32",
          };
        });
        return res;
      }
    );

    await separateMdxChunk([new Float32Array(2048)], {
      session: dummyMdxSession,
      config: { nFft: 6144, hop: 1024, dimF: 2048, dimT: 256, compensate: 1 },
    });
    await separateSpleeterChunk([new Float32Array(2048)], { session: dummySpleeterSession });
    await separateMrxChunkFused([new Float32Array(2048)], {
      session: dummyMrxSession,
      preset: "speech_only",
      sfxGain: 0,
    });

    const sent: Array<Record<string, unknown>> = [];
    const post = (p: unknown) => sent.push(p as Record<string, unknown>);

    await core.handleMessage({ type: "check_cache", id: "cid_check" }, post);
    expect(sent.at(-1)).toMatchObject({ type: "cache_status", id: "cid_check" });

    await core.handleMessage({ type: "release_session", id: "cid_rel" }, post);
    expect(sent.at(-1)).toEqual({ type: "session_released", id: "cid_rel" });

    // Verify FFT instance caches were actually cleared by release_session -> clearEnginePools()
    expect(getFastRealFft(1024)).not.toBe(f1);
    expect(getSmoothRealFft(7680)).not.toBe(s1);

    clearEnginePools();
  });
});
