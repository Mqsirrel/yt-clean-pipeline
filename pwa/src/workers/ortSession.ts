import type * as OrtTypes from "onnxruntime-common";

export type OrtBackend = "wasm" | "webgpu";

export type OrtTensorType = "float32" | "int32" | "int64" | "uint8" | "bool" | "string";

export interface OrtTensorFeed {
  data: Float32Array | Int32Array | BigInt64Array | Uint8Array | string[];
  dims: number[];
  type: OrtTensorType;
}

export interface OrtTensorOutput {
  data: Float32Array | Int32Array | BigInt64Array | Uint8Array | string[];
  dims: number[];
  type: OrtTensorType;
}

export interface OrtValueInfo {
  name: string;
  dims?: (number | string)[];
  type?: string;
}

export interface OrtSession {
  inputs: OrtValueInfo[];
  outputs: OrtValueInfo[];
  backend: OrtBackend;
  runWithConsumer<T>(
    feeds: Record<string, OrtTensorFeed>,
    consumer: (outputs: Record<string, OrtTensorOutput>) => T,
    outputNames?: string[]
  ): Promise<T>;
  run(
    feeds: Record<string, OrtTensorFeed>,
    outputNames?: string[]
  ): Promise<Record<string, OrtTensorOutput>>;
  free(): void;
}

export interface WebGpuSessionOptions {
  preferredLayout?: "NCHW" | "NHWC";
  validationMode?: "disabled" | "wgpuOnly" | "basic" | "full";
  enableGraphCapture?: boolean;
  freeDimensionOverrides?: Record<string, number>;
}

export interface CreateOrtSessionOptions {
  backend: OrtBackend;
  threads?: number;
  wasmPaths?: string | Record<string, string>;
  sessionOptions?: Record<string, unknown>;
  webgpuOptions?: WebGpuSessionOptions;
  logLevel?: "verbose" | "info" | "warning" | "error" | "fatal";
}

interface RawOrtTensor {
  data: Float32Array | Int32Array | BigInt64Array | Uint8Array | string[];
  dims: readonly number[];
  type: string;
  dispose?: () => void;
}

interface RawOrtModule {
  Tensor: new (type: string, data: unknown, dims: readonly number[]) => RawOrtTensor;
  InferenceSession: {
    create(
      buffer: Uint8Array,
      options?: Record<string, unknown>
    ): Promise<{
      inputNames?: string[];
      outputNames?: string[];
      inputMetadata?: Array<{
        name?: string;
        isTensor?: boolean;
        shape?: readonly (number | string)[];
        type?: string;
      }>;
      outputMetadata?: Array<{
        name?: string;
        isTensor?: boolean;
        shape?: readonly (number | string)[];
        type?: string;
      }>;
      run(
        feeds: Record<string, RawOrtTensor>,
        outputNames?: string[]
      ): Promise<Record<string, RawOrtTensor>>;
      release(): Promise<void>;
    }>;
  };
  env?: {
    logLevel?: string;
    wasm?: {
      wasmPaths?: string | Record<string, string>;
      numThreads?: number;
    };
    webgpu?: {
      powerPreference?: "low-power" | "high-performance";
    };
  };
}

function readMetadata(
  session: Awaited<ReturnType<RawOrtModule["InferenceSession"]["create"]>>,
  kind: "input" | "output"
): OrtValueInfo[] {
  const names = (kind === "input" ? session.inputNames : session.outputNames) ?? [];
  let meta:
    | Array<{
        name?: string;
        isTensor?: boolean;
        shape?: readonly (number | string)[];
        type?: string;
      }>
    | undefined;
  try {
    meta = kind === "input" ? session.inputMetadata : session.outputMetadata;
  } catch {
    meta = undefined;
  }
  if (!meta) return names.map((name) => ({ name }));
  return meta.map((m, i) =>
    m.isTensor
      ? {
          name: m.name ?? names[i] ?? "",
          dims: m.shape ? Array.from(m.shape) : undefined,
          type: m.type,
        }
      : { name: m.name ?? names[i] ?? "" }
  );
}

function disposeTensorRecord(record: Record<string, { dispose?: () => void }> | null): void {
  if (!record) return;
  for (const key of Object.keys(record)) {
    try {
      record[key]?.dispose?.();
    } catch {
      // Ignore individual tensor dispose errors
    }
  }
}

export function wrapRawOrtSession(
  ort: Pick<RawOrtModule, "Tensor">,
  session: Awaited<ReturnType<RawOrtModule["InferenceSession"]["create"]>>,
  backend: OrtBackend
): OrtSession {
  let freed = false;
  let queue = Promise.resolve();
  const inputs = readMetadata(session, "input");
  const outputs = readMetadata(session, "output");

  const runWithConsumer = async <T>(
    feeds: Record<string, OrtTensorFeed>,
    consumer: (outputs: Record<string, OrtTensorOutput>) => T,
    outputNames?: string[]
  ): Promise<T> => {
    const task = async (): Promise<T> => {
      if (freed) throw new Error("ortSession: run() called after free()");
      const ortFeeds: Record<string, RawOrtTensor> = {};
      let rawOutputs: Record<string, RawOrtTensor> | null = null;
      try {
        for (const k of Object.keys(feeds)) {
          const f = feeds[k];
          ortFeeds[k] = new ort.Tensor(f.type, f.data, f.dims);
        }
        rawOutputs = outputNames
          ? await session.run(ortFeeds, outputNames)
          : await session.run(ortFeeds);

        const viewOutputs: Record<string, OrtTensorOutput> = {};
        for (const k of Object.keys(rawOutputs)) {
          const t = rawOutputs[k];
          viewOutputs[k] = {
            data: t.data,
            dims: Array.from(t.dims),
            type: t.type as OrtTensorType,
          };
        }
        return consumer(viewOutputs);
      } finally {
        disposeTensorRecord(rawOutputs);
        disposeTensorRecord(ortFeeds);
      }
    };

    const next = queue.then(task, task);
    queue = next.then(
      () => {},
      () => {}
    );
    return next;
  };

  return {
    inputs,
    outputs,
    backend,
    runWithConsumer,
    run: (feeds, outputNames) =>
      runWithConsumer(
        feeds,
        (raw) => {
          const cloned: Record<string, OrtTensorOutput> = {};
          for (const k of Object.keys(raw)) {
            const t = raw[k];
            const dataCopy = Array.isArray(t.data)
              ? [...t.data]
              : (t.data.slice() as OrtTensorOutput["data"]);
            cloned[k] = { data: dataCopy, dims: t.dims, type: t.type };
          }
          return cloned;
        },
        outputNames
      ),
    free: () => {
      if (freed) return;
      freed = true;
      session.release().catch(() => {});
    },
  };
}

export async function createOrtSession(
  modelBytes: Uint8Array,
  opts: CreateOrtSessionOptions
): Promise<OrtSession> {
  const mod =
    opts.backend === "webgpu"
      ? await import("onnxruntime-web/webgpu")
      : await import("onnxruntime-web/wasm");
  const ort = ((mod as unknown as { default?: RawOrtModule }).default ??
    mod) as unknown as RawOrtModule;

  if (opts.wasmPaths !== undefined && ort.env?.wasm) {
    ort.env.wasm.wasmPaths = opts.wasmPaths;
  }
  if (opts.threads !== undefined && ort.env?.wasm) {
    ort.env.wasm.numThreads = opts.threads;
  }
  if (ort.env) {
    ort.env.logLevel = opts.logLevel ?? "error";
    if (opts.backend === "webgpu" && ort.env.webgpu) {
      ort.env.webgpu.powerPreference = "high-performance";
    }
  }

  const {
    enableGraphCapture,
    freeDimensionOverrides,
    ...epWebgpuOpts
  } = opts.webgpuOptions ?? {};

  const executionProviders =
    opts.backend === "webgpu" && opts.webgpuOptions
      ? [{ name: "webgpu", ...epWebgpuOpts }]
      : [opts.backend];

  const sessionOpts: Record<string, unknown> = {
    enableCpuMemArena: false,
    enableMemPattern: false,
    // Keep INT8 models quantized in-place: even "basic" runs ConstantFolding which
    // pre-dequantizes weights to Float32 (+480 MB instant WASM spike on iOS).
    graphOptimizationLevel: "disabled",
    ...(freeDimensionOverrides ? { freeDimensionOverrides } : {}),
    ...(opts.backend === "webgpu" && enableGraphCapture ? { enableGraphCapture: true } : {}),
    ...opts.sessionOptions,
    executionProviders,
  };

  let rawSession: Awaited<ReturnType<RawOrtModule["InferenceSession"]["create"]>>;
  try {
    rawSession = await ort.InferenceSession.create(modelBytes, sessionOpts);
  } catch (err) {
    if (sessionOpts.enableGraphCapture) {
      const retryOpts = { ...sessionOpts };
      delete retryOpts.enableGraphCapture;
      rawSession = await ort.InferenceSession.create(modelBytes, retryOpts);
    } else {
      throw err;
    }
  }
  return wrapRawOrtSession(
    ort as unknown as Pick<typeof OrtTypes, "Tensor"> & Pick<RawOrtModule, "Tensor">,
    rawSession,
    opts.backend
  );
}
