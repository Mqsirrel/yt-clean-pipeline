import {
  applyMultiBandWienerInPlace,
  type MultiBandWienerBuffers,
  type MultiBandWienerOptions,
} from "./spectralClean.ts";

/** WGSL compute shader applying batched 4-band posterior Wiener + M/S bleed cleanup in-place. */
export const WIENER_MS_WGSL = /* wgsl */ `
struct Params {
  len: u32,
  dim_f: u32,
  t_frames: u32,
  is_mono: u32,
  wiener_knee: f32,
  wiener_gamma: f32,
  wiener_floor: f32,
  sample_rate: f32,
  n_fft: f32,
  mid_side_suppress: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mix_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> post_buf: array<f32>;

@compute @workgroup_size(64)
fn compute_post(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.len) { return; }
  let base = idx * 4u;
  let vlr = out_buf[base];
  let vli = out_buf[base + 1u];
  let mlr = mix_buf[base] - vlr;
  let mli = mix_buf[base + 1u] - vli;
  var vp = vlr * vlr + vli * vli;
  var mp = mlr * mlr + mli * mli;
  if (params.is_mono == 0u) {
    let vrr = out_buf[base + 2u];
    let vri = out_buf[base + 3u];
    let mrr = mix_buf[base + 2u] - vrr;
    let mri = mix_buf[base + 3u] - vri;
    vp = 0.5 * (vp + vrr * vrr + vri * vri);
    mp = 0.5 * (mp + mrr * mrr + mri * mri);
  }
  post_buf[idx] = vp / (vp + mp + 1e-10);
}

@compute @workgroup_size(64)
fn apply_wiener(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.len) { return; }
  let t = idx / params.dim_f;
  let f = idx - t * params.dim_f;

  var p_t = post_buf[idx];
  if (params.t_frames >= 3u && t > 0u && t + 1u < params.t_frames) {
    p_t = 0.2 * post_buf[idx - params.dim_f] + 0.6 * p_t + 0.2 * post_buf[idx + params.dim_f];
  }
  var val = p_t;
  if (params.dim_f > 2u && f > 0u && f + 1u < params.dim_f) {
    val = 0.15 * post_buf[idx - 1u] + 0.7 * p_t + 0.15 * post_buf[idx + 1u];
  }

  let hz = (f32(f) * params.sample_rate) / max(1.0, params.n_fft);
  var knee = params.wiener_knee;
  var gamma = params.wiener_gamma;
  var floor_g = params.wiener_floor;
  if (hz < 95.0) {
    knee = max(knee, 0.62);
    gamma = max(gamma, 1.55);
    floor_g = min(floor_g, 0.004);
  } else if (hz < 3800.0) {
    floor_g = min(floor_g, 0.014);
  } else if (hz < 10000.0) {
    knee = min(0.6, knee * 1.25);
    gamma = gamma * 1.2;
    floor_g = min(floor_g, 0.007);
  } else {
    knee = min(0.65, knee * 1.35);
    gamma = gamma * 1.25;
    floor_g = min(floor_g, 0.005);
  }

  let base = idx * 4u;
  var vlr = out_buf[base];
  var vli = out_buf[base + 1u];
  var vrr = out_buf[base + 2u];
  var vri = out_buf[base + 3u];

  if (params.wiener_knee > 0.0 && val < knee) {
    let ratio = clamp(val / max(1e-6, knee), 0.0, 1.0);
    let g = floor_g + (1.0 - floor_g) * pow(ratio, gamma);
    vlr *= g; vli *= g; vrr *= g; vri *= g;
  }

  if (params.is_mono == 0u && params.mid_side_suppress != 0u && hz >= 160.0 && val < 0.85) {
    let mid_re = 0.5 * (vlr + vrr);
    let mid_im = 0.5 * (vli + vri);
    var side_re = 0.5 * (vlr - vrr);
    var side_im = 0.5 * (vli - vri);
    let mid_pow = mid_re * mid_re + mid_im * mid_im;
    let side_pow = side_re * side_re + side_im * side_im;
    let ms_coh = mid_pow / (mid_pow + side_pow + 1e-10);
    let sg = 1.0 - (1.0 - max(0.0, val) / 0.85) * (1.0 - ms_coh) * 0.72;
    side_re *= sg; side_im *= sg;
    vlr = mid_re + side_re; vli = mid_im + side_im;
    vrr = mid_re - side_re; vri = mid_im - side_im;
  }

  out_buf[base] = vlr;
  out_buf[base + 1u] = vli;
  out_buf[base + 2u] = vrr;
  out_buf[base + 3u] = vri;
}
`;

export interface WebGpuBufferLike {
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

export interface WebGpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: unknown): { getBindGroupLayout(index: number): unknown };
  createBuffer(desc: { size: number; usage: number }): WebGpuBufferLike;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(i: number, bg: unknown): void;
      dispatchWorkgroups(x: number): void;
      end(): void;
    };
    copyBufferToBuffer(src: WebGpuBufferLike, so: number, dst: WebGpuBufferLike, d: number, len: number): void;
    finish(): unknown;
  };
  queue: {
    writeBuffer(buf: WebGpuBufferLike, offset: number, data: ArrayBuffer | Float32Array): void;
    submit(cmds: unknown[]): void;
  };
}

export interface WebGpuSpectralRunner {
  readonly enabled: boolean;
  applyWienerAndMidSide: (
    mixReL: Float32Array,
    mixImL: Float32Array,
    mixReR: Float32Array | null,
    mixImR: Float32Array | null,
    outReL: Float32Array,
    outImL: Float32Array,
    outReR: Float32Array | null,
    outImR: Float32Array | null,
    T: number,
    dimF: number,
    isMono: boolean,
    buffers: MultiBandWienerBuffers,
    opts: MultiBandWienerOptions
  ) => Promise<void>;
  dispose: () => void;
}

/**
 * Creates a WebGPU compute helper for batched spectral cleanup that falls back cleanly
 * to CPU `applyMultiBandWienerInPlace` whenever WebGPU adapters or shaders aren't available.
 */
export function createWebGpuSpectralRunner(device?: WebGpuDeviceLike | null): WebGpuSpectralRunner {
  const gpuDevice = device ?? null;
  let pipelines: {
    post: { getBindGroupLayout(index: number): unknown };
    apply: { getBindGroupLayout(index: number): unknown };
  } | null = null;

  function ensurePipelines() {
    if (!gpuDevice || typeof gpuDevice.createShaderModule !== "function") return null;
    if (pipelines) return pipelines;
    try {
      const mod = gpuDevice.createShaderModule({ code: WIENER_MS_WGSL });
      pipelines = {
        post: gpuDevice.createComputePipeline({
          layout: "auto",
          compute: { module: mod, entryPoint: "compute_post" },
        }),
        apply: gpuDevice.createComputePipeline({
          layout: "auto",
          compute: { module: mod, entryPoint: "apply_wiener" },
        }),
      };
      return pipelines;
    } catch {
      return null;
    }
  }

  return {
    enabled: Boolean(gpuDevice),
    async applyWienerAndMidSide(
      mixReL, mixImL, mixReR, mixImR, outReL, outImL, outReR, outImR,
      T, dimF, isMono, buffers, opts
    ): Promise<void> {
      const p = ensurePipelines();
      const specLen = T * dimF;
      const gAny = globalThis as unknown as {
        GPUBufferUsage?: Record<string, number>;
        GPUMapMode?: Record<string, number>;
      };
      const BufUsage = gAny.GPUBufferUsage;
      const MapMode = gAny.GPUMapMode;
      if (!p || !gpuDevice || specLen < 2048 || !BufUsage || !MapMode) {
        applyMultiBandWienerInPlace(
          mixReL, mixImL, mixReR, mixImR, outReL, outImL, outReR, outImR,
          T, dimF, isMono, buffers, opts
        );
        return;
      }

      try {
        const packedMix = new Float32Array(specLen * 4);
        const packedOut = new Float32Array(specLen * 4);
        for (let i = 0; i < specLen; i++) {
          const b = i * 4;
          packedMix[b] = mixReL[i];
          packedMix[b + 1] = mixImL[i];
          packedMix[b + 2] = mixReR ? mixReR[i] : 0;
          packedMix[b + 3] = mixImR ? mixImR[i] : 0;
          packedOut[b] = outReL[i];
          packedOut[b + 1] = outImL[i];
          packedOut[b + 2] = outReR ? outReR[i] : 0;
          packedOut[b + 3] = outImR ? outImR[i] : 0;
        }
        const uniformData = new ArrayBuffer(48);
        const u32 = new Uint32Array(uniformData);
        const f32 = new Float32Array(uniformData);
        u32[0] = specLen;
        u32[1] = dimF;
        u32[2] = T;
        u32[3] = isMono ? 1 : 0;
        f32[4] = opts.wienerKnee;
        f32[5] = opts.wienerGamma ?? 1.2;
        f32[6] = opts.wienerFloor ?? 0.03;
        f32[7] = opts.sampleRate ?? 44100;
        f32[8] = opts.nFft ?? 6144;
        u32[9] = opts.midSideSuppress ? 1 : 0;

        const uBuf = gpuDevice.createBuffer({ size: 48, usage: BufUsage.UNIFORM | BufUsage.COPY_DST });
        const mBuf = gpuDevice.createBuffer({ size: packedMix.byteLength, usage: BufUsage.STORAGE | BufUsage.COPY_DST });
        const oBuf = gpuDevice.createBuffer({ size: packedOut.byteLength, usage: BufUsage.STORAGE | BufUsage.COPY_DST | BufUsage.COPY_SRC });
        const pBuf = gpuDevice.createBuffer({ size: specLen * 4, usage: BufUsage.STORAGE });
        const readBuf = gpuDevice.createBuffer({ size: packedOut.byteLength, usage: BufUsage.MAP_READ | BufUsage.COPY_DST });

        gpuDevice.queue.writeBuffer(uBuf, 0, uniformData);
        gpuDevice.queue.writeBuffer(mBuf, 0, packedMix);
        gpuDevice.queue.writeBuffer(oBuf, 0, packedOut);

        const bg = gpuDevice.createBindGroup({
          layout: p.post.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: mBuf } },
            { binding: 2, resource: { buffer: oBuf } },
            { binding: 3, resource: { buffer: pBuf } },
          ],
        });
        const wg = Math.ceil(specLen / 64);
        const enc = gpuDevice.createCommandEncoder();
        const pass1 = enc.beginComputePass();
        pass1.setPipeline(p.post);
        pass1.setBindGroup(0, bg);
        pass1.dispatchWorkgroups(wg);
        pass1.end();

        const pass2 = enc.beginComputePass();
        pass2.setPipeline(p.apply);
        pass2.setBindGroup(0, bg);
        pass2.dispatchWorkgroups(wg);
        pass2.end();

        enc.copyBufferToBuffer(oBuf, 0, readBuf, 0, packedOut.byteLength);
        gpuDevice.queue.submit([enc.finish()]);
        await readBuf.mapAsync(MapMode.READ);
        const mapped = new Float32Array(readBuf.getMappedRange());
        for (let i = 0; i < specLen; i++) {
          const b = i * 4;
          outReL[i] = mapped[b];
          outImL[i] = mapped[b + 1];
          if (outReR && outImR) {
            outReR[i] = mapped[b + 2];
            outImR[i] = mapped[b + 3];
          }
        }
        readBuf.unmap();
        uBuf.destroy(); mBuf.destroy(); oBuf.destroy(); pBuf.destroy(); readBuf.destroy();
      } catch {
        applyMultiBandWienerInPlace(
          mixReL, mixImL, mixReR, mixImR, outReL, outImL, outReR, outImR,
          T, dimF, isMono, buffers, opts
        );
      }
    },
    dispose() {
      pipelines = null;
    },
  };
}
