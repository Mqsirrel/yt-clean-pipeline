/**
 * End-to-end JS <-> Python parity check for Kim Vocal 2 FP16:
 * Runs a real 5.5s MUSDB clip through stitched kim-vocal2.fp16.onnx via onnxruntime-web (WASM)
 * using the TypeScript separateMdxChunk + SmoothRealFft(7680) engine, and asserts SNR >= 35 dB
 * against a Python reference float32 output passed via stdin/file.
 *
 * Usage: node pwa/scripts/verify-kim-wasm.mjs <in_stereo_f32_bin> <py_ref_f32_bin> <sample_count>
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "../node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs";
import { separateMdxChunk } from "../src/workers/mdxFastEngine.ts";
import { wrapRawOrtSession } from "../src/workers/ortSession.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pwaDir = path.resolve(__dirname, "..");

const [, , inPath, refPath, nStr] = process.argv;
if (!inPath || !refPath || !nStr) {
  console.error("Usage: node verify-kim-wasm.mjs <in.f32> <ref.f32> <samplesPerChannel>");
  process.exit(1);
}

const N = Number(nStr);
const inBuf = fs.readFileSync(inPath);
const refBuf = fs.readFileSync(refPath);
const inFlat = new Float32Array(inBuf.buffer, inBuf.byteOffset, inBuf.byteLength / 4);
const refFlat = new Float32Array(refBuf.buffer, refBuf.byteOffset, refBuf.byteLength / 4);
const chL = new Float32Array(inFlat.subarray(0, N));
const chR = new Float32Array(inFlat.subarray(N, 2 * N));

const meta = JSON.parse(fs.readFileSync(path.join(pwaDir, "src/workers/kimFastMeta.json"), "utf8"));
const parts = [];
for (let i = 0; i < meta.parts; i++) {
  parts.push(fs.readFileSync(path.join(pwaDir, "public/models/kim", `${meta.file}.part${i}`)));
}
const modelBytes = new Uint8Array(Buffer.concat(parts));

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = path.resolve(pwaDir, "node_modules/onnxruntime-web/dist/") + "/";
const rawSess = await ort.InferenceSession.create(modelBytes, {
  executionProviders: ["wasm"],
  enableCpuMemArena: false,
  enableMemPattern: false,
});
const sess = wrapRawOrtSession(ort, rawSess, "wasm");

const out = await separateMdxChunk([chL, chR], {
  session: sess,
  config: {
    nFft: meta.nFft,
    hop: meta.hop,
    dimF: meta.dimF,
    dimT: meta.dimT,
    compensate: meta.compensate,
  },
});
sess.free();

let sig = 0;
let err = 0;
for (let c = 0; c < 2; c++) {
  const refOffset = c * N;
  const estCh = out[c];
  for (let i = 0; i < N; i++) {
    const r = refFlat[refOffset + i];
    const d = r - estCh[i];
    sig += r * r;
    err += d * d;
  }
}
const snr = 10 * Math.log10((sig + 1e-12) / (err + 1e-12));
console.log(`[verify-kim-wasm] JS(onnxruntime-web 1.24 WASM) vs Python Ref SNR = ${snr.toFixed(2)} dB`);
if (snr < 35) {
  throw new Error(`JS-vs-Python parity SNR ${snr.toFixed(2)} dB < 35 dB`);
}
