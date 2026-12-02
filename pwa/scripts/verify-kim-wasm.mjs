/**
 * End-to-end JS <-> Python parity check for MDX-9703 & Kim Vocal 2 FP16:
 * Runs a real MUSDB clip through mdx-9703.fp16.onnx or stitched kim-vocal2.fp16.onnx via
 * onnxruntime-web (WASM) using separateMdxChunk + SmoothRealFft(6144/7680), and asserts
 * SNR >= 35 dB against a Python reference float32 output.
 *
 * Usage: node --experimental-strip-types pwa/scripts/verify-kim-wasm.mjs <in.f32> <ref.f32> <N> [--model mdx|kim] [--dim-t 128|256]
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "../node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs";
import { separateMdxChunk } from "../src/workers/mdxFastEngine.ts";
import { wrapRawOrtSession } from "../src/workers/ortSession.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pwaDir = path.resolve(__dirname, "..");

const args = process.argv.slice(2);
const pos = [];
let model = "kim";
let dimTOverride = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--model" && args[i + 1]) {
    model = args[++i];
  } else if (args[i] === "--dim-t" && args[i + 1]) {
    dimTOverride = Number(args[++i]);
  } else {
    pos.push(args[i]);
  }
}

const [inPath, refPath, nStr] = pos;
if (!inPath || !refPath || !nStr) {
  console.error("Usage: node verify-kim-wasm.mjs <in.f32> <ref.f32> <samplesPerChannel> [--model mdx|kim] [--dim-t 128|256]");
  process.exit(1);
}

const N = Number(nStr);
const inBuf = fs.readFileSync(inPath);
const refBuf = fs.readFileSync(refPath);
const inFlat = new Float32Array(inBuf.buffer, inBuf.byteOffset, inBuf.byteLength / 4);
const refFlat = new Float32Array(refBuf.buffer, refBuf.byteOffset, refBuf.byteLength / 4);
const chL = new Float32Array(inFlat.subarray(0, N));
const chR = new Float32Array(inFlat.subarray(N, 2 * N));

const manifestPath = path.join(pwaDir, "models.manifest.json");
const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const modelKey = model === "mdx" ? "mdx" : "kim";
const entry = manifest.models[modelKey];
const meta = entry.mdx;
const modelDir = path.join(pwaDir, "public/models", entry.dir);

let modelBytes;
if (entry.parts <= 1) {
  modelBytes = new Uint8Array(fs.readFileSync(path.join(modelDir, entry.file)));
} else {
  const parts = [];
  for (let i = 0; i < entry.parts; i++) {
    parts.push(fs.readFileSync(path.join(modelDir, `${entry.file}.part${i}`)));
  }
  modelBytes = new Uint8Array(Buffer.concat(parts));
}

const dimT = dimTOverride || meta.dimT;
const tileOverlapFrames = dimT <= 128 ? 16 : 32;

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
    dimT,
    tileOverlapFrames,
    compensate: meta.compensate,
    wienerKnee: 0,
    hfAirPreserve: false,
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
console.log(`[verify-wasm] ${model} (nFft=${meta.nFft}, T=${dimT}) JS(ort-web 1.24 WASM) vs Python Ref SNR = ${snr.toFixed(2)} dB`);
if (snr < 35) {
  throw new Error(`JS-vs-Python parity SNR ${snr.toFixed(2)} dB < 35 dB`);
}
