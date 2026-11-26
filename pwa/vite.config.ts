import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

/**
 * Strip duplicate ORT .wasm files from dist/assets/ (already served via public/ort/
 * and chunked below Cloudflare Pages' 25 MiB file limit) and stub unused WebGL backend.
 */
function cloudflareOrtPlugin(): Plugin {
  const virtualWebglId = "\0virtual-ort-webgl-stub";
  return {
    name: "cloudflare-ort-plugin",
    resolveId(id) {
      if (id === "onnxruntime-web/webgl") {
        return virtualWebglId;
      }
      return null;
    },
    load(id) {
      if (id === virtualWebglId) {
        return "export default {};";
      }
      return null;
    },
    generateBundle(_opts, bundle) {
      for (const key of Object.keys(bundle)) {
        if (/ort-wasm-simd-threaded.*\.wasm$/i.test(key)) {
          delete bundle[key];
        }
      }
    },
  };
}

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "./",
  plugins: [react(), tailwindcss(), cloudflareOrtPlugin()],
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "@audio/neural-separate", "@audio/neural-runtime"],
  },
});
