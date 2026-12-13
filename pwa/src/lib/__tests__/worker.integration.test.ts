import { describe, expect, it } from "vitest";
import worker from "../../../worker.ts";
import type { D1DatabaseLike, D1PreparedStatementLike } from "../analytics/sanitize.ts";
import { getSplitModelsMap } from "../modelsManifest.ts";

type FetchEnv = Parameters<typeof worker.fetch>[1];

function createMockD1(): D1DatabaseLike {
  const rows = new Map<string, { pair_id: string; reg_hash: string; tunnel_url: string; updated_at: number }>();

  return {
    prepare(query: string): D1PreparedStatementLike {
      let bound: unknown[] = [];
      const stmt: D1PreparedStatementLike = {
        bind(...values: unknown[]) {
          bound = values;
          return stmt;
        },
        async first<T>() {
          if (query.includes("FROM colab_rendezvous")) {
            const pairId = String(bound[0] ?? "");
            const row = rows.get(pairId) ?? null;
            return row as T | null;
          }
          return null;
        },
        async all<T>() {
          return { results: [] as T[] };
        },
        async run() {
          if (query.includes("INSERT INTO colab_rendezvous")) {
            const [pairId, regHash, tunnelUrl, updatedAt] = bound;
            rows.set(String(pairId), {
              pair_id: String(pairId),
              reg_hash: String(regHash),
              tunnel_url: String(tunnelUrl),
              updated_at: Number(updatedAt),
            });
          } else if (query.includes("DELETE FROM colab_rendezvous")) {
            const cutoff = Number(bound[0]);
            for (const [k, v] of rows.entries()) {
              if (v.updated_at < cutoff) rows.delete(k);
            }
          }
          return { success: true };
        },
      };
      return stmt;
    },
    async batch() {
      return [];
    },
  };
}

function makeEnv(assets: Record<string, { body: string | Uint8Array; contentType: string }>): FetchEnv {
  return {
    ASSETS: {
      async fetch(req: Request): Promise<Response> {
        const path = new URL(req.url).pathname;
        const hit = assets[path];
        if (!hit) return new Response("Not Found", { status: 404 });
        const bytes = typeof hit.body === "string" ? new TextEncoder().encode(hit.body) : hit.body;
        const bodyBuf = new ArrayBuffer(bytes.byteLength);
        new Uint8Array(bodyBuf).set(bytes);
        return new Response(req.method === "HEAD" ? null : bodyBuf, {
          status: 200,
          headers: {
            "Content-Type": hit.contentType,
            "Content-Length": String(bytes.byteLength),
          },
        });
      },
    },
    ANALYTICS_DB: createMockD1(),
    ANALYTICS_ADMIN_KEY: "super-secret-admin-key",
  };
}

describe("Cloudflare Worker integration (worker.ts)", () => {
  it("enforces Safari-compatible COOP/COEP require-corp and CORP headers on HTML, JS, and SW", async () => {
    const env = makeEnv({
      "/": { body: "<!doctype html><html></html>", contentType: "text/html; charset=utf-8" },
      "/assets/index-abc123.js": { body: "console.log(1);", contentType: "text/javascript" },
      "/sw.js": { body: "self.addEventListener('fetch', () => {});", contentType: "text/javascript" },
    });

    for (const path of ["/", "/assets/index-abc123.js", "/sw.js"]) {
      const res = await worker.fetch(new Request(`https://yt-clean.example${path}`), env);
      expect(res.status).toBe(200);
      expect(res.headers.get("cross-origin-opener-policy")).toBe("same-origin");
      expect(res.headers.get("cross-origin-embedder-policy")).toBe("require-corp");
    }

    const jsRes = await worker.fetch(new Request("https://yt-clean.example/assets/index-abc123.js"), env);
    expect(jsRes.headers.get("cross-origin-resource-policy")).toBe("same-origin");
  });

  it("sets CORP same-origin on icons/images and cross-origin on /og-card.png", async () => {
    const env = makeEnv({
      "/icons/apple-touch-icon.png": { body: new Uint8Array([1, 2, 3]), contentType: "image/png" },
      "/images/dropzone-wave-light.webp": {
        body: new Uint8Array([4, 5, 6]),
        contentType: "image/webp",
      },
      "/og-card.png": { body: new Uint8Array([7, 8, 9]), contentType: "image/png" },
    });

    const iconRes = await worker.fetch(
      new Request("https://yt-clean.example/icons/apple-touch-icon.png"),
      env
    );
    expect(iconRes.status).toBe(200);
    expect(iconRes.headers.get("cross-origin-resource-policy")).toBe("same-origin");

    const imgRes = await worker.fetch(
      new Request("https://yt-clean.example/images/dropzone-wave-light.webp"),
      env
    );
    expect(imgRes.status).toBe(200);
    expect(imgRes.headers.get("cross-origin-resource-policy")).toBe("same-origin");

    const ogRes = await worker.fetch(new Request("https://yt-clean.example/og-card.png"), env);
    expect(ogRes.status).toBe(200);
    expect(ogRes.headers.get("cross-origin-resource-policy")).toBe("cross-origin");
  });

  it("streams SPLIT_MODELS parts seamlessly with accurate Content-Length and rejects bad methods/missing parts", async () => {
    const [splitPath, partsCount] = Object.entries(getSplitModelsMap())[0];
    const assets: Record<string, { body: Uint8Array; contentType: string }> = {};
    const expectedParts: Uint8Array[] = [];
    for (let i = 0; i < partsCount; i++) {
      const chunk = new Uint8Array([i + 1, i + 2, i + 3, i + 4]);
      expectedParts.push(chunk);
      assets[`${splitPath}.part${i}`] = { body: chunk, contentType: "application/octet-stream" };
    }

    const env = makeEnv(assets);
    const getRes = await worker.fetch(new Request(`https://yt-clean.example${splitPath}`), env);
    expect(getRes.status).toBe(200);
    expect(getRes.headers.get("content-length")).toBe(String(partsCount * 4));
    expect(getRes.headers.get("cross-origin-resource-policy")).toBe("same-origin");
    const bodyBytes = new Uint8Array(await getRes.arrayBuffer());
    expect(Array.from(bodyBytes)).toEqual(expectedParts.flatMap((p) => Array.from(p)));

    const headRes = await worker.fetch(
      new Request(`https://yt-clean.example${splitPath}`, { method: "HEAD" }),
      env
    );
    expect(headRes.status).toBe(200);
    expect(headRes.headers.get("content-length")).toBe(String(partsCount * 4));
    expect(new Uint8Array(await headRes.arrayBuffer())).toHaveLength(0);

    const postRes = await worker.fetch(
      new Request(`https://yt-clean.example${splitPath}`, { method: "POST" }),
      env
    );
    expect(postRes.status).toBe(405);

    delete assets[`${splitPath}.part${partsCount - 1}`];
    const missingRes = await worker.fetch(new Request(`https://yt-clean.example${splitPath}`), env);
    expect(missingRes.status).toBe(404);
  });

  it("fails closed on /api/analytics/summary without admin auth and handles /api/colab rendezvous", async () => {
    const env = makeEnv({});
    const unauth = await worker.fetch(
      new Request("https://yt-clean.example/api/analytics/summary"),
      env
    );
    expect(unauth.status).toBe(401);

    const pairId = "a".repeat(64);
    const regKey = "b".repeat(64);
    const regRes = await worker.fetch(
      new Request("https://yt-clean.example/api/colab/register", {
        method: "POST",
        body: JSON.stringify({
          pairId,
          regKey,
          tunnelUrl: "https://demo-tunnel.trycloudflare.com/ignored-path",
        }),
      }),
      env
    );
    expect(regRes.status).toBe(200);

    const lookupRes = await worker.fetch(
      new Request(`https://yt-clean.example/api/colab/lookup?pairId=${pairId}`),
      env
    );
    expect(lookupRes.status).toBe(200);
    const lookupJson = (await lookupRes.json()) as { found: boolean; tunnelUrl: string };
    expect(lookupJson.found).toBe(true);
    expect(lookupJson.tunnelUrl).toBe("https://demo-tunnel.trycloudflare.com");
  });
});
