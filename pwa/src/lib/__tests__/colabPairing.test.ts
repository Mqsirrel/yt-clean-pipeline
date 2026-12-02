import { afterEach, describe, expect, it, vi } from "vitest";
import type { D1DatabaseLike } from "../analytics/sanitize.ts";
import {
  deriveColabPairing,
  generatePairingCode,
  isValidPairingCode,
  reconnectPairedColab,
} from "../colabPairing.ts";
import {
  COLAB_RENDEZVOUS_TTL_MS,
  handleColabRendezvous,
} from "../colabRendezvous.ts";
import { redactSecrets } from "../redact.ts";

interface Row {
  pair_id: string;
  reg_hash: string;
  tunnel_url: string;
  updated_at: number;
}

function createMemoryD1(): D1DatabaseLike {
  const rows = new Map<string, Row>();
  return {
    async batch() {
      return [];
    },
    prepare(sql: string) {
      let args: unknown[] = [];
      const stmt = {
        bind(...values: unknown[]) {
          args = values;
          return stmt;
        },
        async first<T = Record<string, unknown>>() {
          if (sql.startsWith("SELECT tunnel_url, updated_at FROM colab_rendezvous")) {
            const row = rows.get(String(args[0]));
            return (row ? { tunnel_url: row.tunnel_url, updated_at: row.updated_at } : null) as T | null;
          }
          if (sql.startsWith("SELECT reg_hash FROM colab_rendezvous")) {
            const row = rows.get(String(args[0]));
            return (row ? { reg_hash: row.reg_hash } : null) as T | null;
          }
          return null;
        },
        async all<T = Record<string, unknown>>() {
          return { results: [] as T[] };
        },
        async run() {
          if (sql.startsWith("INSERT INTO colab_rendezvous")) {
            const [pair_id, reg_hash, tunnel_url, updated_at] = args;
            rows.set(String(pair_id), {
              pair_id: String(pair_id),
              reg_hash: String(reg_hash),
              tunnel_url: String(tunnel_url),
              updated_at: Number(updated_at),
            });
          } else if (sql.startsWith("DELETE FROM colab_rendezvous WHERE updated_at <")) {
            const cutoff = Number(args[0]);
            for (const [k, v] of rows.entries()) {
              if (v.updated_at < cutoff) rows.delete(k);
            }
          }
          return { success: true };
        },
      };
      return stmt;
    },
  };
}

describe("colabPairing & colabRendezvous", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("derives deterministic pairId, regKey, and session token matching Python", async () => {
    const derived = await deriveColabPairing("ytclean-pair-test-vector-0001");
    expect(derived).toEqual({
      pairId: "9be89e3bcd470c549a5e4aec8d562cd083aa3be55a96db542237eb7595cc1ff5",
      regKey: "f10f38c0fd9283e99fbf944a02571b44b320cf70771e7919e6b0481e2b4cf41f",
      token: "1ff7a220a4c06e46013d6f93e4e53facb879068caafdb3e16bf24e45bc66ee46",
    });

    const generated = generatePairingCode();
    expect(isValidPairingCode(generated)).toBe(true);
    expect(isValidPairingCode("short")).toBe(false);
    expect(isValidPairingCode("has spaces inside code")).toBe(false);
  });

  it("registers, updates, authorizes, validates URLs, and expires tunnels in D1 rendezvous", async () => {
    const db = createMemoryD1();
    const { pairId, regKey } = await deriveColabPairing("ytclean-pair-test-vector-0001");
    const t0 = 1_700_000_000_000;

    // 1. Register with normalized origin
    const regReq = new Request("https://yt-clean.mqrin.workers.dev/api/colab/register", {
      method: "POST",
      body: JSON.stringify({
        pairId,
        regKey,
        tunnelUrl: "https://demo-gpu-1.trycloudflare.com/some/path",
      }),
    });
    const regRes = await handleColabRendezvous(regReq, new URL(regReq.url), { ANALYTICS_DB: db }, t0);
    expect(regRes.status).toBe(200);

    // 2. Lookup returns normalized tunnel
    const lookReq = new Request(
      `https://yt-clean.mqrin.workers.dev/api/colab/lookup?pairId=${pairId}`
    );
    const lookRes = await handleColabRendezvous(lookReq, new URL(lookReq.url), { ANALYTICS_DB: db }, t0 + 1000);
    expect(lookRes.status).toBe(200);
    expect(await lookRes.json()).toEqual({
      found: true,
      tunnelUrl: "https://demo-gpu-1.trycloudflare.com",
      updatedAt: t0,
    });

    // 3. Wrong regKey is rejected with 403
    const wrongReq = new Request("https://yt-clean.mqrin.workers.dev/api/colab/register", {
      method: "POST",
      body: JSON.stringify({
        pairId,
        regKey: "a".repeat(64),
        tunnelUrl: "https://hijack.trycloudflare.com",
      }),
    });
    const wrongRes = await handleColabRendezvous(wrongReq, new URL(wrongReq.url), { ANALYTICS_DB: db }, t0 + 2000);
    expect(wrongRes.status).toBe(403);

    // 4. Rejects non-trycloudflare.com URLs and bad pairId
    const badHostReq = new Request("https://yt-clean.mqrin.workers.dev/api/colab/register", {
      method: "POST",
      body: JSON.stringify({ pairId, regKey, tunnelUrl: "https://evil.example.com" }),
    });
    expect(
      (await handleColabRendezvous(badHostReq, new URL(badHostReq.url), { ANALYTICS_DB: db }, t0)).status
    ).toBe(400);

    const badPairReq = new Request("https://yt-clean.mqrin.workers.dev/api/colab/lookup?pairId=abc");
    expect(
      (await handleColabRendezvous(badPairReq, new URL(badPairReq.url), { ANALYTICS_DB: db }, t0)).status
    ).toBe(400);

    // 5. Expired after TTL
    const expRes = await handleColabRendezvous(
      lookReq,
      new URL(lookReq.url),
      { ANALYTICS_DB: db },
      t0 + COLAB_RENDEZVOUS_TTL_MS + 1
    );
    expect(await expRes.json()).toEqual({ found: false });
  });

  it("reconnectPairedColab resolves tunnel via Worker lookup and authenticates with derived token", async () => {
    const code = "ytclean-pair-test-vector-0001";
    const expected = await deriveColabPairing(code);

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === `https://yt-clean.mqrin.workers.dev/api/colab/lookup?pairId=${expected.pairId}`) {
        return new Response(
          JSON.stringify({ found: true, tunnelUrl: "https://paired-l4.trycloudflare.com" }),
          { status: 200 }
        );
      }
      if (url === "https://paired-l4.trycloudflare.com/auth") {
        const headers = (init?.headers || {}) as Record<string, string>;
        expect(headers.Authorization).toBe(`Bearer ${expected.token}`);
        return new Response(
          JSON.stringify({ ok: true, gpuName: "NVIDIA L4", modelReady: true, activeJobs: 0, queueDepth: 0 }),
          { status: 200 }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const connected = await reconnectPairedColab(code, "https://yt-clean.mqrin.workers.dev/");
    expect(connected).not.toBeNull();
    expect(connected?.tunnelUrl).toBe("https://paired-l4.trycloudflare.com");
    expect(connected?.token).toBe(expected.token);
    expect(connected?.status.status).toBe("ready");
    expect(connected?.status.gpuTier).toBe("L4");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("redacts pairId and pair_code in telemetry/diagnostics strings", () => {
    const raw =
      "GET /api/colab/lookup?pairId=9be89e3bcd470c549a5e4aec8d562cd083aa3be55a96db542237eb7595cc1ff5&pair_code=secret123";
    const safe = redactSecrets(raw, 400);
    expect(safe).not.toContain("9be89e3bcd470c549a5e4aec8d562cd083aa3be55a96db542237eb7595cc1ff5");
    expect(safe).not.toContain("secret123");
    expect(safe).toContain("pairId=[REDACTED]");
    expect(safe).toContain("pair_code=[REDACTED]");
  });
});
