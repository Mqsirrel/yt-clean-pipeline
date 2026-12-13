import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, webkit, devices } from "@playwright/test";

let tmpDir = "";
let sampleMp4Bytes: number[] = [];

test.beforeAll(() => {
  tmpDir = mkdtempSync(join(tmpdir(), "ytclean-e2e-"));
  const mp4Path = join(tmpDir, "smoke.mp4");
  execFileSync(
    "ffmpeg",
    [
      "-y",
      "-f",
      "lavfi",
      "-i",
      "color=c=black:s=160x120:r=15:d=1.0",
      "-f",
      "lavfi",
      "-i",
      "sine=f=440:r=44100:d=1.0",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-c:a",
      "aac",
      "-movflags",
      "+faststart",
      "-shortest",
      mp4Path,
    ],
    { stdio: "ignore" }
  );
  sampleMp4Bytes = Array.from(readFileSync(mp4Path));
});

test.afterAll(() => {
  if (tmpDir) {
    rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("WebKit COOP/COEP isolation, SW OPFS 206 range streaming, and PlayerModal readyState >= 1", async ({
  baseURL,
}) => {
  const profileDir = mkdtempSync(join(tmpdir(), "ytclean-webkit-profile-"));
  const { defaultBrowserType: _ignored, ...safariDevice } = devices["Desktop Safari"];
  const context = await webkit.launchPersistentContext(profileDir, {
    ...safariDevice,
    baseURL: baseURL ?? "http://127.0.0.1:4173",
    headless: true,
  });
  try {
    const page = context.pages()[0] ?? (await context.newPage());
    await page.goto("/");

  // 1. Cross-Origin Isolation + SharedArrayBuffer
  const iso = await page.evaluate(() => ({
    crossOriginIsolated: window.crossOriginIsolated,
    hasSab: typeof SharedArrayBuffer === "function",
  }));
  expect(iso.crossOriginIsolated).toBe(true);
  expect(iso.hasSab).toBe(true);

  // 2. Wait for Service Worker activation and page control
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
  });
  const hasController = await page.evaluate(() => Boolean(navigator.serviceWorker.controller));
  if (!hasController) {
    await page.reload();
    await page.evaluate(async () => {
      await navigator.serviceWorker.ready;
    });
  }
  expect(await page.evaluate(() => Boolean(navigator.serviceWorker.controller))).toBe(true);

  // 3. Seed OPFS library/<id>.mp4 + metadata-only IndexedDB record (no blob)
  const clipId = "e2e-clip-1";
  await page.evaluate(
    async ({ bytes, id }) => {
      const data = new Uint8Array(bytes);
      const root = await navigator.storage.getDirectory();
      const libDir = await root.getDirectoryHandle("library", { create: true });
      const handle = await libDir.getFileHandle(`${id}.mp4`, { create: true });

      if (typeof (handle as FileSystemFileHandle & { createWritable?: unknown }).createWritable === "function") {
        const writable = await handle.createWritable();
        await writable.write(data);
        await writable.close();
      } else {
        // WebKit exposes createSyncAccessHandle only in Dedicated Workers
        const workerCode = `
          self.onmessage = async (e) => {
            try {
              const root = await navigator.storage.getDirectory();
              const lib = await root.getDirectoryHandle("library", { create: true });
              const h = await lib.getFileHandle(e.data.fileName, { create: true });
              const sync = await h.createSyncAccessHandle();
              sync.write(new Uint8Array(e.data.buf), { at: 0 });
              sync.flush();
              sync.close();
              self.postMessage({ ok: true });
            } catch (err) {
              self.postMessage({ ok: false, err: String(err) });
            }
          };
        `;
        const wUrl = URL.createObjectURL(new Blob([workerCode], { type: "text/javascript" }));
        try {
          await new Promise<void>((resolve, reject) => {
            const w = new Worker(wUrl);
            w.onmessage = (ev) => {
              w.terminate();
              if (ev.data?.ok) resolve();
              else reject(new Error(ev.data?.err || "OPFS worker seed failed"));
            };
            w.onerror = (err) => {
              w.terminate();
              reject(new Error(err.message || "OPFS worker error"));
            };
            const copy = data.slice().buffer;
            w.postMessage({ fileName: `${id}.mp4`, buf: copy }, [copy]);
          });
        } finally {
          URL.revokeObjectURL(wUrl);
        }
      }

      await new Promise<void>((resolve, reject) => {
        const req = indexedDB.open("ytclean-offline-v1", 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains("items")) {
            const store = db.createObjectStore("items", { keyPath: "id" });
            store.createIndex("createdAt", "createdAt", { unique: false });
          }
        };
        req.onerror = () => reject(req.error);
        req.onsuccess = () => {
          const db = req.result;
          const tx = db.transaction("items", "readwrite");
          tx.objectStore("items").put({
            id,
            title: "E2E Smoke Clip",
            filename: "E2E Smoke Clip [clean].mp4",
            mimeType: "video/mp4",
            hasVideo: true,
            sizeBytes: data.byteLength,
            durationSec: 1.0,
            engine: "On-device",
            preset: "Voice only",
            elapsedSec: 0.4,
            createdAt: new Date().toISOString(),
            storageBackend: "opfs",
            opfsPath: `library/${id}.mp4`,
          });
          tx.oncomplete = () => {
            db.close();
            resolve();
          };
          tx.onerror = () => {
            db.close();
            reject(tx.error);
          };
        };
      });
    },
    { bytes: sampleMp4Bytes, id: clipId }
  );

  // 4. Verify Service Worker serves HTTP 206 Partial Content directly from OPFS
  const rangeCheck = await page.evaluate(async (id) => {
    const res = await fetch(`./__local_media__/${encodeURIComponent(id)}`, {
      headers: { Range: "bytes=0-1023" },
    });
    const slice = new Uint8Array(await res.arrayBuffer());
    const brand = String.fromCharCode(slice[4] ?? 0, slice[5] ?? 0, slice[6] ?? 0, slice[7] ?? 0);
    return {
      status: res.status,
      acceptRanges: res.headers.get("accept-ranges"),
      contentRange: res.headers.get("content-range"),
      corp: res.headers.get("cross-origin-resource-policy"),
      len: slice.byteLength,
      brand,
    };
  }, clipId);

  expect(rangeCheck.status).toBe(206);
  expect(rangeCheck.acceptRanges).toBe("bytes");
  expect(rangeCheck.contentRange).toBe(`bytes 0-1023/${sampleMp4Bytes.length}`);
  expect(rangeCheck.corp).toBe("same-origin");
  expect(rangeCheck.len).toBe(1024);
  expect(rangeCheck.brand).toBe("ftyp");

  // 5. Reload so OfflineLibrary loads seeded metadata and open PlayerModal
  await page.reload();
  await page.getByText("E2E Smoke Clip").first().click();

  const video = page.locator("video");
  await expect(video).toBeVisible();
  const videoSrc = await video.getAttribute("src");
  expect(videoSrc).toContain(`/__local_media__/${clipId}`);

  await expect
    .poll(
      () =>
        video.evaluate((el: HTMLVideoElement) => ({
          ready: el.readyState >= 1 && el.duration > 0,
          hasError: Boolean(el.error),
        })),
      { timeout: 10_000 }
    )
    .toEqual({
      ready: true,
      hasError: false,
    });

  const mediaState = await video.evaluate((el: HTMLVideoElement) => ({
    readyState: el.readyState,
    duration: el.duration,
  }));
  expect(mediaState.readyState).toBeGreaterThanOrEqual(1);
  expect(mediaState.duration).toBeGreaterThan(0);
  } finally {
    await context.close();
    rmSync(profileDir, { recursive: true, force: true });
  }
});
