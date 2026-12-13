import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildSideStoreSource } from "./generate-sidestore-source.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const GENERATOR = resolve(__dirname, "generate-sidestore-source.mjs");

test("buildSideStoreSource emits valid SideStore v2 schema", () => {
  const digest = "a".repeat(64);
  const src = buildSideStoreSource({
    repo: "Mqsirrel/yt-clean-pipeline",
    version: "2.2.1",
    tag: "ios-v2.2.1",
    ipaSizeBytes: 12_345_678,
    ipaSha256: digest,
    releaseDateIso: "2026-12-13T00:00:00.000Z",
    notes: "Test release",
  });

  assert.equal(src.apps.length, 1);
  const app = src.apps[0];
  assert.equal(app.bundleIdentifier, "com.mqsirrel.ytclean");
  assert.equal(app.versions[0].version, "2.2.1");
  assert.equal(app.versions[0].size, 12_345_678);
  assert.equal(app.versions[0].sha256, digest);
  assert.equal(app.versions[0].minOSVersion, "18.0");
  assert.equal(
    app.versions[0].downloadURL,
    "https://github.com/Mqsirrel/yt-clean-pipeline/releases/download/ios-v2.2.1/YTClean-unsigned.ipa"
  );
  assert.equal(
    app.iconURL,
    "https://raw.githubusercontent.com/Mqsirrel/yt-clean-pipeline/main/pwa/public/icons/icon-512.png"
  );
});

test("CLI writes sidestore-source.json with exact file size and sha256", () => {
  const dir = mkdtempSync(join(tmpdir(), "sidestore-test-"));
  try {
    const fakeIpa = join(dir, "YTClean-unsigned.ipa");
    const outJson = join(dir, "sidestore-source.json");
    writeFileSync(fakeIpa, Buffer.from("PK\x03\x04fake-ipa-payload"));

    execFileSync(
      process.execPath,
      [
        GENERATOR,
        "--ipa",
        fakeIpa,
        "--version",
        "2.2.1",
        "--tag",
        "ios-v2.2.1",
        "--out",
        outJson,
      ],
      { stdio: "pipe" }
    );

    const parsed = JSON.parse(readFileSync(outJson, "utf8"));
    assert.equal(parsed.apps[0].versions[0].size, 20);
    assert.match(parsed.apps[0].versions[0].sha256, /^[0-9a-f]{64}$/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
