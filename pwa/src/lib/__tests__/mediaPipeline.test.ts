import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ALL_FORMATS, BlobSource, Input } from "mediabunny";
import { describe, expect, it } from "vitest";
import {
  computeMp4FastStartConfig,
  extractCompressedAudio,
  inspectMediaFile,
  remuxWithCleanM4a,
} from "../media.ts";

describe("media.ts real MP4 inspection & audio extraction", () => {
  it("inspects MP4 tracks, extracts audio-only M4A, and writes single-track MP4", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ytclean-media-"));
    try {
      const srcMp4 = join(dir, "sample.mp4");
      const cleanM4a = join(dir, "clean.m4a");
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "color=c=blue:s=64x64:d=0.5",
          "-f",
          "lavfi",
          "-i",
          "sine=f=330:d=0.5",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-shortest",
          srcMp4,
        ],
        { stdio: "ignore" }
      );
      execFileSync(
        "ffmpeg",
        ["-y", "-f", "lavfi", "-i", "sine=f=660:d=0.5", "-c:a", "aac", cleanM4a],
        { stdio: "ignore" }
      );

      const file = new File([readFileSync(srcMp4)], "sample.mp4", { type: "video/mp4" });
      const info = await inspectMediaFile(file);
      expect(info.hasVideo).toBe(true);
      expect(info.hasAudio).toBe(true);
      expect(info.videoCodec).toBe("avc");
      expect(info.audioCodec).toBe("aac");
      expect(info.durationSec).toBeGreaterThan(0.3);

      const extracted = await extractCompressedAudio(file);
      expect(extracted.hasVideo).toBe(true);
      const extInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(extracted.audioBlob),
      });
      try {
        expect(await extInput.getVideoTracks()).toHaveLength(0);
        expect(await extInput.getAudioTracks()).toHaveLength(1);
      } finally {
        extInput.dispose();
      }

      const single = await remuxWithCleanM4a(
        file,
        new Blob([readFileSync(cleanM4a)], { type: "audio/mp4" }),
        "sample",
        undefined,
        { dualTrack: false }
      );
      const singleInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(single.blob),
      });
      try {
        expect(await singleInput.getVideoTracks()).toHaveLength(1);
        expect(await singleInput.getAudioTracks()).toHaveLength(1);
      } finally {
        singleInput.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15000);
});

describe("dual-track MP4 remux", () => {
  it("muxes Dual-Track MP4 with Track 1 Clean (default) and Track 2 Original", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ytclean-dual-"));
    try {
      const origMp4 = join(dir, "orig.mp4");
      const cleanM4a = join(dir, "clean.m4a");
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "color=c=black:s=64x64:d=0.4",
          "-f",
          "lavfi",
          "-i",
          "sine=f=440:d=0.4",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-c:a",
          "aac",
          "-shortest",
          origMp4,
        ],
        { stdio: "ignore" }
      );
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-f",
          "lavfi",
          "-i",
          "sine=f=880:d=0.4",
          "-c:a",
          "aac",
          cleanM4a,
        ],
        { stdio: "ignore" }
      );

      const origFile = new File([readFileSync(origMp4)], "orig.mp4", { type: "video/mp4" });
      const cleanBlob = new Blob([readFileSync(cleanM4a)], { type: "audio/mp4" });

      const dual = await remuxWithCleanM4a(origFile, cleanBlob, "demo", undefined, {
        dualTrack: true,
      });

      const inspectInput = new Input({
        formats: ALL_FORMATS,
        source: new BlobSource(dual.blob),
      });
      try {
        const audioTracks = await inspectInput.getAudioTracks();
        const videoTracks = await inspectInput.getVideoTracks();
        expect(videoTracks).toHaveLength(1);
        expect(audioTracks).toHaveLength(2);
        expect(audioTracks[0].name).toBe("Clean");
        expect(audioTracks[1].name).toBe("Original");
        expect(audioTracks[0].disposition.default).toBe(true);
        expect(audioTracks[1].disposition.default).toBe(false);
      } finally {
        inspectInput.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15000);
});

describe("iOS playback compatibility (fastStart & SW byte-range server)", () => {
  it("enables fastStart reserve with safe packet ceilings for finite durations under 4h", () => {
    const shortCfg = computeMp4FastStartConfig(105.9);
    expect(shortCfg).toEqual({
      fastStart: "reserve",
      maxVideoPackets: Math.ceil(105.9 * 150) + 6000,
      maxAudioPackets: Math.ceil(105.9 * 100) + 6000,
    });

    const hourCfg = computeMp4FastStartConfig(3600);
    expect(hourCfg).toEqual({
      fastStart: "reserve",
      maxVideoPackets: 3600 * 150 + 6000,
      maxAudioPackets: 3600 * 100 + 6000,
    });

    expect(computeMp4FastStartConfig(0)).toEqual({
      fastStart: false,
      maxVideoPackets: undefined,
      maxAudioPackets: undefined,
    });
    expect(computeMp4FastStartConfig(Number.NaN)).toEqual({
      fastStart: false,
      maxVideoPackets: undefined,
      maxAudioPackets: undefined,
    });
    expect(computeMp4FastStartConfig(14401)).toEqual({
      fastStart: false,
      maxVideoPackets: undefined,
      maxAudioPackets: undefined,
    });
  });

  it("includes /__local_media__/ HTTP 206 byte-range server with CORP header in public/sw.js", () => {
    const swPath = join(__dirname, "../../../public/sw.js");
    const swSrc = readFileSync(swPath, "utf8");
    expect(swSrc).toContain("/__local_media__/");
    expect(swSrc).toContain("status: 206");
    expect(swSrc).toContain('"Accept-Ranges": "bytes"');
    expect(swSrc).toContain("Content-Range");
    expect(swSrc).toContain('"Cross-Origin-Resource-Policy": "same-origin"');
    const localIdx = swSrc.indexOf("/__local_media__/");
    const getOnlyIdx = swSrc.indexOf('if (req.method !== "GET") return;');
    expect(localIdx).toBeGreaterThan(-1);
    expect(getOnlyIdx).toBeGreaterThan(localIdx);
  });
});
