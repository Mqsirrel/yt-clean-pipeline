import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const DEFAULT_REPO = "Mqsirrel/yt-clean-pipeline";
const BUNDLE_ID = "com.mqsirrel.ytclean";
const APP_NAME = "YT Clean";
const MIN_IOS_VERSION = "18.0";

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i];
    if (!key.startsWith("--")) continue;
    const name = key.slice(2);
    const val = argv[i + 1];
    if (val === undefined || val.startsWith("--")) {
      throw new Error(`Missing value for --${name}`);
    }
    out[name] = val;
    i += 1;
  }
  return out;
}

export function buildSideStoreSource({
  repo = DEFAULT_REPO,
  version,
  tag,
  ipaSizeBytes,
  ipaSha256,
  releaseDateIso,
  notes,
}) {
  if (!version) throw new Error("version is required");
  if (!tag) throw new Error("tag is required");
  if (!Number.isFinite(ipaSizeBytes) || ipaSizeBytes <= 0) {
    throw new Error("ipaSizeBytes must be a positive integer");
  }
  if (!/^[0-9a-f]{64}$/i.test(ipaSha256 || "")) {
    throw new Error("ipaSha256 must be a 64-char hex digest");
  }

  const downloadURL = `https://github.com/${repo}/releases/download/${tag}/YTClean-unsigned.ipa`;
  const iconURL = `https://raw.githubusercontent.com/${repo}/main/pwa/public/icons/icon-512.png`;
  const versionEntry = {
    version,
    date: releaseDateIso,
    localizedDescription:
      notes || "Battery-safe YT Clean iOS shell built for SideStore and iPhone 15 Pro Max.",
    downloadURL,
    size: ipaSizeBytes,
    sha256: ipaSha256.toLowerCase(),
    minOSVersion: MIN_IOS_VERSION,
  };

  return {
    name: "YT Clean iOS Releases",
    identifier: `${BUNDLE_ID}.source`,
    subtitle: "Official YT Clean unsigned IPA releases for SideStore",
    website: `https://github.com/${repo}`,
    sourceURL: `https://github.com/${repo}/releases/latest/download/sidestore-source.json`,
    iconURL,
    apps: [
      {
        name: APP_NAME,
        bundleIdentifier: BUNDLE_ID,
        developerName: "Mqsirrel",
        subtitle: "On-device AI music removal for videos & audio",
        localizedDescription:
          "Clean background music from videos and voice recordings on iPhone 15 Pro Max (A17 Pro ANE) or offload long clips to Colab/HF.",
        iconURL,
        tintColor: "#0ea5e9",
        category: "utilities",
        versions: [versionEntry],
        appPermissions: {
          entitlements: [],
          privacy: {
            NSPhotoLibraryUsageDescription:
              "YT Clean needs access to your Photos library to import videos for on-device music removal.",
            NSPhotoLibraryAddUsageDescription:
              "YT Clean needs permission to save cleaned videos back to your Photos library.",
          },
        },
      },
    ],
    news: [],
  };
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const ipaPath = resolve(args.ipa || "");
  const outPath = resolve(args.out || "");
  const version = args.version;
  const tag = args.tag;
  const repo = args.repo || DEFAULT_REPO;

  if (!args.ipa || !args.out || !version || !tag) {
    throw new Error(
      "Usage: node generate-sidestore-source.mjs --ipa <path> --version <semver> --tag <tag> --out <json> [--repo <owner/name>] [--notes <text>]"
    );
  }

  const ipaBytes = readFileSync(ipaPath);
  const ipaSizeBytes = statSync(ipaPath).size;
  const ipaSha256 = createHash("sha256").update(ipaBytes).digest("hex");

  const payload = buildSideStoreSource({
    repo,
    version,
    tag,
    ipaSizeBytes,
    ipaSha256,
    releaseDateIso: new Date().toISOString(),
    notes: args.notes,
  });

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  console.log(`[sidestore-source] Wrote ${outPath} (size=${ipaSizeBytes}, sha256=${ipaSha256})`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main();
}
