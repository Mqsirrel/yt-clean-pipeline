export const ALLOWED_PUSH_HOST_SUFFIXES = [
  ".push.apple.com",
  "fcm.googleapis.com",
  ".notify.windows.com",
  "updates.push.services.mozilla.com",
] as const;

export interface PushSubscriptionShape {
  endpoint: string;
  keys: {
    p256dh: string;
    auth: string;
  };
}

export interface SealedPushPayload {
  endpoint: string;
  keys: {
    p256dh: string;
    auth: string;
  };
  lang: "en" | "ar";
  exp: number;
}

const enc = new TextEncoder();
const dec = new TextDecoder("utf-8");

export function b64uEncode(data: Uint8Array | ArrayBuffer): string {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/=+$/g, "").replace(/\+/g, "-").replace(/\//g, "_");
}

export function b64uDecode(input: string): Uint8Array<ArrayBuffer> {
  const normalized = (input || "").replace(/-/g, "+").replace(/_/g, "/");
  const padLen = (4 - (normalized.length % 4)) % 4;
  const padded = normalized + "=".repeat(padLen);
  const bin = atob(padded);
  const out = new Uint8Array(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function concatBytes(...parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(new ArrayBuffer(total));
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

export function isAllowedPushEndpoint(endpoint: string): boolean {
  try {
    const url = new URL(endpoint);
    if (url.protocol !== "https:") return false;
    const host = url.hostname.toLowerCase();
    return ALLOWED_PUSH_HOST_SUFFIXES.some((suffix) =>
      suffix.startsWith(".") ? host.endsWith(suffix) : host === suffix || host.endsWith(`.${suffix}`)
    );
  } catch {
    return false;
  }
}

async function importSealKey(secretB64u: string): Promise<CryptoKey> {
  const secretBytes = enc.encode(secretB64u.trim());
  const hash = await crypto.subtle.digest("SHA-256", secretBytes);
  return crypto.subtle.importKey("raw", hash, { name: "AES-GCM" }, false, [
    "encrypt",
    "decrypt",
  ]);
}

export async function sealPushSubscription(
  sub: PushSubscriptionShape,
  secretB64u: string,
  meta: { lang: "en" | "ar" },
  ttlSec = 7200
): Promise<string> {
  if (!secretB64u?.trim()) {
    throw new Error("Push signing secret is missing.");
  }
  if (!sub || !isAllowedPushEndpoint(sub.endpoint)) {
    throw new Error("Unsupported or insecure push endpoint.");
  }
  if (!sub.keys?.p256dh || !sub.keys?.auth) {
    throw new Error("Push subscription missing encryption keys.");
  }

  const key = await importSealKey(secretB64u);
  const iv = crypto.getRandomValues(new Uint8Array(new ArrayBuffer(12)));
  const payload: SealedPushPayload = {
    endpoint: sub.endpoint,
    keys: {
      p256dh: sub.keys.p256dh,
      auth: sub.keys.auth,
    },
    lang: meta.lang === "ar" ? "ar" : "en",
    exp: Date.now() + Math.max(60, ttlSec) * 1000,
  };
  const ct = await crypto.subtle.encrypt(
    { name: "AES-GCM", iv },
    key,
    enc.encode(JSON.stringify(payload))
  );
  return `v1.${b64uEncode(concatBytes(iv, new Uint8Array(ct)))}`;
}

export async function unsealPushSubscription(
  token: string,
  secretB64u: string,
  nowMs: number = Date.now()
): Promise<Omit<SealedPushPayload, "exp">> {
  if (!token || !token.startsWith("v1.")) {
    throw new Error("Invalid push token format.");
  }
  if (!secretB64u?.trim()) {
    throw new Error("Push signing secret is missing.");
  }
  const combined = b64uDecode(token.slice(3));
  if (combined.length <= 12) {
    throw new Error("Malformed push token payload.");
  }
  const iv = combined.subarray(0, 12);
  const ct = combined.subarray(12);
  const key = await importSealKey(secretB64u);
  const pt = await crypto.subtle.decrypt({ name: "AES-GCM", iv }, key, ct);
  const parsed = JSON.parse(dec.decode(pt)) as Partial<SealedPushPayload>;
  if (!parsed?.endpoint || !isAllowedPushEndpoint(parsed.endpoint)) {
    throw new Error("Unsealed push endpoint is disallowed.");
  }
  if (!parsed.keys?.p256dh || !parsed.keys?.auth) {
    throw new Error("Unsealed push subscription missing keys.");
  }
  if (typeof parsed.exp !== "number" || parsed.exp <= nowMs) {
    throw new Error("Push token expired.");
  }
  return {
    endpoint: parsed.endpoint,
    keys: parsed.keys,
    lang: parsed.lang === "ar" ? "ar" : "en",
  };
}

export async function signVapidJwt(
  audience: string,
  subject: string,
  privateJwkJson: string,
  nowSec: number = Math.floor(Date.now() / 1000)
): Promise<string> {
  const jwk = JSON.parse(privateJwkJson) as JsonWebKey & { x?: string; y?: string };
  if (!jwk.x || !jwk.y || !jwk.d) {
    throw new Error("VAPID private JWK must include x, y, and d coordinates.");
  }

  const headerB64u = b64uEncode(enc.encode(JSON.stringify({ typ: "JWT", alg: "ES256" })));
  const payloadB64u = b64uEncode(
    enc.encode(
      JSON.stringify({
        aud: audience,
        exp: nowSec + 12 * 3600,
        sub: subject,
      })
    )
  );
  const unsigned = `${headerB64u}.${payloadB64u}`;

  const key = await crypto.subtle.importKey(
    "jwk",
    {
      kty: "EC",
      crv: "P-256",
      x: jwk.x,
      y: jwk.y,
      d: jwk.d,
    },
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign"]
  );

  // Web Crypto ECDSA on P-256 produces raw IEEE P1363 64-byte (r || s), matching JWS ES256.
  const sig = await crypto.subtle.sign(
    { name: "ECDSA", hash: { name: "SHA-256" } },
    key,
    enc.encode(unsigned)
  );
  const jwt = `${unsigned}.${b64uEncode(sig)}`;

  const pubKeyRaw = concatBytes(new Uint8Array([0x04]), b64uDecode(jwk.x), b64uDecode(jwk.y));
  return `vapid t=${jwt}, k=${b64uEncode(pubKeyRaw)}`;
}

async function hkdfSha256(
  salt: Uint8Array<ArrayBuffer>,
  ikm: Uint8Array<ArrayBuffer>,
  info: Uint8Array<ArrayBuffer>,
  lengthBytes: number
): Promise<Uint8Array<ArrayBuffer>> {
  const ikmKey = await crypto.subtle.importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    {
      name: "HKDF",
      hash: "SHA-256",
      salt,
      info,
    },
    ikmKey,
    lengthBytes * 8
  );
  return new Uint8Array(bits);
}

/**
 * RFC 8291 (aes128gcm) Web Push payload encryption using native Web Crypto primitives.
 */
export async function encryptWebPushPayload(
  plaintextUtf8: Uint8Array,
  uaPubB64u: string,
  authB64u: string
): Promise<Uint8Array<ArrayBuffer>> {
  const uaPubRaw = b64uDecode(uaPubB64u);
  const authSecret = b64uDecode(authB64u);
  if (uaPubRaw.length !== 65 || uaPubRaw[0] !== 0x04) {
    throw new Error("Invalid subscriber P-256 public key.");
  }
  if (authSecret.length !== 16) {
    throw new Error("Invalid subscriber 16-byte auth secret.");
  }

  const uaKey = await crypto.subtle.importKey(
    "raw",
    uaPubRaw,
    { name: "ECDH", namedCurve: "P-256" },
    false,
    []
  );

  const asKeyPair = (await crypto.subtle.generateKey(
    { name: "ECDH", namedCurve: "P-256" },
    true,
    ["deriveBits"]
  )) as CryptoKeyPair;
  const asPubRaw = new Uint8Array(await crypto.subtle.exportKey("raw", asKeyPair.publicKey));

  const sharedBits = await crypto.subtle.deriveBits(
    { name: "ECDH", public: uaKey },
    asKeyPair.privateKey,
    256
  );
  const sharedSecret = new Uint8Array(sharedBits);

  const keyInfo = concatBytes(enc.encode("WebPush: info\0"), uaPubRaw, asPubRaw);
  const ikm = await hkdfSha256(authSecret, sharedSecret, keyInfo, 32);

  const salt = crypto.getRandomValues(new Uint8Array(new ArrayBuffer(16)));
  const cek = await hkdfSha256(salt, ikm, enc.encode("Content-Encoding: aes128gcm\0"), 16);
  const nonce = await hkdfSha256(salt, ikm, enc.encode("Content-Encoding: nonce\0"), 12);

  const aesKey = await crypto.subtle.importKey("raw", cek, { name: "AES-GCM" }, false, [
    "encrypt",
  ]);
  const paddedPlaintext = concatBytes(plaintextUtf8, new Uint8Array([0x02]));
  const ciphertext = new Uint8Array(
    await crypto.subtle.encrypt({ name: "AES-GCM", iv: nonce }, aesKey, paddedPlaintext)
  );

  const header = new Uint8Array(new ArrayBuffer(21));
  header.set(salt, 0);
  new DataView(header.buffer).setUint32(16, 4096, false);
  header[20] = asPubRaw.length; // 65

  return concatBytes(header, asPubRaw, ciphertext);
}
