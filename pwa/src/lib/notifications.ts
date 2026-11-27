export type NotifPermission = "granted" | "denied" | "default" | "unsupported";

const enc = new TextEncoder();
void enc;

export function getNotificationPermission(): NotifPermission {
  if (typeof globalThis.Notification === "undefined") {
    return "unsupported";
  }
  const perm = globalThis.Notification.permission;
  if (perm === "granted" || perm === "denied" || perm === "default") {
    return perm;
  }
  return "unsupported";
}

export async function requestNotificationPermission(): Promise<NotifPermission> {
  if (typeof globalThis.Notification === "undefined") {
    return "unsupported";
  }
  try {
    const result = await globalThis.Notification.requestPermission();
    return result === "granted" || result === "denied" || result === "default"
      ? result
      : "unsupported";
  } catch {
    return getNotificationPermission();
  }
}

function urlBase64ToUint8Array(base64String: string): Uint8Array<ArrayBuffer> {
  const padding = "=".repeat((4 - (base64String.length % 4)) % 4);
  const base64 = (base64String + padding).replace(/-/g, "+").replace(/_/g, "/");
  const rawData = atob(base64);
  const output = new Uint8Array(new ArrayBuffer(rawData.length));
  for (let i = 0; i < rawData.length; i++) {
    output[i] = rawData.charCodeAt(i);
  }
  return output;
}

export function isPushSupportedInBrowser(): boolean {
  return (
    typeof navigator !== "undefined" &&
    "serviceWorker" in navigator &&
    typeof globalThis.PushManager !== "undefined"
  );
}

/**
 * Best-effort Web Push subscription + Worker seal so Cloud Boost can send
 * a real Lock-Screen push notification on iOS even after leaving the PWA.
 */
export async function ensurePushToken(
  baseUrl: string,
  lang: "en" | "ar"
): Promise<string | null> {
  if (getNotificationPermission() !== "granted" || !isPushSupportedInBrowser()) {
    return null;
  }

  try {
    const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
    const keyRes = await fetch(`${normalizedBase}api/push/vapid-public-key`, {
      cache: "no-store",
    });
    if (!keyRes.ok) return null;
    const keyJson = (await keyRes.json()) as { enabled?: boolean; publicKey?: string | null };
    if (!keyJson?.enabled || !keyJson.publicKey) {
      return null;
    }

    const reg = await Promise.race([
      navigator.serviceWorker.ready,
      new Promise<null>((resolve) => setTimeout(() => resolve(null), 1500)),
    ]);
    if (!reg || !reg.pushManager) {
      return null;
    }

    let sub = await reg.pushManager.getSubscription();
    if (!sub) {
      sub = await reg.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: urlBase64ToUint8Array(keyJson.publicKey),
      });
    }
    const subJson = sub.toJSON();
    if (!subJson.endpoint || !subJson.keys?.p256dh || !subJson.keys?.auth) {
      return null;
    }

    const sealRes = await fetch(`${normalizedBase}api/push/seal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subscription: {
          endpoint: subJson.endpoint,
          keys: {
            p256dh: subJson.keys.p256dh,
            auth: subJson.keys.auth,
          },
        },
        lang,
      }),
    });
    if (!sealRes.ok) return null;
    const sealed = (await sealRes.json()) as { pushToken?: string };
    return typeof sealed?.pushToken === "string" && sealed.pushToken ? sealed.pushToken : null;
  } catch {
    return null;
  }
}

export async function notifyJobFinished(
  title: string,
  body: string
): Promise<boolean> {
  if (getNotificationPermission() !== "granted") {
    return false;
  }

  try {
    if (
      typeof navigator !== "undefined" &&
      "serviceWorker" in navigator &&
      navigator.serviceWorker?.ready
    ) {
      const reg = await Promise.race([
        navigator.serviceWorker.ready,
        new Promise<null>((resolve) => setTimeout(() => resolve(null), 1200)),
      ]);
      if (reg && typeof reg.showNotification === "function") {
        await reg.showNotification(title, {
          body,
          icon: "./icon.svg",
          badge: "./icon.svg",
          tag: "ytclean-done",
        });
        return true;
      }
    }
  } catch {
    // Fall back to Window Notification below
  }

  try {
    new globalThis.Notification(title, {
      body,
      icon: "./icon.svg",
      tag: "ytclean-done",
    });
    return true;
  } catch {
    return false;
  }
}
