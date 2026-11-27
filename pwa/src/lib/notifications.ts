export type NotifPermission = "granted" | "denied" | "default" | "unsupported";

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
