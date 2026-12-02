import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import type { ColabControllerStatus } from "./colabClient.ts";
import {
  LS_COLAB_DIRECT_TOKEN,
  LS_COLAB_DIRECT_URL,
  checkDirectColabHealth,
  extractColabDeepLinkFromLocation,
} from "./colabConnect.ts";
import {
  COLAB_KEEPALIVE_MS,
  LS_COLAB_PAIR_CODE,
  isValidPairingCode,
  reconnectPairedColab,
} from "./colabPairing.ts";

function readStorage(key: string): string {
  try {
    return localStorage.getItem(key) || "";
  } catch {
    return "";
  }
}

function writeStorage(key: string, value: string): void {
  try {
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
  } catch {
    // Ignore storage access errors
  }
}

export interface UseColabDirectParams {
  isOnline: boolean;
  processing: boolean;
  hasColabController: boolean;
  setColabState: Dispatch<SetStateAction<ColabControllerStatus>>;
  formatConnectedToast: (gpu: string) => string;
  onDeepLinkError: (msg: string) => void;
}

/**
 * Manage direct Colab tunnel credentials, one-time pairing auto-reconnect,
 * tab-visibility rediscovery, and periodic keep-alive health pings.
 */
export function useColabDirect({
  isOnline,
  processing,
  hasColabController,
  setColabState,
  formatConnectedToast,
  onDeepLinkError,
}: UseColabDirectParams) {
  const [directUrl, setDirectUrl] = useState(() => readStorage(LS_COLAB_DIRECT_URL));
  const [directToken, setDirectToken] = useState(() => readStorage(LS_COLAB_DIRECT_TOKEN));
  const [pairCode, setPairCode] = useState(() => readStorage(LS_COLAB_PAIR_CODE));
  const [connectToast, setConnectToast] = useState<string | null>(null);
  const [reconnectingPaired, setReconnectingPaired] = useState(false);

  const hasColabDirect = Boolean(directUrl.trim() && directToken.trim());
  const hasColabPair = isValidPairingCode(pairCode);

  const urlRef = useRef(directUrl);
  const tokenRef = useRef(directToken);
  const pairRef = useRef(pairCode);
  const onlineRef = useRef(isOnline);
  const processingRef = useRef(processing);
  const toastFmtRef = useRef(formatConnectedToast);
  const errRef = useRef(onDeepLinkError);
  const lastCheckAtRef = useRef(0);
  const skipNextVerifyKeyRef = useRef("");
  const inFlightReconnectRef = useRef<Promise<boolean> | null>(null);

  urlRef.current = directUrl;
  tokenRef.current = directToken;
  pairRef.current = pairCode;
  onlineRef.current = isOnline;
  processingRef.current = processing;
  toastFmtRef.current = formatConnectedToast;
  errRef.current = onDeepLinkError;

  const saveDirect = useCallback((url: string, token: string) => {
    const cleanUrl = url.trim().replace(/\/+$/, "");
    const cleanToken = token.trim();
    urlRef.current = cleanUrl;
    tokenRef.current = cleanToken;
    setDirectUrl(cleanUrl);
    setDirectToken(cleanToken);
    writeStorage(LS_COLAB_DIRECT_URL, cleanUrl);
    writeStorage(LS_COLAB_DIRECT_TOKEN, cleanToken);
  }, []);

  const disconnectDirect = useCallback(() => {
    urlRef.current = "";
    tokenRef.current = "";
    setDirectUrl("");
    setDirectToken("");
    setConnectToast(null);
    writeStorage(LS_COLAB_DIRECT_URL, "");
    writeStorage(LS_COLAB_DIRECT_TOKEN, "");
    setColabState({ status: "sleeping" });
  }, [setColabState]);

  const savePairCode = useCallback((code: string) => {
    const clean = code.trim();
    pairRef.current = clean;
    setPairCode(clean);
    writeStorage(LS_COLAB_PAIR_CODE, clean);
  }, []);

  const reconnectPaired = useCallback(
    (opts?: { silent?: boolean }): Promise<boolean> => {
      const code = pairRef.current.trim();
      if (!onlineRef.current || !isValidPairingCode(code)) {
        return Promise.resolve(false);
      }
      if (inFlightReconnectRef.current) return inFlightReconnectRef.current;

      const task = (async () => {
        setReconnectingPaired(true);
        try {
          const found = await reconnectPairedColab(code);
          if (!found) return false;
          const urlChanged = found.tunnelUrl !== urlRef.current;
          skipNextVerifyKeyRef.current = `${found.tunnelUrl}|${found.token}`;
          saveDirect(found.tunnelUrl, found.token);
          setColabState(found.status);
          if (!opts?.silent || urlChanged) {
            setConnectToast(
              toastFmtRef.current(found.status.gpuName || found.status.gpuTier || "T4")
            );
          }
          return true;
        } finally {
          setReconnectingPaired(false);
          inFlightReconnectRef.current = null;
        }
      })();
      inFlightReconnectRef.current = task;
      return task;
    },
    [saveDirect, setColabState]
  );

  // One-time deep link (?colab=...#token=...) on mount
  useEffect(() => {
    const deepLink = extractColabDeepLinkFromLocation(window.location);
    if (!deepLink) return;
    window.history.replaceState(null, "", deepLink.cleanedUrl);
    if (!deepLink.token) return;
    saveDirect(deepLink.tunnelUrl, deepLink.token);
    void checkDirectColabHealth(deepLink.tunnelUrl, deepLink.token).then((st) => {
      setColabState(st);
      if (st.status === "ready") {
        setConnectToast(toastFmtRef.current(st.gpuName || st.gpuTier || "T4"));
      } else if (st.lastError) {
        errRef.current(st.lastError);
      }
    });
  }, [saveDirect, setColabState]);

  // Verify stored direct tunnel or discover paired tunnel on mount / reconnect
  useEffect(() => {
    if (!isOnline) return;
    let cancelled = false;
    lastCheckAtRef.current = Date.now();
    if (hasColabDirect) {
      if (skipNextVerifyKeyRef.current === `${directUrl}|${directToken}`) {
        skipNextVerifyKeyRef.current = "";
        return;
      }
      void checkDirectColabHealth(directUrl, directToken)
        .then(async (st) => {
          if (cancelled) return;
          if (st.status === "ready") {
            setColabState(st);
            return;
          }
          if (hasColabPair && (await reconnectPaired({ silent: false }))) return;
          if (!cancelled) setColabState(st);
        })
        .catch(() => {});
      return () => {
        cancelled = true;
      };
    }
    if (hasColabPair) {
      void reconnectPaired({ silent: false });
      return () => {
        cancelled = true;
      };
    }
    if (!hasColabController) {
      setColabState({ status: "sleeping" });
    }
    return () => {
      cancelled = true;
    };
  }, [
    isOnline,
    hasColabDirect,
    directUrl,
    directToken,
    hasColabPair,
    hasColabController,
    reconnectPaired,
    setColabState,
  ]);

  // Keep-alive ping every 4 min + auto-reconnect on tab focus while PWA is open
  useEffect(() => {
    if (!isOnline || (!hasColabDirect && !hasColabPair)) return;

    const runCheck = async (minGapMs: number) => {
      if (!onlineRef.current || processingRef.current) return;
      if (typeof document !== "undefined" && document.visibilityState !== "visible") return;
      const now = Date.now();
      if (now - lastCheckAtRef.current < minGapMs) return;
      lastCheckAtRef.current = now;

      const curUrl = urlRef.current.trim();
      const curTok = tokenRef.current.trim();
      if (curUrl && curTok) {
        try {
          const st = await checkDirectColabHealth(curUrl, curTok);
          if (st.status === "ready") {
            setColabState(st);
            return;
          }
          if (isValidPairingCode(pairRef.current) && (await reconnectPaired({ silent: false }))) {
            return;
          }
          setColabState(st);
        } catch {
          // Ignore transient abort/network errors on background ping
        }
      } else if (isValidPairingCode(pairRef.current)) {
        await reconnectPaired({ silent: false });
      }
    };

    const timer = window.setInterval(() => void runCheck(0), COLAB_KEEPALIVE_MS);
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void runCheck(15_000);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [isOnline, hasColabDirect, hasColabPair, reconnectPaired, setColabState]);

  return {
    directUrl,
    directToken,
    pairCode,
    hasColabDirect,
    hasColabPair,
    connectToast,
    reconnectingPaired,
    dismissToast: () => setConnectToast(null),
    saveDirect,
    disconnectDirect,
    savePairCode,
    reconnectPaired,
  };
}
