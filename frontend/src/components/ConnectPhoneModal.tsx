import React, { useState } from "react";
import { Check, Copy, Smartphone, X } from "lucide-react";
import { HealthInfo } from "../api";

interface Props {
  open: boolean;
  health: HealthInfo | null;
  onClose: () => void;
}

export const ConnectPhoneModal: React.FC<Props> = ({ open, health, onClose }) => {
  const [copied, setCopied] = useState(false);

  if (!open || !health) return null;

  const url = health.connect_url;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4">
      <div className="w-full max-w-md rounded-2xl border border-zinc-800 bg-[#14161b] p-5 shadow-2xl">
        <div className="flex items-center justify-between pb-3 border-b border-zinc-800">
          <div className="flex items-center gap-2">
            <Smartphone className="w-5 h-5 text-emerald-400" />
            <h3 className="text-base font-semibold text-zinc-100">
              Use From Your Phone
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="mt-4 flex flex-col items-center">
          <div className="rounded-2xl bg-white p-3">
            <img
              src="/api/qr"
              alt="Scan to open YT Clean on your phone"
              className="w-44 h-44"
            />
          </div>

          <div className="mt-4 w-full flex items-center gap-2 rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2">
            <span className="flex-1 truncate font-mono text-xs text-zinc-200">
              {url}
            </span>
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 hover:bg-zinc-700 px-2.5 py-1 text-xs font-medium text-zinc-200 cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>
        </div>

        <div className="mt-4 space-y-2.5 text-xs text-zinc-400">
          <div className="rounded-xl border border-zinc-800/80 bg-[#0c0d10] p-3">
            <p className="font-semibold text-zinc-200 mb-1">
              1. Home Wi-Fi (Instant)
            </p>
            <p>
              Scan the QR code with your phone camera, then tap{" "}
              <span className="text-zinc-200">Add to Home Screen</span> to install it as an app. Paste any link and tap{" "}
              <span className="text-zinc-200">Save</span> to download the clean MP4 straight to your phone.
            </p>
          </div>

          <div className="rounded-xl border border-zinc-800/80 bg-[#0c0d10] p-3">
            <p className="font-semibold text-zinc-200 mb-1">
              2. Anywhere over 4G/5G (Tailscale)
            </p>
            <p>
              Install free <span className="text-zinc-200">Tailscale</span> on laptop + phone for private access from anywhere (with HTTPS, Android Share Sheet works directly from YouTube!).
              {health.tailscale_url && (
                <span className="block mt-1 font-mono text-emerald-400">
                  Detected Tailscale: {health.tailscale_url}
                </span>
              )}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
