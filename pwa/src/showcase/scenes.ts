export type ShowcaseLang = "en" | "ar";

export interface BeatCopy {
  id: string;
  headline: string;
  body: string;
}

export interface ShowcaseCopy {
  brand: string;
  langBtn: string;
  specsBtn: string;
  openStudioBtn: string;
  coverTitle: string;
  specsTitle: string;
  specsParagraphs: Array<{ lead: string; text: string }>;
  beats: Record<string, BeatCopy>;
}

/**
 * Measured opaque X bounds of wipe-column-3840.webp (solid >85% band is 32.81%..67.16%).
 */
export const WIPE_COLUMN_SPINE = {
  centerPct: 50,
  halfSpanPct: 16.5,
  startTxPct: 71.5,
  endTxPct: -71.5,
} as const;

export const SHOWCASE_WINDOWS = {
  coverFade: [0.015, 0.04] as const,
  beat1: [0.035, 0.145] as const,
  wipe1: [0.16, 0.22] as const,
  beat2: [0.225, 0.365] as const,
  doors2: [0.38, 0.44] as const,
  beat3: [0.445, 0.585] as const,
  baffle3: [0.60, 0.66] as const,
  beat4: [0.665, 0.805] as const,
  tilt4: [0.82, 0.88] as const,
  beat5: [0.885, 1.0] as const,
} as const;

export const SHOWCASE_COPY: Record<ShowcaseLang, ShowcaseCopy> = {
  en: {
    brand: "YT Clean",
    langBtn: "عربي",
    specsBtn: "Privacy & Specs",
    openStudioBtn: "Open Studio",
    coverTitle: "YT CLEAN",
    specsTitle: "Privacy & Audio Architecture",
    specsParagraphs: [
      {
        lead: "On-device processing:",
        text: "Local separation runs inside isolated Web Workers using WebGPU or threaded WebAssembly with Spleeter, MDX, Kim Vocal 2, MRX, and Silero VAD models cached on your device.",
      },
      {
        lead: "Untouched video stream:",
        text: "MP4 and MOV containers are remuxed directly in the browser without re-encoding video frames, keeping original resolution and sharpness intact.",
      },
      {
        lead: "Private offline library:",
        text: "Cleaned files live inside the Origin Private File System (OPFS) and stream locally through the Service Worker with HTTP 206 byte-range support.",
      },
      {
        lead: "Optional Cloud GPU:",
        text: "When you pair Google Colab or a Cloud Space, media moves over your configured tunnel with zero permanent server retention.",
      },
    ],
    beats: {
      "1": {
        id: "1",
        headline: "Original video quality stays untouched.",
        body: "Separate background music from speech in your browser or on Cloud GPU, ready for offline playback anytime.",
      },
      "2": {
        id: "2",
        headline: "Your video stays on your device.",
        body: "WebGPU and WebAssembly neural separation run locally with zero uploads, saving directly into private browser storage for airplane mode.",
      },
      "3": {
        id: "3",
        headline: "Keep speech and natural ambience intact.",
        body: "Switch between Voice plus SFX or pure Voice isolation with Silero voice activity gating that mutes residual music between spoken lines.",
      },
      "4": {
        id: "4",
        headline: "Long recordings finish in seconds.",
        body: "Pair a Google Colab GPU session once with a pairing code or connect a Cloud Space for multi-pass vocal restoration and lock-screen push alerts.",
      },
      "5": {
        id: "5",
        headline: "Ready whenever you have a clip.",
        body: "Drop an MP4, MOV, M4A, or MP3 into YT Clean and save a clean copy straight to your library.",
      },
    },
  },
  ar: {
    brand: "YT Clean",
    langBtn: "EN",
    specsBtn: "الخصوصية والمواصفات",
    openStudioBtn: "افتح الاستوديو",
    coverTitle: "YT CLEAN",
    specsTitle: "الخصوصية وبنية الصوت",
    specsParagraphs: [
      {
        lead: "معالجة على جهازك:",
        text: "يعمل العزل المحلي داخل Web Workers معزولة باستخدام WebGPU أو WebAssembly مع حفظ نماذج Spleeter وMDX وKim Vocal 2 وMRX وSilero VAD محليًا.",
      },
      {
        lead: "جودة فيديو أصلية:",
        text: "يتم إعادة تغليف MP4 وMOV مباشرة في المتصفح دون إعادة ترميز الفيديو، لتبقى الدقة والوضوح كما هما.",
      },
      {
        lead: "مكتبة أوفلاين خاصة:",
        text: "تُحفظ المقاطع المنظفة في OPFS وتُبث محليًا عبر Service Worker بدعم HTTP 206 للتشغيل الفوري بدون إنترنت.",
      },
      {
        lead: "تسريع سحابي اختياري:",
        text: "عند ربط Google Colab أو مساحة سحابية، يُعالج المقطع عبر اتصالك الخاص دون تخزين دائم على أي خادم.",
      },
    ],
    beats: {
      "1": {
        id: "1",
        headline: "تبقى جودة الفيديو الأصلية كما هي.",
        body: "افصل موسيقى الخلفية عن الكلام مباشرة في متصفحك أو عبر السحابة، مع حفظ فوري للتشغيل بدون إنترنت.",
      },
      "2": {
        id: "2",
        headline: "فيديوهاتك تبقى على جهازك.",
        body: "يعمل العزل العصبي عبر WebGPU وWebAssembly محليًا دون رفع أي ملف، ويُحفظ في مساحة المتصفح الخاصة لوضع الطيران.",
      },
      "3": {
        id: "3",
        headline: "حافظ على الصوت والمؤثرات الطبيعية.",
        body: "بدّل بين الصوت مع المؤثرات أو الصوت فقط مع بوابة Silero VAD لكتم بقايا الموسيقى بين الجمل.",
      },
      "4": {
        id: "4",
        headline: "المقاطع الطويلة تنتهي في ثوانٍ.",
        body: "اربط جلسة Google Colab GPU برمز ربط تلقائي أو مساحة سحابية لعزل متعدد المراحل وتنبيهات شاشة القفل.",
      },
      "5": {
        id: "5",
        headline: "جاهز متى كان لديك مقطع.",
        body: "أفلت ملف MP4 أو MOV أو M4A أو MP3 داخل YT Clean واحفظ نسختك النظيفة في مكتبتك فورًا.",
      },
    },
  },
};
