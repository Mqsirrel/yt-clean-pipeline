export type Language = "en" | "ar";

export const LS_LANG = "ytclean_lang";

export function detectInitialLanguage(): Language {
  try {
    const saved = localStorage.getItem(LS_LANG);
    if (saved === "ar" || saved === "en") return saved;
  } catch {
    // Ignore storage access errors
  }
  if (typeof navigator !== "undefined" && navigator.language?.toLowerCase().startsWith("ar")) {
    return "ar";
  }
  return "en";
}

export interface Messages {
  docTitle: string;
  offline: string;
  readyOffline: string;
  readyOfflineShort: string;
  switchLangLabel: string;
  switchLangAria: string;
  toggleThemeAria: string;
  settingsAria: string;
  headline: string;
  subtitle: string;
  yourClip: string;
  change: string;
  audioOrVideo: string;
  estSec: (sec: number) => string;
  chooseFile: string;
  checkingVideo: string;
  voiceAndSfx: string;
  voiceOnly: string;
  options: string;
  summaryAuto: string;
  summaryDevice: string;
  summaryCloud: string;
  summaryHighQuality: string;
  summaryFast: string;
  summaryNormalize: string;
  whereToProcess: string;
  autoTitle: string;
  autoDesc: string;
  deviceTitle: string;
  deviceDesc: string;
  cloudTitle: string;
  cloudDesc: string;
  quality: string;
  fastTitle: string;
  fastDesc: string;
  bestTitle: string;
  bestDesc: string;
  bestDescCpu: string;
  sfxLevel: string;
  sfxLow: string;
  sfxNormal: string;
  sfxHigh: string;
  evenVolume: string;
  evenVolumeDesc: string;
  removeMusic: string;
  preview10s: string;
  previewing: string;
  previewReady: string;
  stepRead: string;
  stepRemove: string;
  stepSave: string;
  onYourPhone: string;
  cloudBoost: string;
  etaLeft: (sec: number) => string;
  elapsedSec: (sec: number) => string;
  cancel: string;
  fallbackNotice: string;
  runLocalInstead: string;
  connectCloudError: string;
  blockedOfflineError: string;
  savedVideosTitle: (count: number) => string;
  noSavedVideos: string;
  play: string;
  saveToPhotos: string;
  download: string;
  deleteConfirm: string;
  deleteAria: (title: string) => string;
  musicRemoved: string;
  original: string;
  abHint: string;
  downloadClean: string;
  cleanAnother: string;
  closePlayerAria: string;
  settings: string;
  closeSettingsAria: string;
  offlineMode: string;
  saveForOffline: (size: string) => string;
  savingProgress: (pct: number) => string;
  prefetchFailedMsg: string;
  reconnectToDownload: string;
  readyForAirplane: string;
  advancedModels: string;
  hwAccel: string;
  webgpuActive: string;
  wasmActive: string;
  spleeterLabel: string;
  mdxLabel: string;
  kimLabel: string;
  mrxLabel: string;
  tigerLabel: string;
  cached: string;
  notCached: string;
  ready: string;
  cacheBtn: string;
  cloudBoostOptional: string;
  cloudActiveBadge: string;
  spaceAddress: string;
  accessToken: string;
  testConnection: string;
  save: string;
  language: string;
  appearance: string;
  light: string;
  dark: string;
  system: string;
  savedVideosStorage: (count: number, mb: string) => string;
  clearAll: string;
  tapToConfirm: string;
  spaceConnectedMsg: string;
  spaceOnlineMsg: string;
  spaceEnterUrlMsg: string;
  spaceHttpErrorMsg: (status: number) => string;
  spaceUnreachableMsg: string;
  watchLiveClean: string;
  liveModalTitle: string;
  liveBuffering: string;
  liveReady: string;
  liveHint: string;
  saveCleanCopy: string;
  dualTrackLabel: string;
  dualTrackDesc: string;
  restoreVoiceLabel: string;
  restoreVoiceDesc: string;
  summaryDualTrack: string;
  safeLowRamNotice: string;
  diagTitle: string;
  diagShareCopy: string;
  diagSaveTxt: string;
  diagSavedTxt: string;
  diagCopied: string;
  diagShared: string;
  diagClear: string;
  diagCleared: string;
  diagPrivacyNote: string;
  notifSectionLabel: string;
  notifEnabled: string;
  notifBlocked: string;
  notifEnableBtn: string;
  notifHint: string;
  notifDoneTitle: string;
  notifDoneBody: string;
  activeKeepOpenHint: string;
  activeCloudLeaveHint: string;
  pendingCloudTitle: string;
  pendingCloudDesc: string;
  pendingCloudResumeBtn: string;
  pendingCloudDismissBtn: string;
  safeLowRamActiveLabel: string;
  safeLowRamResetBtn: string;
  safeLowRamResetDone: string;
  notifPushReady: string;
  pendingLocalTitle: (pct: number) => string;
  pendingLocalDesc: string;
  pendingLocalResumeBtn: string;
  cloudQuotaLabel: string;
  cloudQuotaSummary: (gpuLeft: string, vids: number, mins: number) => string;
  cloudQuotaClipRuns: (gpuLeft: string, runs: number, mins: number) => string;
  cloudQuotaEmpty: (resetStr: string | null) => string;
  cloudQuotaAccounts: (count: number) => string;
  cloudQuotaEstTag: string;
  cloudQuotaRefreshAria: string;
  cloudMultiTokenHint: string;
  colabPillSleeping: string;
  colabPillWaking: string;
  colabPillReady: (tier: string) => string;
  colabPillQueue: (pos: number) => string;
  colabPillError: string;
  colabPrewarmBtn: string;
  colabSettingsTitle: string;
  colabPrimaryBadge: string;
  colabUrlLabel: string;
  colabKeyLabel: string;
  colabWakeBtn: string;
  colabSleepBtn: string;
  colabCheckBtn: string;
  colabBackupHfTitle: string;
  colabIdleNote: (mins: number) => string;
  libSearchPlaceholder: string;
  libSortNewest: string;
  libSortLargest: string;
  libSortLongest: string;
  libRenameAria: string;
  libSaveAudioBtn: string;
  libExtractingAudio: string;
  telemetryLabel: string;
  telemetryDesc: string;
  telemetryOn: string;
  telemetryOff: string;
  appVersionLabel: string;
  buildLabel: string;
}

export const MESSAGES: Record<Language, Messages> = {
  en: {
    docTitle: "YT Clean",
    offline: "Offline",
    readyOffline: "Offline ready",
    readyOfflineShort: "Offline",
    switchLangLabel: "عربي",
    switchLangAria: "Switch language to Arabic",
    toggleThemeAria: "Toggle theme",
    settingsAria: "Settings",
    headline: "Remove music",
    subtitle: "Original video quality stays untouched.",
    yourClip: "Clip",
    change: "Change",
    audioOrVideo: "Media",
    estSec: (sec) => `~${sec}s`,
    chooseFile: "Pick video or audio",
    checkingVideo: "Reading file…",
    voiceAndSfx: "Voice + SFX",
    voiceOnly: "Voice only",
    options: "Options",
    summaryAuto: "Auto",
    summaryDevice: "Device",
    summaryCloud: "Cloud",
    summaryHighQuality: "Best",
    summaryFast: "Fast",
    summaryNormalize: "Normalize",
    whereToProcess: "Processing",
    autoTitle: "Auto",
    autoDesc: "Short local · Long cloud",
    deviceTitle: "On device",
    deviceDesc: "Private · Works offline",
    cloudTitle: "Cloud",
    cloudDesc: "Fastest · Needs internet",
    quality: "Quality & speed",
    fastTitle: "Fast",
    fastDesc: "~3× speed · Good quality",
    bestTitle: "Best",
    bestDesc: "Cleaner voice · Slower",
    bestDescCpu: "Cleaner · Uses more battery",
    sfxLevel: "Sound effects (SFX)",
    sfxLow: "Low 60%",
    sfxNormal: "Normal",
    sfxHigh: "High 125%",
    evenVolume: "Normalize volume",
    evenVolumeDesc: "Raises quiet speech",
    removeMusic: "Remove music",
    preview10s: "10s preview",
    previewing: "Previewing…",
    previewReady: "10s preview",
    stepRead: "Read",
    stepRemove: "Separate",
    stepSave: "Save",
    onYourPhone: "On device",
    cloudBoost: "Cloud",
    etaLeft: (sec) => `~${sec}s left`,
    elapsedSec: (sec) => `${sec}s`,
    cancel: "Cancel",
    fallbackNotice: "Cloud busy — switched to device",
    runLocalInstead: "Run on device",
    connectCloudError: "Save your Space URL and token in Settings first.",
    blockedOfflineError: "Offline engine not saved yet. Reconnect once to download it.",
    savedVideosTitle: (count) => `Saved (${count})`,
    noSavedVideos: "No saved files",
    play: "Play",
    saveToPhotos: "Save to Photos / Files",
    download: "Download",
    deleteConfirm: "Delete?",
    deleteAria: (title) => `Delete ${title}`,
    musicRemoved: "Clean",
    original: "Original",
    abHint: "Switch while playing to compare",
    downloadClean: "Download",
    cleanAnother: "New file",
    closePlayerAria: "Close",
    settings: "Settings",
    closeSettingsAria: "Close",
    offlineMode: "Offline mode",
    saveForOffline: (size) => `Save for offline (${size})`,
    savingProgress: (pct) => `Saving (${pct}%)…`,
    prefetchFailedMsg: "Download interrupted. Check connection and try again.",
    reconnectToDownload: "Connect to internet to download",
    readyForAirplane: "Ready for Airplane Mode",
    advancedModels: "Models",
    hwAccel: "Accelerator",
    webgpuActive: "WebGPU",
    wasmActive: "WASM CPU",
    spleeterLabel: "Turbo (Spleeter · 37 MB)",
    mdxLabel: "Studio Fast (MDX · 14 MB · Recommended)",
    kimLabel: "Kim Vocal 2 (32 MB · Best quality)",
    mrxLabel: "Voice + SFX (MRX · 31 MB)",
    tigerLabel: "TIGER (High · 7.3 MB)",
    cached: "Saved",
    notCached: "Not saved",
    ready: "Ready",
    cacheBtn: "Save",
    cloudBoostOptional: "Cloud Boost",
    cloudActiveBadge: "Active",
    spaceAddress: "Space URL",
    accessToken: "HF Token",
    testConnection: "Test",
    save: "Save",
    language: "Language",
    appearance: "Theme",
    light: "Light",
    dark: "Dark",
    system: "System",
    savedVideosStorage: (count, mb) => `${count} files · ${mb} MB`,
    clearAll: "Clear",
    tapToConfirm: "Confirm?",
    spaceConnectedMsg: "Connected",
    spaceOnlineMsg: "Online",
    spaceEnterUrlMsg: "Enter Space URL first.",
    spaceHttpErrorMsg: (status) => `Error HTTP ${status}`,
    spaceUnreachableMsg: "Unreachable",
    watchLiveClean: "Watch live",
    liveModalTitle: "Watch live clean",
    liveBuffering: "Buffering clean audio…",
    liveReady: "Live clean",
    liveHint: "Plays in real time on device. Tap Save to export a file.",
    saveCleanCopy: "Save clean copy",
    dualTrackLabel: "Dual-track MP4",
    dualTrackDesc: "Keep Original as Track 2 (switch in VLC/QuickTime)",
    restoreVoiceLabel: "Restore voice clarity",
    restoreVoiceDesc: "Cloud MossFormer2 voice polish",
    summaryDualTrack: "Dual track",
    safeLowRamNotice: "Previous run hit device memory limits — Ultra-Low-RAM mode enabled automatically.",
    diagTitle: "Diagnostics & feedback",
    diagShareCopy: "Share / Copy debug logs",
    diagSaveTxt: "Save .txt",
    diagSavedTxt: "Diagnostics .txt saved!",
    diagCopied: "Logs copied!",
    diagShared: "Logs ready to share!",
    diagClear: "Clear",
    diagCleared: "Cleared",
    diagPrivacyNote: "Device & timing info only — no filenames or tokens.",
    notifSectionLabel: "Completion alerts",
    notifEnabled: "Enabled",
    notifBlocked: "Blocked in browser settings",
    notifEnableBtn: "Enable",
    notifHint: "iOS suspends on-device processing if you leave the app; Cloud Boost can finish while away.",
    notifDoneTitle: "YT Clean finished",
    notifDoneBody: "Your clean video is ready to save.",
    activeKeepOpenHint: "Keep this screen open until finished.",
    activeCloudLeaveHint: "Cloud Boost running — safe to leave and come back.",
    pendingCloudTitle: "Unfinished Cloud Boost job found",
    pendingCloudDesc: "Tap Resume to check status and download your clean file.",
    pendingCloudResumeBtn: "Resume & Download",
    pendingCloudDismissBtn: "Dismiss",
    safeLowRamActiveLabel: "Ultra-Low-RAM recovery mode active",
    safeLowRamResetBtn: "Reset to fast mode",
    safeLowRamResetDone: "Fast mode restored",
    notifPushReady: "Lock-screen alerts active (Cloud Boost)",
    pendingLocalTitle: (pct) => `Unfinished local job (${pct}%)`,
    pendingLocalDesc: "Tap Resume to continue from the last saved chunk.",
    pendingLocalResumeBtn: "Resume local job",
    cloudQuotaLabel: "Cloud GPU quota",
    cloudQuotaSummary: (gpuLeft, vids, mins) =>
      `${gpuLeft} left · ~${vids} vids (~${mins} min)`,
    cloudQuotaClipRuns: (gpuLeft, runs, mins) =>
      `${gpuLeft} left · ~${runs}× this clip (~${mins} min total)`,
    cloudQuotaEmpty: (resetStr) =>
      `Daily GPU quota used${resetStr ? ` · resets ${resetStr}` : ""}`,
    cloudQuotaAccounts: (count) => `${count} accounts`,
    cloudQuotaEstTag: "est.",
    cloudQuotaRefreshAria: "Refresh cloud quota",
    cloudMultiTokenHint:
      "Tip: paste multiple HF tokens (comma or newline separated) to pool daily ZeroGPU quota.",
    colabPillSleeping: "Colab GPU · Sleeping",
    colabPillWaking: "Waking Colab GPU… (~25s)",
    colabPillReady: (tier) => `GPU Ready · ${tier || "L4"} · ~3–7s`,
    colabPillQueue: (pos) => `Queue #${pos}`,
    colabPillError: "Colab GPU unreachable",
    colabPrewarmBtn: "Pre-warm",
    colabSettingsTitle: "Fast Colab GPU",
    colabPrimaryBadge: "Fastest",
    colabUrlLabel: "Azure Wake Controller URL",
    colabKeyLabel: "Shared Access Key",
    colabWakeBtn: "Wake GPU",
    colabSleepBtn: "Sleep GPU",
    colabCheckBtn: "Status",
    colabBackupHfTitle: "HF ZeroGPU (Backup)",
    colabIdleNote: (mins) => `Auto-sleeps after ${mins} min idle (0 units/hr)`,
    libSearchPlaceholder: "Search saved files…",
    libSortNewest: "Newest",
    libSortLargest: "Largest",
    libSortLongest: "Longest",
    libRenameAria: "Rename",
    libSaveAudioBtn: "Audio .m4a",
    libExtractingAudio: "Extracting…",
    telemetryLabel: "Live telemetry",
    telemetryDesc:
      "Helps improve the app by sharing anonymous device stats, media metadata, size, speed & errors. Never sends filenames, videos, or tokens.",
    telemetryOn: "Enabled",
    telemetryOff: "Off",
    appVersionLabel: "Version",
    buildLabel: "Build",
  },
  ar: {
    docTitle: "YT Clean — إزالة الموسيقى",
    offline: "أوفلاين",
    readyOffline: "جاهز بدون نت",
    readyOfflineShort: "أوفلاين",
    switchLangLabel: "EN",
    switchLangAria: "Switch language to English",
    toggleThemeAria: "تبديل المظهر",
    settingsAria: "الإعدادات",
    headline: "إزالة الموسيقى",
    subtitle: "تبقى جودة الفيديو الأصلية كما هي.",
    yourClip: "المقطع",
    change: "تغيير",
    audioOrVideo: "ملف",
    estSec: (sec) => `~${sec} ث`,
    chooseFile: "اختر فيديو أو صوت",
    checkingVideo: "قراءة الملف…",
    voiceAndSfx: "صوت + مؤثرات",
    voiceOnly: "صوت فقط",
    options: "خيارات",
    summaryAuto: "تلقائي",
    summaryDevice: "على الجهاز",
    summaryCloud: "سحابي",
    summaryHighQuality: "أعلى جودة",
    summaryFast: "سريع",
    summaryNormalize: "توحيد الصوت",
    whereToProcess: "المعالجة",
    autoTitle: "تلقائي",
    autoDesc: "القصير محلي · الطويل سحابي",
    deviceTitle: "على الجهاز",
    deviceDesc: "خاص · يعمل بدون نت",
    cloudTitle: "سحابي",
    cloudDesc: "الأسرع · يحتاج إنترنت",
    quality: "الجودة والسرعة",
    fastTitle: "سريع",
    fastDesc: "سرعة ~3× · جودة جيدة",
    bestTitle: "أعلى جودة",
    bestDesc: "عزل أدق · وقت أطول",
    bestDescCpu: "عزل أدق · يستهلك بطارية أكثر",
    sfxLevel: "المؤثرات الصوتية",
    sfxLow: "خفيف 60%",
    sfxNormal: "طبيعي",
    sfxHigh: "عالي 125%",
    evenVolume: "توحيد الصوت",
    evenVolumeDesc: "يرفع الصوت المنخفض",
    removeMusic: "إزالة الموسيقى",
    preview10s: "معاينة 10 ث",
    previewing: "تجهيز المعاينة…",
    previewReady: "عينة 10 ثوانٍ",
    stepRead: "قراءة",
    stepRemove: "فصل",
    stepSave: "حفظ",
    onYourPhone: "على الجهاز",
    cloudBoost: "سحابي",
    etaLeft: (sec) => `متبقي ~${sec} ث`,
    elapsedSec: (sec) => `${sec} ث`,
    cancel: "إلغاء",
    fallbackNotice: "السحابة مشغولة — تم التحويل للجهاز",
    runLocalInstead: "تشغيل على الجهاز",
    connectCloudError: "أضف رابط المساحة ورمز HF في الإعدادات أولًا.",
    blockedOfflineError: "المحرك غير محفوظ للعمل بدون نت. اتصل بالإنترنت لتنزيله مرة واحدة.",
    savedVideosTitle: (count) => `المحفوظات (${count})`,
    noSavedVideos: "لا توجد ملفات محفوظة",
    play: "تشغيل",
    saveToPhotos: "حفظ في الصور / الملفات",
    download: "تنزيل",
    deleteConfirm: "حذف؟",
    deleteAria: (title) => `حذف ${title}`,
    musicRemoved: "النظيف",
    original: "الأصلي",
    abHint: "بدّل أثناء التشغيل للمقارنة",
    downloadClean: "تنزيل",
    cleanAnother: "ملف آخر",
    closePlayerAria: "إغلاق",
    settings: "الإعدادات",
    closeSettingsAria: "إغلاق",
    offlineMode: "بدون إنترنت",
    saveForOffline: (size) => `حفظ لوضع الطيران (${size})`,
    savingProgress: (pct) => `جارٍ الحفظ (${pct}%)…`,
    prefetchFailedMsg: "انقطع التنزيل. تأكد من الاتصال وحاول مرة أخرى.",
    reconnectToDownload: "اتصل بالإنترنت للتنزيل",
    readyForAirplane: "جاهز لوضع الطيران",
    advancedModels: "النماذج",
    hwAccel: "المسرّع",
    webgpuActive: "WebGPU",
    wasmActive: "WASM CPU",
    spleeterLabel: "سريع جدًا (Spleeter · 37 م.ب)",
    mdxLabel: "استوديو سريع (MDX · 14 م.ب · موصى به)",
    kimLabel: "كيم فوكال 2 (32 م.ب · أعلى جودة)",
    mrxLabel: "صوت + مؤثرات (MRX · 31 م.ب)",
    tigerLabel: "TIGER (جودة عالية · 7.3 م.ب)",
    cached: "محفوظ",
    notCached: "غير محفوظ",
    ready: "جاهز",
    cacheBtn: "حفظ",
    cloudBoostOptional: "التسريع السحابي",
    cloudActiveBadge: "مفعّل",
    spaceAddress: "رابط المساحة",
    accessToken: "رمز HF",
    testConnection: "اختبار",
    save: "حفظ",
    language: "اللغة",
    appearance: "المظهر",
    light: "فاتح",
    dark: "داكن",
    system: "النظام",
    savedVideosStorage: (count, mb) => `${count} ملفات · ${mb} م.ب`,
    clearAll: "مسح",
    tapToConfirm: "تأكيد؟",
    spaceConnectedMsg: "متصل",
    spaceOnlineMsg: "متاح",
    spaceEnterUrlMsg: "أدخل رابط المساحة أولًا.",
    spaceHttpErrorMsg: (status) => `خطأ HTTP ${status}`,
    spaceUnreachableMsg: "تعذر الاتصال",
    watchLiveClean: "مشاهدة مباشرة",
    liveModalTitle: "مشاهدة بدون موسيقى",
    liveBuffering: "تجهيز الصوت النظيف…",
    liveReady: "مباشر · نظيف",
    liveHint: "يعمل مباشرة على جهازك. اضغط حفظ لتصدير الملف.",
    saveCleanCopy: "حفظ نسخة نظيفة",
    dualTrackLabel: "ملف بمسارين صوت",
    dualTrackDesc: "النظيف افتراضيًا + الأصلي كمسار ثانٍ",
    restoreVoiceLabel: "تحسين وضوح الصوت",
    restoreVoiceDesc: "تنقية الصوت بالسحابة (MossFormer2)",
    summaryDualTrack: "مساران",
    safeLowRamNotice: "توقف التشغيل السابق بسبب الذاكرة — تم تفعيل وضع الذاكرة المنخفضة تلقائيًا.",
    diagTitle: "سجل التشخيص والأخطاء",
    diagShareCopy: "مشاركة / نسخ سجل التشخيص",
    diagSaveTxt: "حفظ .txt",
    diagSavedTxt: "تم حفظ ملف التشخيص (.txt)!",
    diagCopied: "تم نسخ السجل!",
    diagShared: "تم تجهيز السجل للمشاركة!",
    diagClear: "مسح",
    diagCleared: "تم المسح",
    diagPrivacyNote: "بيانات الجهاز والتوقيت فقط — بدون أسماء ملفات أو رموز.",
    notifSectionLabel: "تنبيهات الانتهاء",
    notifEnabled: "مفعّلة",
    notifBlocked: "مرفوضة من إعدادات المتصفح",
    notifEnableBtn: "تفعيل",
    notifHint: "يُجمّد iOS المعالجة المحلية عند الخروج من التطبيق؛ المعالجة السحابية تستمر وتعود لإكمالها.",
    notifDoneTitle: "اكتملت إزالة الموسيقى",
    notifDoneBody: "الملف النظيف جاهز للحفظ.",
    activeKeepOpenHint: "أبقِ الشاشة مفتوحة حتى تنتهي المعالجة.",
    activeCloudLeaveHint: "المعالجة السحابية جارية — يمكنك الخروج والعودة لاحقًا.",
    pendingCloudTitle: "توجد مهمة سحابية سابقة",
    pendingCloudDesc: "اضغط استئناف لتحميل النتيجة النظيفة.",
    pendingCloudResumeBtn: "استئناف وتحميل النتيجة",
    pendingCloudDismissBtn: "تجاهل",
    safeLowRamActiveLabel: "وضع الذاكرة المنخفضة مفعّل",
    safeLowRamResetBtn: "العودة للوضع السريع",
    safeLowRamResetDone: "تمت استعادة الوضع السريع",
    notifPushReady: "تنبيهات شاشة القفل مفعّلة (التسريع السحابي)",
    pendingLocalTitle: (pct) => `مهمة محلية غير مكتملة (${pct}%)`,
    pendingLocalDesc: "اضغط استئناف للمتابعة من آخر جزء محفوظ.",
    pendingLocalResumeBtn: "استئناف المعالجة المحلية",
    cloudQuotaLabel: "رصيد السحابة",
    cloudQuotaSummary: (gpuLeft, vids, mins) =>
      `متبقي ${gpuLeft} · ~${vids} مقاطع (~${mins} د)`,
    cloudQuotaClipRuns: (gpuLeft, runs, mins) =>
      `متبقي ${gpuLeft} · ~${runs}× هذا المقطع (~${mins} د إجمالًا)`,
    cloudQuotaEmpty: (resetStr) =>
      `نفد الرصيد اليومي${resetStr ? ` · يتجدد ${resetStr}` : ""}`,
    cloudQuotaAccounts: (count) => `${count} حسابات`,
    cloudQuotaEstTag: "تقديري",
    cloudQuotaRefreshAria: "تحديث رصيد السحابة",
    cloudMultiTokenHint:
      "نصيحة: يمكنك لصق أكثر من رمز HF (بفاصلة أو سطر لكل رمز) لمضاعفة الرصيد اليومي.",
    colabPillSleeping: "GPU كولاب · نائم",
    colabPillWaking: "جارٍ إيقاظ كولاب GPU… (~25ث)",
    colabPillReady: (tier) => `GPU جاهز · ${tier || "L4"} · ~3–7ث`,
    colabPillQueue: (pos) => `الطابور #${pos}`,
    colabPillError: "تعذر الاتصال بـ Colab GPU",
    colabPrewarmBtn: "تجهيز الآن",
    colabSettingsTitle: "Colab GPU السريع",
    colabPrimaryBadge: "الأسرع",
    colabUrlLabel: "رابط متحكم الإيقاظ (Azure)",
    colabKeyLabel: "مفتاح الوصول المشترك",
    colabWakeBtn: "إيقاظ GPU",
    colabSleepBtn: "إيقاف GPU",
    colabCheckBtn: "الحالة",
    colabBackupHfTitle: "HF ZeroGPU (احتياطي)",
    colabIdleNote: (mins) => `يتوقف تلقائيًا بعد ${mins} د خمول (0 وحدات/س)`,
    libSearchPlaceholder: "ابحث في الملفات المحفوظة…",
    libSortNewest: "الأحدث",
    libSortLargest: "الأكبر",
    libSortLongest: "الأطول",
    libRenameAria: "إعادة تسمية",
    libSaveAudioBtn: "صوت .m4a",
    libExtractingAudio: "استخراج…",
    telemetryLabel: "تحليلات تحسين التطبيق",
    telemetryDesc:
      "يشارك إحصائيات مجهولة للجهاز وحجم ونوع الملفات والسرعة والأخطاء لتحسين التطبيق. لا يُرسل أسماء الملفات أو المقاطع أو الرموز أبدًا.",
    telemetryOn: "مفعّل",
    telemetryOff: "متوقف",
    appVersionLabel: "الإصدار",
    buildLabel: "البناء",
  },
};
