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
  longVideoTipBefore: string;
  settingsLink: string;
  longVideoTipAfter: string;
  chooseFile: string;
  checkingVideo: string;
  formatsHint: string;
  whatShouldStay: string;
  voiceAndSfx: string;
  voiceAndSfxDesc: string;
  voiceOnly: string;
  voiceOnlyDesc: string;
  options: string;
  summaryAuto: string;
  summaryDevice: string;
  summaryCloud: string;
  summaryHighQuality: string;
  summaryBalanced: string;
  summaryEvenVolume: string;
  summaryOriginalVolume: string;
  whereToProcess: string;
  autoTitle: string;
  autoDesc: string;
  deviceTitle: string;
  deviceDesc: string;
  cloudTitle: string;
  cloudDesc: string;
  connectCloudLink: string;
  quality: string;
  balanced: string;
  bestQuality: string;
  sfxLevel: string;
  sfxSubtle: string;
  sfxNatural: string;
  sfxLouder: string;
  evenVolume: string;
  evenVolumeDesc: string;
  removeMusic: string;
  stepRead: string;
  stepRemove: string;
  stepSave: string;
  onYourPhone: string;
  cloudBoost: string;
  etaLeft: (sec: number) => string;
  elapsedSec: (sec: number) => string;
  keepScreenOpen: string;
  cancel: string;
  fallbackNotice: string;
  runLocalInstead: string;
  connectCloudError: string;
  blockedOfflineError: string;
  savedVideosTitle: (count: number) => string;
  noSavedVideos: string;
  noSavedVideosDesc: string;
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
  offlineModeDesc: string;
  saveForAirplane: (size: string) => string;
  savingForAirplane: (pct: number) => string;
  reconnectToDownload: string;
  readyForAirplane: string;
  advancedModels: string;
  hwAccel: string;
  webgpuActive: string;
  wasmActive: string;
  mrxLabel: string;
  tigerLabel: string;
  cached: string;
  notCached: string;
  ready: string;
  cacheBtn: string;
  cloudBoostOptional: string;
  cloudBoostDesc: string;
  spaceAddress: string;
  accessToken: string;
  accessTokenHint: string;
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
}

export const MESSAGES: Record<Language, Messages> = {
  en: {
    docTitle: "YT Clean — Remove Background Music",
    offline: "Offline",
    readyOffline: "Ready offline",
    readyOfflineShort: "Offline ready",
    switchLangLabel: "عربي",
    switchLangAria: "Switch language to Arabic",
    toggleThemeAria: "Toggle warm light or dark theme",
    settingsAria: "Settings",
    headline: "Remove background music from any video.",
    subtitle: "Keeps voices clear while your original video quality stays untouched.",
    yourClip: "Your clip",
    change: "Change",
    audioOrVideo: "Audio/Video",
    estSec: (sec) => `~${sec}s est.`,
    longVideoTipBefore: "Tip: Longer videos also work faster if you connect a free Cloud Boost Space in ",
    settingsLink: "Settings",
    longVideoTipAfter: ".",
    chooseFile: "Choose Video or Audio",
    checkingVideo: "Checking video…",
    formatsHint: "MP4, MOV, M4A, MP3, WAV · Works privately on your iPhone",
    whatShouldStay: "What should stay?",
    voiceAndSfx: "Voice + Sound Effects",
    voiceAndSfxDesc: "Movies, vlogs & clips",
    voiceOnly: "Voice Only",
    voiceOnlyDesc: "Podcasts, talks & speech",
    options: "Options",
    summaryAuto: "Auto",
    summaryDevice: "On phone",
    summaryCloud: "Cloud boost",
    summaryHighQuality: "Best quality",
    summaryBalanced: "Balanced",
    summaryEvenVolume: "Even volume",
    summaryOriginalVolume: "Original volume",
    whereToProcess: "Where to process",
    autoTitle: "Auto (Best)",
    autoDesc: "Picks fastest route",
    deviceTitle: "On my phone",
    deviceDesc: "Private & offline",
    cloudTitle: "Cloud boost",
    cloudDesc: "Free GPU for long clips",
    connectCloudLink: "Connect your free Cloud Boost URL in Settings →",
    quality: "Quality",
    balanced: "Balanced (Faster)",
    bestQuality: "Best Quality",
    sfxLevel: "Sound effects level",
    sfxSubtle: "Subtle",
    sfxNatural: "Natural",
    sfxLouder: "Louder",
    evenVolume: "Even out volume",
    evenVolumeDesc: "Makes quiet voices easier to hear",
    removeMusic: "Remove Music",
    stepRead: "Read video",
    stepRemove: "Remove music",
    stepSave: "Save video",
    onYourPhone: "On your phone",
    cloudBoost: "Cloud boost",
    etaLeft: (sec) => `~${sec}s left`,
    elapsedSec: (sec) => `${sec}s`,
    keepScreenOpen: "Keep this screen open until done",
    cancel: "Cancel",
    fallbackNotice: "Cloud boost was busy — switched to your phone automatically",
    runLocalInstead: "Run on my phone instead",
    connectCloudError:
      "Connect your free Cloud Boost address in Settings, or switch to On my phone.",
    blockedOfflineError:
      "You're offline and the offline audio engine isn't saved yet. Reconnect once to prepare Airplane Mode.",
    savedVideosTitle: (count) => `Saved Videos (${count})`,
    noSavedVideos: "No saved videos yet",
    noSavedVideosDesc:
      "Cleaned videos stay stored privately on your iPhone for offline playback and 1-tap saving to Photos or Files.",
    play: "Play",
    saveToPhotos: "Save to Photos / Files",
    download: "Download",
    deleteConfirm: "Delete?",
    deleteAria: (title) => `Delete ${title}`,
    musicRemoved: "Music Removed",
    original: "Original",
    abHint: "Tap between tracks while playing to hear the difference",
    downloadClean: "Download Clean File",
    cleanAnother: "Clean Another",
    closePlayerAria: "Close player",
    settings: "Settings",
    closeSettingsAria: "Close settings",
    offlineMode: "Offline Mode",
    offlineModeDesc:
      "Save the audio engine to your phone once so you can remove music anywhere — even in Airplane Mode.",
    saveForAirplane: (size) => `Save for Airplane Mode (${size})`,
    savingForAirplane: (pct) => `Saving for Airplane Mode (${pct}%)…`,
    reconnectToDownload: "Reconnect to Wi-Fi / Data to download",
    readyForAirplane: "Your phone is ready for Airplane Mode.",
    advancedModels: "Advanced model details",
    hwAccel: "Hardware acceleration",
    webgpuActive: "WebGPU Metal active",
    wasmActive: "WASM CPU mode",
    mrxLabel: "MRX-DnR (Fast CPU)",
    tigerLabel: "TIGER-DnR (HQ / WebGPU)",
    cached: "Cached",
    notCached: "Not cached",
    ready: "Ready",
    cacheBtn: "Cache",
    cloudBoostOptional: "Cloud Boost (Optional)",
    cloudBoostDesc:
      "Best for longer videos (10+ min). Connects to your free Hugging Face Space — no credit card needed. Leave blank to always run privately on your phone.",
    spaceAddress: "Space address",
    accessToken: "Access token",
    accessTokenHint: "(optional · higher daily limit)",
    testConnection: "Test Connection",
    save: "Save",
    language: "Language",
    appearance: "Appearance",
    light: "Light",
    dark: "Dark",
    system: "System",
    savedVideosStorage: (count, mb) => `Saved Videos: ${count} · ${mb} MB`,
    clearAll: "Clear All",
    tapToConfirm: "Tap to confirm",
    spaceConnectedMsg: "Connected — Cloud Boost ready",
    spaceOnlineMsg: "Space reachable (online)",
    spaceEnterUrlMsg: "Enter your HF Space URL first.",
    spaceHttpErrorMsg: (status) => `Space returned HTTP ${status}. Make sure it is running.`,
    spaceUnreachableMsg: "Could not reach this Space right now.",
  },
  ar: {
    docTitle: "YT Clean — إزالة الموسيقى الخلفية",
    offline: "غير متصل",
    readyOffline: "جاهز بدون نت",
    readyOfflineShort: "جاهز أوفلاين",
    switchLangLabel: "EN",
    switchLangAria: "Switch language to English",
    toggleThemeAria: "تبديل المظهر الفاتح أو الداكن",
    settingsAria: "الإعدادات",
    headline: "أزل الموسيقى الخلفية من أي فيديو.",
    subtitle: "يحافظ على وضوح الأصوات مع بقاء جودة الفيديو الأصلية كما هي.",
    yourClip: "مقطعك",
    change: "تغيير",
    audioOrVideo: "فيديو / صوت",
    estSec: (sec) => `~${sec} ث تقريبًا`,
    longVideoTipBefore:
      "معلومة: الفيديوهات الطويلة تصبح أسرع إذا ربطت مساحة تسريع سحابي مجانية من ",
    settingsLink: "الإعدادات",
    longVideoTipAfter: ".",
    chooseFile: "اختر فيديو أو ملفًا صوتيًا",
    checkingVideo: "جارٍ فحص الفيديو…",
    formatsHint: "MP4, MOV, M4A, MP3, WAV · يعمل بخصوصية على جهازك",
    whatShouldStay: "ماذا تريد أن يبقى؟",
    voiceAndSfx: "الصوت + المؤثرات",
    voiceAndSfxDesc: "للفيديوهات والأفلام والمقاطع",
    voiceOnly: "الصوت البشري فقط",
    voiceOnlyDesc: "للبودكاست والمحاضرات والحديث",
    options: "خيارات",
    summaryAuto: "تلقائي",
    summaryDevice: "على جهازي",
    summaryCloud: "سحابي",
    summaryHighQuality: "أعلى جودة",
    summaryBalanced: "متوازنة",
    summaryEvenVolume: "موازنة الصوت",
    summaryOriginalVolume: "الصوت الأصلي",
    whereToProcess: "مكان المعالجة",
    autoTitle: "تلقائي (الأفضل)",
    autoDesc: "يختار المسار الأسرع",
    deviceTitle: "على جهازي",
    deviceDesc: "خصوصية وبدون إنترنت",
    cloudTitle: "التسريع السحابي",
    cloudDesc: "مجاني وسريع للمقاطع الطويلة",
    connectCloudLink: "اربط رابط التسريع السحابي المجاني في الإعدادات ←",
    quality: "الجودة",
    balanced: "متوازنة (أسرع)",
    bestQuality: "أعلى جودة",
    sfxLevel: "مستوى المؤثرات الصوتية",
    sfxSubtle: "هادئ",
    sfxNatural: "طبيعي",
    sfxLouder: "أعلى",
    evenVolume: "موازنة مستوى الصوت",
    evenVolumeDesc: "يجعل الأصوات المنخفضة أوضح",
    removeMusic: "إزالة الموسيقى",
    stepRead: "قراءة الفيديو",
    stepRemove: "إزالة الموسيقى",
    stepSave: "حفظ الفيديو",
    onYourPhone: "على جهازك",
    cloudBoost: "التسريع السحابي",
    etaLeft: (sec) => `متبقي ~${sec} ث`,
    elapsedSec: (sec) => `${sec} ث`,
    keepScreenOpen: "أبقِ هذه الشاشة مفتوحة حتى الانتهاء",
    cancel: "إلغاء",
    fallbackNotice: "التسريع السحابي مشغول — تم التحويل للمعالجة على جهازك تلقائيًا",
    runLocalInstead: "المعالجة على جهازي بدلًا من ذلك",
    connectCloudError:
      "أضف رابط التسريع السحابي المجاني في الإعدادات، أو اختر «على جهازي».",
    blockedOfflineError:
      "أنت غير متصل بالإنترنت ولم يُحفظ محرك الصوت بعد. اتصل بالإنترنت مرة واحدة لتجهيز وضع الطيران.",
    savedVideosTitle: (count) => `الفيديوهات المحفوظة (${count})`,
    noSavedVideos: "لا توجد فيديوهات محفوظة بعد",
    noSavedVideosDesc:
      "تبقى الفيديوهات المنظّفة محفوظة بخصوصية على جهازك للتشغيل بدون إنترنت والحفظ بضغطة واحدة في الصور أو الملفات.",
    play: "تشغيل",
    saveToPhotos: "حفظ في الصور / الملفات",
    download: "تنزيل",
    deleteConfirm: "حذف؟",
    deleteAria: (title) => `حذف ${title}`,
    musicRemoved: "بدون موسيقى",
    original: "الأصلي",
    abHint: "بدّل بينهما أثناء التشغيل لسماع الفرق",
    downloadClean: "تنزيل الملف النظيف",
    cleanAnother: "تنظيف فيديو آخر",
    closePlayerAria: "إغلاق المشغّل",
    settings: "الإعدادات",
    closeSettingsAria: "إغلاق الإعدادات",
    offlineMode: "الوضع بدون إنترنت",
    offlineModeDesc:
      "احفظ محرك فصل الصوت على هاتفك مرة واحدة لإزالة الموسيقى في أي مكان — حتى في وضع الطيران.",
    saveForAirplane: (size) => `حفظ لوضع الطيران (${size})`,
    savingForAirplane: (pct) => `جارٍ الحفظ لوضع الطيران (${pct}%)…`,
    reconnectToDownload: "اتصل بالواي فاي أو البيانات للتنزيل",
    readyForAirplane: "هاتفك جاهز للعمل في وضع الطيران.",
    advancedModels: "تفاصيل النماذج المتقدمة",
    hwAccel: "تسريع الرسوميات",
    webgpuActive: "WebGPU Metal مفعّل",
    wasmActive: "وضع المعالج WASM",
    mrxLabel: "MRX-DnR (معالج سريع)",
    tigerLabel: "TIGER-DnR (جودة عالية / WebGPU)",
    cached: "محفوظ",
    notCached: "غير محفوظ",
    ready: "جاهز",
    cacheBtn: "حفظ",
    cloudBoostOptional: "التسريع السحابي (اختياري)",
    cloudBoostDesc:
      "ممتاز للفيديوهات الطويلة (+10 دقائق). يتصل بمساحة Hugging Face مجانية بدون بطاقة. اتركه فارغًا للمعالجة على جهازك دائمًا.",
    spaceAddress: "رابط المساحة",
    accessToken: "رمز الوصول",
    accessTokenHint: "(اختياري · حد يومي أعلى)",
    testConnection: "اختبار الاتصال",
    save: "حفظ",
    language: "اللغة",
    appearance: "المظهر",
    light: "فاتح",
    dark: "داكن",
    system: "النظام",
    savedVideosStorage: (count, mb) => `المحفوظات: ${count} · ${mb} م.ب`,
    clearAll: "مسح الكل",
    tapToConfirm: "اضغط للتأكيد",
    spaceConnectedMsg: "متصل — التسريع السحابي جاهز",
    spaceOnlineMsg: "المساحة متاحة حاليًا",
    spaceEnterUrlMsg: "أدخل رابط مساحة Hugging Face أولًا.",
    spaceHttpErrorMsg: (status) =>
      `المساحة أعادت رمز HTTP ${status}. تأكد أنها قيد التشغيل.`,
    spaceUnreachableMsg: "تعذر الوصول إلى المساحة حاليًا.",
  },
};
