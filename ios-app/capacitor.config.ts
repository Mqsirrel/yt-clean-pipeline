import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "com.mqsirrel.ytclean",
  appName: "YT Clean",
  webDir: "../pwa/dist",
  ios: {
    contentInset: "automatic",
    allowsLinkPreview: false,
    preferredContentMode: "mobile",
    scrollEnabled: true,
  },
};

export default config;
