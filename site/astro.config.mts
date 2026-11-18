import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://tiny-voca-ar.pages.dev",
  i18n: {
    defaultLocale: "ar",
    locales: ["ar", "en"],
    routing: { prefixDefaultLocale: false },
  },
  build: { inlineStylesheets: "auto" },
  vite: { build: { cssMinify: true } },
});
