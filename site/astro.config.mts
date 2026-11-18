import { defineConfig } from "astro/config";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  site: "https://tiny-voca-ar.pages.dev",
  build: { inlineStylesheets: "auto" },
  vite: {
    plugins: [tailwindcss()],
    build: { cssMinify: true },
  },
});
