import { defineConfig } from "astro/config";
import tailwindcss from "@tailwindcss/vite";
import images from "./scripts/images.ts";

export default defineConfig({
  site: "https://tiny-voca-ar-site.pages.dev",
  // Two pages only: fetch the other one when a nav link is hovered or focused.
  prefetch: { prefetchAll: true, defaultStrategy: "hover" },
  // After the build: render the social preview card, then compress every image in dist/ (scripts/images.ts).
  integrations: [images()],
  vite: {
    plugins: [tailwindcss()],
  },
});
