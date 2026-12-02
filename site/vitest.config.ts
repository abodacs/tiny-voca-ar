/// <reference types="vitest/config" />
import { getViteConfig } from "astro/config";

// Astro's Vite config, so a test can render .astro components (astro/container).
export default getViteConfig({
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
  },
});
