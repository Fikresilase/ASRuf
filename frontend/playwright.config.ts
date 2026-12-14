import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  use: { baseURL: "http://localhost:3109", channel: "chrome" },
  webServer: {
    command: "node node_modules/next/dist/bin/next dev -p 3109",
    url: "http://localhost:3109",
    timeout: 120000,
  },
});
