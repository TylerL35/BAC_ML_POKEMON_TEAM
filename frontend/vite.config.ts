/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";
import { cardlabMock } from "./mock/server.ts";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const api = env.CARDLAB_API_URL || "http://localhost:8000";
  const mock = mode === "mock";

  return {
    plugins: [react(), ...(mock ? [cardlabMock()] : [])],
    server: {
      port: 5180,
      // Same-origin /v1 calls, forwarded to the grading service: no CORS change needed on its side.
      proxy: mock ? undefined : { "/v1": { target: api, changeOrigin: true } },
    },
    preview: { proxy: { "/v1": { target: api, changeOrigin: true } } },
    test: {
      environment: "jsdom",
      include: ["tests/**/*.test.{ts,tsx}"],
    },
  };
});
