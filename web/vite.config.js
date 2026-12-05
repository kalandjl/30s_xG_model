import { defineConfig } from "vite";

// dev page on :5173 talks to the fastapi server on :8000
export default defineConfig({
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
});
