import { defineConfig } from "vite";

export default defineConfig({
  server: { proxy: { "/live": "http://127.0.0.1:8765" } },
  build: { rollupOptions: { input: ["index.html", "lab.html", "showcase.html"] } },
});
