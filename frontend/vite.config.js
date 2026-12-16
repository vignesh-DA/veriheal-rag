import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";

const testPdf = "\0virtual:test-pdf-url";
export default defineConfig(({ mode }) => ({
  plugins: mode === "test" ? [{
    name: "offline-test-pdf",
    enforce: "pre",
    resolveId(id) { return id.endsWith(".pdf?url") ? testPdf : null; },
    load(id) { return id === testPdf ? "export default '/mock-demo.pdf';" : null; },
  }] : [],
  server: {
    fs: { allow: [".", fs.realpathSync(path.resolve(import.meta.dirname, ".."))] },
    proxy: { "/health": "http://127.0.0.1:8000" },
  },
  preview: { proxy: { "/health": "http://127.0.0.1:8000" } },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: "pdf-viewer", test: /node_modules[\\/]pdfjs-dist/ },
            { name: "provenance", test: /node_modules[\\/]@xyflow/ },
            { name: "react-runtime", test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/ },
          ],
        },
      },
      onLog(level, log, handler) {
        // These dependency directives govern server components and compiler passes.
        // This entry builds an already-compiled, browser-only React application.
        if (log.code === "MODULE_LEVEL_DIRECTIVE" &&
            /["']use (client|no memo)["']/.test(log.message) &&
            /node_modules[\\/](?:@xyflow[\\/]react|react-compiler-runtime)[\\/]/.test(log.message)) return;
        handler(level, log);
      },
    },
  },
}));
