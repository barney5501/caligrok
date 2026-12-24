import type { ServerResponse } from "node:http"
import { fileURLToPath, URL } from "node:url"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig, type ProxyOptions } from "vite"

const backend: ProxyOptions = {
  target: `http://127.0.0.1:${process.env.CALIGO_API_PORT ?? "8000"}`,
  configure: (proxy) => {
    // Answer 502 when the backend is down, so the app can say "cannot reach the engine".
    proxy.on("error", (_error, _request, response) => {
      const res = response as ServerResponse
      if (!res.headersSent) res.writeHead(502).end()
    })
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  server: {
    proxy: {
      "^/api/": backend,
      "^/entities(/|\\?|$)": backend,
      "^/docs": backend,
      "^/openapi\\.json": backend,
    },
  },
})
