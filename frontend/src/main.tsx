import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { QueryClientProvider } from "@tanstack/react-query"
import "@fontsource-variable/inter/index.css"
import "@fontsource-variable/jetbrains-mono/index.css"
import "./index.css"
import { createQueryClient } from "@/api/query-client"
import { DesignSystem } from "@/preview/design-system"

const queryClient = createQueryClient()

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <DesignSystem />
    </QueryClientProvider>
  </StrictMode>,
)
