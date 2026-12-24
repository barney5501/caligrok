import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import "@fontsource-variable/inter/index.css"
import "@fontsource-variable/jetbrains-mono/index.css"
import "./index.css"
import { DesignSystem } from "@/preview/design-system"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <DesignSystem />
  </StrictMode>,
)
