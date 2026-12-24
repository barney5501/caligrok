import { useState } from "react"
import { Check, Copy } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip"
import { ThemeToggle } from "@/components/theme-toggle"
import { cn } from "@/lib/utils"
import { paletteText, readPalette, type Swatch } from "./palette"
import { ComponentPreview } from "./component-preview"

function CopyButton({ color, large = false }: { color: Swatch; large?: boolean }) {
  const [notice, setNotice] = useState("")
  async function copy() {
    try {
      await navigator.clipboard.writeText(color.hex)
      setNotice("Copied " + color.hex)
    } catch {
      setNotice("Copy manually: " + color.hex)
    }
    window.setTimeout(() => setNotice(""), 1800)
  }

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={copy}
          aria-label={"Copy " + color.token + " " + color.hex}
          className={cn(
            "group relative grid w-full place-items-center focus-visible:z-10",
            large ? "h-20 rounded-lg ring-1 ring-black/10 ring-inset sm:h-24 dark:ring-white/20" : "h-7",
          )}
          style={{ backgroundColor: color.hex }}
        >
          <span className={cn(
            "rounded-md bg-black/65 p-1.5 text-white opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100",
            notice && "opacity-100",
          )}>
            {notice.startsWith("Copied") ? <Check size={14} /> : <Copy size={14} />}
          </span>
          <span className="sr-only" role="status">{notice}</span>
        </button>
      </TooltipTrigger>
      <TooltipContent sideOffset={5} className="font-mono">{notice || color.hex}</TooltipContent>
    </Tooltip>
  )
}

export function DesignSystem() {
  const [palette] = useState(readPalette)
  const [copyLabel, setCopyLabel] = useState("Copy CSS")

  async function copyPalette() {
    try {
      await navigator.clipboard.writeText(paletteText(palette, "css", true))
      setCopyLabel("Copied")
    } catch {
      setCopyLabel("Clipboard unavailable")
    }
    window.setTimeout(() => setCopyLabel("Copy CSS"), 1800)
  }

  const container = "mx-auto w-full max-w-[1184px] px-5 sm:px-8"
  return (
    <TooltipProvider delayDuration={250}>
      <header className="border-b bg-card">
        <div className={cn(container, "flex h-[72px] items-center justify-between")}>
          <div className="flex items-center gap-3 sm:gap-5">
            <div className="flex items-center gap-2.5 text-[23px] font-bold tracking-[-0.05em]">
              <img src="/caligo.svg" width="34" height="31" alt="" />
              Caligo
            </div>
            <Separator orientation="vertical" className="data-[orientation=vertical]:h-5" />
            <h1 className="text-[13px] font-medium text-muted-foreground max-[370px]:sr-only sm:text-sm">Design system</h1>
          </div>
          <ThemeToggle />
        </div>
      </header>
      <main className={cn(container, "py-9 sm:py-11")}>
        <section aria-labelledby="palette-heading">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 id="palette-heading" className="text-[28px] font-semibold tracking-[-0.04em]">Color palette</h2>
              <p className="mt-1 text-muted-foreground">Select a swatch to copy its hex value.</p>
            </div>
            <Button variant="outline" className="bg-card" onClick={copyPalette} aria-live="polite">
              {copyLabel === "Copied" ? <Check /> : <Copy />} {copyLabel}
            </Button>
          </div>
          <div className="mt-6 grid grid-cols-5 gap-x-2 gap-y-6 sm:gap-x-3 lg:grid-cols-10">
            {palette.map(({ name, base, shades }) => (
              <div key={name}>
                <CopyButton color={base} large />
                <div className="my-3 sm:my-4">
                  <h3 className="text-[13px] font-semibold sm:text-sm">{name}</h3>
                  <p className="mt-0.5 font-mono text-[10px] text-muted-foreground sm:text-xs">{base.hex}</p>
                </div>
                <div className="overflow-clip rounded-lg focus-within:ring-2 focus-within:ring-ring">
                  {shades.map((shade) => <CopyButton key={shade.token} color={shade} />)}
                </div>
              </div>
            ))}
          </div>
        </section>
        <Separator className="my-8 sm:my-10" />
        <section aria-labelledby="components-heading">
          <h2 id="components-heading" className="mb-5 text-[23px] font-semibold tracking-[-0.035em]">Components</h2>
          <ComponentPreview palette={palette} />
        </section>
      </main>
    </TooltipProvider>
  )
}
