import { useState } from "react"
import { CodeXml, Download, MousePointer2, RotateCcw, SlidersHorizontal, Type } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Switch } from "@/components/ui/switch"
import { paletteText, type Palette } from "./palette"

const defaults = { filename: "caligo-theme", format: "css", shades: true }
const title = "flex items-center gap-2 text-base font-semibold tracking-tight [&>svg]:size-[18px] [&>svg]:text-primary"
const card = "gap-5 p-5 shadow-xs sm:p-6"

export function ComponentPreview({ palette }: { palette: Palette }) {
  const [settings, setSettings] = useState(defaults)
  const { filename, format, shades } = settings
  const contents = paletteText(palette, format, shades)
  const file = (filename.trim() || defaults.filename) + "." + format

  function download() {
    const mime = format === "css" ? "text/css" : "application/json"
    const url = URL.createObjectURL(new Blob([contents], { type: mime }))
    const link = document.createElement("a")
    link.href = url
    link.download = file
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return (
    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
      <Card className={card + " md:col-span-2 lg:col-span-1"}>
        <h3 className={title}><Type /> Typography</h3>
        <div className="flex flex-1 flex-col justify-between gap-4">
          <div>
            <p className="text-[28px] leading-tight font-semibold tracking-[-0.04em]">Synthetic data</p>
            <p className="mt-1 text-xs text-muted-foreground">Inter · Semibold · 28px</p>
          </div>
          <div>
            <p>The quick brown fox jumps over the lazy dog.</p>
            <p className="mt-1 text-xs text-muted-foreground">Inter · Regular · 14px</p>
          </div>
          <div>
            <code className="text-[13px] text-primary">employee_id = 42</code>
            <p className="mt-1 text-xs text-muted-foreground">JetBrains Mono · Regular · 13px</p>
          </div>
        </div>
      </Card>
      <Card className={card}>
        <h3 className={title}><SlidersHorizontal /> Form controls</h3>
        <div className="grid gap-4">
          <div className="grid gap-2">
            <Label htmlFor="filename">File name</Label>
            <Input id="filename" placeholder={defaults.filename} value={filename}
              onChange={(e) => setSettings({ ...settings, filename: e.target.value })} />
          </div>
          <div className="grid gap-2">
            <Label htmlFor="format">Export format</Label>
            <Select value={format} onValueChange={(value) => setSettings({ ...settings, format: value })}>
              <SelectTrigger id="format" className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="css">CSS variables</SelectItem>
                <SelectItem value="json">JSON</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="flex items-center justify-between">
            <Label htmlFor="shades">Include shades</Label>
            <Switch id="shades" checked={shades}
              onCheckedChange={(value) => setSettings({ ...settings, shades: value })} />
          </div>
        </div>
      </Card>
      <Card className={card}>
        <h3 className={title}><MousePointer2 /> Actions &amp; status</h3>
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={download}><Download /> Export</Button>
          <Dialog>
            <DialogTrigger asChild>
              <Button variant="outline"><CodeXml /> Preview</Button>
            </DialogTrigger>
            <DialogContent className="max-h-[90dvh] overflow-auto">
              <DialogHeader>
                <DialogTitle className="break-all">{file}</DialogTitle>
                <DialogDescription>Palette preview with {shades ? 60 : 10} colors</DialogDescription>
              </DialogHeader>
              <pre className="max-h-[52dvh] overflow-auto rounded-lg bg-muted p-4 text-xs leading-6">{contents}</pre>
              <Button onClick={download}><Download /> Export</Button>
            </DialogContent>
          </Dialog>
          <Button variant="ghost" size="icon" aria-label="Reset export settings" title="Reset export settings"
            onClick={() => setSettings(defaults)}><RotateCcw /></Button>
        </div>
        <Separator />
        <div>
          <p className="mb-3 text-[13px] font-medium text-muted-foreground">Status badges</p>
          <div className="grid grid-cols-[auto_auto] justify-start gap-x-3 gap-y-2">
            {(["success", "info", "warning", "danger"] as const).map((variant, i) => (
              <Badge key={variant} variant={variant} className="gap-1.5 px-2.5 py-1">
                <span className="size-1.5 rounded-full bg-current" />
                {["Ready", "Running", "Pending", "Failed"][i]}
              </Badge>
            ))}
          </div>
        </div>
      </Card>
    </div>
  )
}
