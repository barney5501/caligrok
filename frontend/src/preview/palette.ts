const names = ["Sand", "Slate", "Rust", "Forest", "Teal", "Ochre", "Ivory", "Cocoa", "Ink", "White"]

// Read the actual Tailwind tokens so the preview and downloads stay in sync.
export function readPalette() {
  const style = getComputedStyle(document.documentElement)
  // CSS minification can turn #FFFFFF into #fff or #808080 into gray.
  // Canvas serializes opaque sRGB colors as six-digit hex.
  const context = document.createElement("canvas").getContext("2d")
  return names.map((name) => {
    const [base, ...shades] = Array.from({ length: 6 }, (_, index) => {
      const token = name.toLowerCase() + (index ? "-" + index : "")
      const value = style.getPropertyValue("--color-" + token).trim()
      if (context) context.fillStyle = value
      const hex = String(context?.fillStyle ?? value).toUpperCase()
      return { token, hex }
    })
    return { name, base, shades }
  })
}

export type Palette = ReturnType<typeof readPalette>
export type Swatch = Palette[number]["base"]

export function paletteText(palette: Palette, format: string, includeShades: boolean) {
  const colors = palette.flatMap(({ base, shades }) => includeShades ? [base, ...shades] : [base])
  if (format === "json") {
    return JSON.stringify(Object.fromEntries(colors.map(({ token, hex }) => [token, hex])), null, 2)
  }
  const lines = colors.map(({ token, hex }) => "  --color-" + token + ": " + hex + ";")
  return [":root {", ...lines, "}"].join("\n")
}
