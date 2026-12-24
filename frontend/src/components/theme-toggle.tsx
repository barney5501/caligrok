import { useState } from "react"
import { Moon, Sun } from "lucide-react"
import { cn } from "@/lib/utils"

const themes = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
] as const

export function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"))

  function changeTheme(theme: "light" | "dark") {
    const isDark = theme === "dark"
    document.documentElement.classList.toggle("dark", isDark)
    setDark(isDark)
    try {
      localStorage.setItem("caligo-theme", theme)
    } catch {
      // Theme switching also works in storage-restricted browsers.
    }
  }

  return (
    <div className="flex rounded-lg border bg-muted p-1" role="group" aria-label="Color theme">
      {themes.map(({ value, label, icon: Icon }) => {
        const active = value === (dark ? "dark" : "light")
        return (
          <button
            key={value}
            type="button"
            aria-label={label}
            aria-pressed={active}
            onClick={() => changeTheme(value)}
            className={cn(
              "flex h-7 items-center gap-2 rounded-md px-2 text-[13px] font-medium transition-colors sm:px-3",
              active ? "bg-card text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
            )}
          >
            <Icon size={15} aria-hidden />
            <span className="hidden sm:inline">{label}</span>
          </button>
        )
      })}
    </div>
  )
}
