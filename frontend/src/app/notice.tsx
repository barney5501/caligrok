import type { ReactNode } from "react"
import { cn } from "@/lib/utils"

/** A full-area message for when there is nothing to show yet. */
export function EmptyState({ title, children, tone }: { title: string; children?: ReactNode; tone?: "danger" }) {
  return (
    <div role={tone ? "alert" : "status"} className="grid flex-1 place-items-center px-6 py-12 text-center">
      <div className="max-w-md">
        <p className={cn("text-base font-semibold", tone && "text-destructive")}>{title}</p>
        {children && <div className="mt-2 break-words text-muted-foreground">{children}</div>}
      </div>
    </div>
  )
}

export function Banner({ tone, children }: { tone: "danger" | "warning"; children: ReactNode }) {
  return (
    <div
      role="alert"
      className={cn(
        "border-b px-4 py-2.5",
        tone === "danger" ? "bg-danger text-danger-foreground" : "bg-warning text-warning-foreground",
      )}
    >
      {children}
    </div>
  )
}
