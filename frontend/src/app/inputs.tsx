import { useContext, useId } from "react"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { parseNumber } from "@/lib/edit"
import { cn } from "@/lib/utils"
import { TextsContext } from "./texts"

interface NumberProps {
  /** Unique within the entity; also the accessible name. */
  name: string
  value: number | null | undefined
  optional?: boolean
  integer?: boolean
  className?: string
  disabled?: boolean
  id?: string
  onValue: (value: number | null) => void
}

export function NumberInput({ name, value, optional, integer, className, onValue, ...props }: NumberProps) {
  const { texts, setText } = useContext(TextsContext)
  const typed = texts[name]
  return (
    <Input
      {...props}
      aria-label={name}
      inputMode="decimal"
      className={cn("h-8 w-28 font-mono", className)}
      value={typed ?? (value == null ? "" : String(value))}
      aria-invalid={typed !== undefined && parseNumber(typed, { optional, integer }) === undefined}
      onChange={(event) => {
        const text = event.target.value
        const next = parseNumber(text, { optional, integer })
        setText(name, next !== undefined && String(next ?? "") === text ? undefined : text)
        if (next !== undefined) onValue(next)
      }}
    />
  )
}

export function NumberField({ label, ...props }: NumberProps & { label: string }) {
  const id = useId()
  return (
    <div className="grid gap-1">
      <Label htmlFor={id}>{label}</Label>
      <NumberInput id={id} {...props} />
    </div>
  )
}

export function Choice({ name, value, options, onValue, className }: {
  name: string
  value: string
  options: readonly string[]
  onValue: (value: string) => void
  className?: string
}) {
  return (
    <Select value={value} onValueChange={onValue}>
      <SelectTrigger size="sm" aria-label={name} className={cn("w-40 font-mono", className)}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {options.map((option) => <SelectItem key={option} value={option}>{option}</SelectItem>)}
      </SelectContent>
    </Select>
  )
}

export function ChoiceField({ label, ...props }: Parameters<typeof Choice>[0] & { label: string }) {
  return (
    <div className="grid gap-1">
      <span aria-hidden className="text-sm leading-none font-medium">{label}</span>
      <Choice {...props} />
    </div>
  )
}
