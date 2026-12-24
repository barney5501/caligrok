import { useContext } from "react"
import { Plus, Trash2 } from "lucide-react"
import type { DistributionSpec } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { NumberField, NumberInput } from "./inputs"
import { TextsContext } from "./texts"

type Change = (spec: DistributionSpec) => void

interface Parameter {
  key: "mean" | "std" | "min" | "max" | "rate" | "loc" | "mu" | "sigma" | "p_true"
  label: string
  optional?: boolean
}

const bounds: Parameter[] = [
  { key: "min", label: "Kept at least", optional: true },
  { key: "max", label: "Kept at most", optional: true },
]

const parameters: Partial<Record<DistributionSpec["kind"], Parameter[]>> = {
  normal: [{ key: "mean", label: "Mean" }, { key: "std", label: "Std" }, ...bounds],
  uniform: [{ key: "min", label: "Low" }, { key: "max", label: "High" }],
  exponential: [{ key: "rate", label: "Rate" }, { key: "loc", label: "Starts at", optional: true }, ...bounds],
  lognormal: [{ key: "mu", label: "Mu" }, { key: "sigma", label: "Sigma" }, ...bounds],
  boolean: [{ key: "p_true", label: "Share of true (0 to 1)" }],
}

function without<T>(list: T[], index: number) {
  return list.filter((_, i) => i !== index)
}

const replaced = <T,>(list: T[], index: number, value: T) => list.map((item, i) => (i === index ? value : item))

/** Text typed for a category, as the same type as the categories the model already has. */
function categoryValue(text: string, categories: unknown[]) {
  if (categories.every((item) => typeof item === "number") && text.trim() && Number.isFinite(Number(text))) {
    return Number(text)
  }
  if (categories.every((item) => typeof item === "boolean") && /^(true|false)$/.test(text)) return text === "true"
  return text
}

function Categories({ name, spec, onChange }: { name: string; spec: DistributionSpec; onChange: Change }) {
  const { setText } = useContext(TextsContext)
  const categories = spec.categories ?? []
  const weights = spec.probabilities ?? []

  function remove(index: number) {
    // The rows below move up, so what was typed in them no longer belongs to them.
    categories.forEach((_, i) => setText(`${name} weight ${i + 1}`, undefined))
    onChange({ ...spec, categories: without(categories, index), probabilities: without(weights, index) })
  }

  return (
    <div className="space-y-1.5">
      <p className="text-muted-foreground">Categories and their weights</p>
      {categories.map((category, index) => (
        <div key={index} className="flex items-center gap-2">
          <Input
            aria-label={`${name} category ${index + 1}`}
            className="h-8 w-48 font-mono"
            value={String(category)}
            onChange={(event) =>
              onChange({ ...spec, categories: replaced(categories, index, categoryValue(event.target.value, categories)) })
            }
          />
          <NumberInput
            name={`${name} weight ${index + 1}`}
            value={weights[index]}
            onValue={(value) => onChange({ ...spec, probabilities: replaced(weights, index, value!) })}
          />
          <Button type="button" variant="ghost" size="icon-sm" aria-label={`Remove ${name} category ${index + 1}`} onClick={() => remove(index)}>
            <Trash2 />
          </Button>
        </div>
      ))}
      <Button
        type="button"
        variant="outline"
        size="sm"
        onClick={() => onChange({ ...spec, categories: [...categories, ""], probabilities: [...weights, 0] })}
      >
        <Plus /> Add category
      </Button>
    </div>
  )
}

function Histogram({ name, spec, onChange }: { name: string; spec: DistributionSpec; onChange: Change }) {
  const { setText } = useContext(TextsContext)
  const edges = spec.bin_edges ?? []
  const weights = spec.probabilities ?? []
  const edge = (index: number) => (
    <NumberInput
      name={`${name} edge ${index + 1}`}
      value={edges[index]}
      onValue={(value) => onChange({ ...spec, bin_edges: replaced(edges, index, value!) })}
    />
  )

  function remove(index: number) {
    edges.forEach((_, i) => {
      setText(`${name} edge ${i + 1}`, undefined)
      setText(`${name} weight ${i + 1}`, undefined)
    })
    onChange({ ...spec, bin_edges: without(edges, index + 1), probabilities: without(weights, index) })
  }

  return (
    <div className="space-y-1.5">
      <p className="text-muted-foreground">Bins: each ends where the next one starts</p>
      <div className="flex items-center gap-2">
        <span className="w-20">starts at</span>
        {edge(0)}
      </div>
      {weights.map((weight, index) => (
        <div key={index} className="flex items-center gap-2">
          <span className="w-20">up to</span>
          {edge(index + 1)}
          <span>weight</span>
          <NumberInput
            name={`${name} weight ${index + 1}`}
            value={weight}
            onValue={(value) => onChange({ ...spec, probabilities: replaced(weights, index, value!) })}
          />
          <Button type="button" variant="ghost" size="icon-sm" aria-label={`Remove ${name} bin ${index + 1}`} onClick={() => remove(index)}>
            <Trash2 />
          </Button>
        </div>
      ))}
      <Button
        type="button"
        variant="outline"
        size="sm"
        onClick={() => {
          const last = edges.at(-1) ?? 0
          const width = last - (edges.at(-2) ?? last - 1)
          onChange({ ...spec, bin_edges: [...edges, last + width], probabilities: [...weights, 0] })
        }}
      >
        <Plus /> Add bin
      </Button>
    </div>
  )
}

/** The values of one distribution. `name` tells its inputs apart from every other one. */
export function DistributionValues({ name, spec, onChange }: { name: string; spec: DistributionSpec; onChange: Change }) {
  const inner = `${name} ${spec.kind}`
  if (spec.kind === "categorical") return <Categories name={inner} spec={spec} onChange={onChange} />
  if (spec.kind === "histogram") return <Histogram name={inner} spec={spec} onChange={onChange} />
  return (
    <div className="flex flex-wrap items-end gap-3">
      {parameters[spec.kind]!.map(({ key, label, optional }) => (
        <NumberField
          key={key}
          label={label}
          name={`${inner} ${key}`}
          value={spec[key]}
          optional={optional}
          onValue={(value) => onChange({ ...spec, [key]: value })}
        />
      ))}
    </div>
  )
}
