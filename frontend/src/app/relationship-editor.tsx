import { useContext, useState } from "react"
import { Plus, Trash2 } from "lucide-react"
import type { DependencySpec, DistributionSpec, EntitySpec } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { distributionKinds, newDistribution } from "@/lib/edit"
import {
  categoryColumns,
  categoryDistribution,
  columnValues,
  condition,
  newRow,
  numericColumns,
  recolumn,
  reparent,
  retarget,
  rowKeys,
  type Copula,
  type Cpt,
  type PerCategory,
} from "@/lib/relationships"
import { DistributionValues } from "./distribution-editor"
import { ChoiceField, Choice, NumberInput } from "./inputs"
import { TextsContext } from "./texts"

interface EditorProps<T> {
  /** Starts the name of every input of this relationship. */
  name: string
  entity: EntitySpec
  dependency: T
  onChange: (dependency: T) => void
}

/** Forget what was typed in inputs that are gone, so that it does not hold up saving. */
function useForget() {
  const { texts, setText } = useContext(TextsContext)
  return (prefix: string) =>
    Object.keys(texts)
      .filter((name) => name.startsWith(prefix))
      .forEach((name) => setText(name, undefined))
}

const without = <T,>(record: Record<string, T>, key: string) =>
  Object.fromEntries(Object.entries(record).filter(([name]) => name !== key))

/** The columns a choice can name: the eligible ones and whatever the file already says. */
const including = (options: string[], ...current: string[]) => [...new Set([...options, ...current])]

function Columns({ legend, options, chosen, least, onChange }: {
  legend: string
  options: string[]
  chosen: string[]
  least: number
  onChange: (chosen: string[]) => void
}) {
  return (
    <fieldset className="flex flex-wrap items-center gap-x-4 gap-y-1">
      <legend className="mb-1 font-medium">{legend}</legend>
      {options.map((option) => (
        <label key={option} className="flex items-center gap-1.5 font-mono">
          <input
            type="checkbox"
            className="size-4 accent-primary"
            checked={chosen.includes(option)}
            disabled={chosen.includes(option) && chosen.length <= least}
            onChange={(event) =>
              onChange(event.target.checked ? [...chosen, option] : chosen.filter((item) => item !== option))
            }
          />
          {option}
        </label>
      ))}
    </fieldset>
  )
}

/** A value the model does not list yet. */
function AddValue({ label, onAdd }: { label: string; onAdd: (value: string) => void }) {
  const [value, setValue] = useState("")
  return (
    <div className="flex items-center gap-2">
      <Input aria-label={label} placeholder={label} className="h-8 w-48 font-mono" value={value} onChange={(event) => setValue(event.target.value)} />
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={!value}
        onClick={() => {
          onAdd(value)
          setValue("")
        }}
      >
        <Plus /> {label}
      </Button>
    </div>
  )
}

function Matrix({ name, caption, fields, matrix, onChange }: {
  name: string
  caption?: string
  fields: string[]
  matrix: number[][]
  onChange: (matrix: number[][]) => void
}) {
  return (
    <div className="max-w-full overflow-auto">
      {caption && <p className="mb-1 text-muted-foreground">{caption}</p>}
      <table className="font-mono">
        <thead>
          <tr>
            <td />
            {fields.map((field) => <th key={field} scope="col" className="px-2 py-1 font-medium">{field}</th>)}
          </tr>
        </thead>
        <tbody>
          {fields.map((row, i) => (
            <tr key={row}>
              <th scope="row" className="pr-2 text-left font-medium">{row}</th>
              {fields.map((column, j) => (
                <td key={column} className="p-0.5 text-center text-muted-foreground">
                  {j > i ? (
                    <NumberInput
                      name={`${name} ${row} × ${column}`}
                      className="w-20"
                      value={matrix[i][j]}
                      // Both halves, so that the matrix stays symmetric.
                      onValue={(value) =>
                        onChange(matrix.map((values, a) => values.map((old, b) => ((a === i && b === j) || (a === j && b === i) ? value! : old))))
                      }
                    />
                  ) : (
                    matrix[i][j]
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function CopulaEditor({ name, entity, dependency, onChange }: EditorProps<Copula>) {
  const forget = useForget()
  const { fields, correlation_matrix, condition_field, per_category_correlations } = dependency
  const grids = Object.entries(per_category_correlations ?? {})
  const missing = condition_field
    ? columnValues(entity, condition_field).filter((value) => !per_category_correlations?.[value])
    : []
  const conditions = including(
    categoryColumns(entity).filter((column) => !fields.includes(column)),
    ...(condition_field ? [condition_field] : []),
  )
  const setGrid = (category: string, matrix: number[][]) =>
    onChange({ ...dependency, per_category_correlations: { ...per_category_correlations, [category]: matrix } })

  return (
    <>
      <Columns
        legend="Columns that move together"
        options={including(numericColumns(entity), ...fields)}
        chosen={fields}
        least={2}
        onChange={(next) => {
          forget(`${name} `)
          onChange(recolumn(dependency, next))
        }}
      />
      <ChoiceField
        label="A grid for each value of"
        name={`${name} condition column`}
        value={condition_field ?? "none"}
        options={["none", ...conditions]}
        onValue={(column) => {
          forget(`${name} `)
          onChange(condition(entity, dependency, column === "none" ? null : column))
        }}
      />
      <p className="text-muted-foreground">Correlations from -1 to 1.</p>
      {grids.map(([category, matrix]) => (
        <Matrix
          key={category}
          name={`${name} ${category}`}
          caption={`${condition_field} = ${category}`}
          fields={fields}
          matrix={matrix}
          onChange={(next) => setGrid(category, next)}
        />
      ))}
      {missing.map((category) => (
        <Button key={category} type="button" variant="outline" size="sm" onClick={() => setGrid(category, correlation_matrix)}>
          <Plus /> Grid for {category}
        </Button>
      ))}
      <Matrix
        name={name}
        caption={grids.length ? `any other ${condition_field}` : undefined}
        fields={fields}
        matrix={correlation_matrix}
        onChange={(next) => onChange({ ...dependency, correlation_matrix: next })}
      />
    </>
  )
}

function CptEditor({ name, entity, dependency, onChange }: EditorProps<Cpt>) {
  const forget = useForget()
  const [added, setAdded] = useState<string[]>([])
  const { parents, target, table } = dependency
  const values = [
    ...new Set([...columnValues(entity, target), ...Object.values(table).flatMap(Object.keys), ...added]),
  ]
  const missing = rowKeys(entity, parents).filter((key) => !table[key])
  const setRows = (rows: Cpt["table"]) => onChange({ ...dependency, table: rows })

  return (
    <>
      <div className="flex flex-wrap items-end gap-4">
        <ChoiceField
          label="Sets column"
          name={`${name} target column`}
          value={target}
          options={including(categoryColumns(entity).filter((column) => !parents.includes(column)), target)}
          onValue={(next) => {
            forget(`${name} `)
            onChange(retarget(entity, dependency, next))
          }}
        />
        <Columns
          legend="Depending on"
          options={including(categoryColumns(entity).filter((column) => column !== target), ...parents)}
          chosen={parents}
          least={1}
          onChange={(next) => {
            forget(`${name} `)
            onChange(reparent(entity, dependency, next))
          }}
        />
      </div>
      <div className="max-w-full overflow-auto">
        <p className="mb-1 text-muted-foreground">Weights: each row is shared out in proportion to them.</p>
        <table className="font-mono">
          <thead>
            <tr>
              <th scope="col" className="pr-2 text-left font-medium">{parents.join(" | ")}</th>
              {values.map((value) => <th key={value} scope="col" className="px-2 py-1 font-medium">{value}</th>)}
              <td />
            </tr>
          </thead>
          <tbody>
            {Object.entries(table).map(([key, row]) => (
              <tr key={key}>
                <th scope="row" className="pr-2 text-left font-medium">{key.split("|").join(" | ")}</th>
                {values.map((value) => (
                  <td key={value} className="p-0.5">
                    <NumberInput
                      name={`${name} ${key} → ${value}`}
                      className="w-20"
                      value={row[value]}
                      optional
                      onValue={(weight) =>
                        setRows({ ...table, [key]: weight === null ? without(row, value) : { ...row, [value]: weight } })
                      }
                    />
                  </td>
                ))}
                <td>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon-sm"
                    aria-label={`Remove ${name} row ${key}`}
                    onClick={() => {
                      forget(`${name} ${key} → `)
                      setRows(without(table, key))
                    }}
                  >
                    <Trash2 />
                  </Button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {missing.length > 0 && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => setRows({ ...table, ...Object.fromEntries(missing.map((key) => [key, newRow(entity, target)])) })}
          >
            <Plus /> Add missing rows ({missing.length})
          </Button>
        )}
        <AddValue label="Add row" onAdd={(key) => setRows({ ...table, [key]: table[key] ?? newRow(entity, target, values) })} />
        <AddValue label="Add value" onAdd={(value) => setAdded([...added, value])} />
      </div>
    </>
  )
}

function PerCategoryEditor({ name, entity, dependency, onChange }: EditorProps<PerCategory>) {
  const forget = useForget()
  const { parent, target, distributions } = dependency
  const missing = columnValues(entity, parent).filter((value) => !distributions[value])
  const set = (category: string, distribution: DistributionSpec) =>
    onChange({ ...dependency, distributions: { ...distributions, [category]: distribution } })
  const filled = (values: string[], column: string) =>
    Object.fromEntries(values.map((value) => [value, distributions[value] ?? categoryDistribution(entity, column)]))

  return (
    <>
      <div className="flex flex-wrap items-end gap-4">
        <ChoiceField
          label="Depending on"
          name={`${name} parent column`}
          value={parent}
          options={including(categoryColumns(entity), parent)}
          onValue={(next) => {
            forget(`${name} `)
            onChange({ ...dependency, parent: next, distributions: filled(columnValues(entity, next), target) })
          }}
        />
        <ChoiceField
          label="Sets column"
          name={`${name} target column`}
          value={target}
          options={including(numericColumns(entity), target)}
          onValue={(next) => {
            forget(`${name} `)
            const distribution = categoryDistribution(entity, next)
            const all = Object.keys(distributions).map((value) => [value, distribution])
            onChange({ ...dependency, target: next, distributions: Object.fromEntries(all) })
          }}
        />
      </div>
      {Object.entries(distributions).map(([category, distribution]) => (
        <div key={category} role="group" aria-label={`${name} ${category}`} className="space-y-2 border-t pt-2">
          <div className="flex items-center gap-2">
            <span className="font-mono font-medium">{category}</span>
            <Choice
              name={`${name} ${category} distribution`}
              value={distribution.kind}
              options={distributionKinds}
              onValue={(kind) => {
                forget(`${name} ${category} `)
                set(category, newDistribution(kind as DistributionSpec["kind"], entity.fields[target]))
              }}
            />
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              aria-label={`Remove ${name} category ${category}`}
              onClick={() => {
                forget(`${name} ${category} `)
                onChange({ ...dependency, distributions: without(distributions, category) })
              }}
            >
              <Trash2 />
            </Button>
          </div>
          <DistributionValues name={`${name} ${category}`} spec={distribution} onChange={(next) => set(category, next)} />
        </div>
      ))}
      <div className="flex flex-wrap items-center gap-2">
        {missing.map((category) => (
          <Button key={category} type="button" variant="outline" size="sm" onClick={() => set(category, categoryDistribution(entity, target))}>
            <Plus /> Add {category}
          </Button>
        ))}
        <AddValue label="Add category" onAdd={(category) => set(category, distributions[category] ?? categoryDistribution(entity, target))} />
      </div>
    </>
  )
}

export function RelationshipEditor({ dependency, onChange, ...props }: EditorProps<DependencySpec>) {
  return (
    <div role="group" aria-label={props.name} className="space-y-3 text-[13px]">
      {dependency.type === "gaussian_copula" ? (
        <CopulaEditor {...props} dependency={dependency} onChange={onChange} />
      ) : dependency.type === "cpt" ? (
        <CptEditor {...props} dependency={dependency} onChange={onChange} />
      ) : (
        <PerCategoryEditor {...props} dependency={dependency} onChange={onChange} />
      )}
    </div>
  )
}
