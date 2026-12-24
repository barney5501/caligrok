import type { ReactNode } from "react"
import type { DependencySpec } from "@/api/types"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { describeDistribution, percent, shares } from "@/lib/describe"

type Of<Type extends DependencySpec["type"]> = Extract<DependencySpec, { type: Type }>

/** Stronger color for a larger value. Capped so that the number stays readable in both themes. */
const shade = (value: number) =>
  `color-mix(in srgb, var(${value < 0 ? "--chart-2" : "--chart-1"}) ${Math.round(Math.min(Math.abs(value), 1) * 45)}%, transparent)`

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <article aria-label={title} className="rounded-lg border bg-card p-3">
      <h3 className="font-mono text-[13px] font-semibold">{title}</h3>
      <div className="mt-2 flex flex-wrap items-start gap-4 text-[13px]">{children}</div>
    </article>
  )
}

function Grid({ caption, headers, rows }: { caption?: string; headers: string[]; rows: ReactNode }) {
  return (
    <div className="max-w-full">
      {caption && <p className="mb-1 text-muted-foreground">{caption}</p>}
      <Table className="w-auto font-mono">
        <TableHeader>
          <TableRow>
            {headers.map((header, index) => <TableHead key={index} className="h-8 px-3">{header}</TableHead>)}
          </TableRow>
        </TableHeader>
        <TableBody>{rows}</TableBody>
      </Table>
    </div>
  )
}

const RowName = ({ children }: { children: ReactNode }) => (
  <th scope="row" className="px-3 py-1.5 text-left font-medium whitespace-nowrap">{children}</th>
)

function Correlation({ dependency }: { dependency: Of<"gaussian_copula"> }) {
  const { fields, correlation_matrix, condition_field, per_category_correlations } = dependency
  const categories = condition_field ? Object.entries(per_category_correlations ?? {}) : []
  const grids: [string | undefined, number[][]][] = categories.length
    ? [
        ...categories.map(([category, matrix]): [string, number[][]] => [`${condition_field} = ${category}`, matrix]),
        [`any other ${condition_field}`, correlation_matrix],
      ]
    : [[undefined, correlation_matrix]]
  return (
    <Block title={`Correlation of ${fields.join(", ")}`}>
      {grids.map(([caption, matrix]) => (
        <Grid
          key={caption ?? ""}
          caption={caption}
          headers={["", ...fields]}
          rows={matrix.map((row, i) => (
            <TableRow key={fields[i]}>
              <RowName>{fields[i]}</RowName>
              {row.map((value, j) => (
                <TableCell key={fields[j]} className="px-3 text-center" style={{ backgroundColor: shade(value) }}>
                  {value.toFixed(2)}
                </TableCell>
              ))}
            </TableRow>
          ))}
        />
      ))}
    </Block>
  )
}

function ProbabilityTable({ dependency }: { dependency: Of<"cpt"> }) {
  const { parents, target, table } = dependency
  const values = [...new Set(Object.values(table).flatMap((weights) => Object.keys(weights)))]
  return (
    <Block title={`${parents.join(", ")} → ${target}`}>
      <Grid
        headers={[...parents, ...values]}
        rows={Object.entries(table).map(([key, weights]) => {
          const row = shares(values.map((value) => weights[value] ?? 0))
          const known = row.some((share) => share > 0)
          return (
            <TableRow key={key}>
              {(parents.length > 1 ? key.split("|") : [key]).map((part, index) => <RowName key={index}>{part}</RowName>)}
              {row.map((share, index) => (
                <TableCell key={values[index]} className="px-3 text-right" style={{ backgroundColor: shade(share) }}>
                  {known ? percent(share) : "—"}
                </TableCell>
              ))}
            </TableRow>
          )
        })}
      />
    </Block>
  )
}

function PerCategory({ dependency }: { dependency: Of<"conditional_distribution"> }) {
  const { parent, target, distributions } = dependency
  return (
    <Block title={`${parent} → ${target}`}>
      <Grid
        headers={[parent, target]}
        rows={Object.entries(distributions).map(([category, distribution]) => (
          <TableRow key={category}>
            <RowName>{category}</RowName>
            <TableCell className="px-3 whitespace-normal">{describeDistribution(distribution)}</TableCell>
          </TableRow>
        ))}
      />
    </Block>
  )
}

export function Relationship({ dependency }: { dependency: DependencySpec }) {
  if (dependency.type === "gaussian_copula") return <Correlation dependency={dependency} />
  if (dependency.type === "cpt") return <ProbabilityTable dependency={dependency} />
  return <PerCategory dependency={dependency} />
}
