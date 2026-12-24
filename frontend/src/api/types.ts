/** Short names for the generated schema types. */
import type { components } from "./generated/schema"

type Schemas = components["schemas"]

export type Health = Schemas["Health"]
export type ModelSummary = Schemas["ModelSummary"]
export type ModelList = Schemas["ModelList"]
export type ModelWithAudit = Schemas["ModelWithAudit"]
export type PortableModel = Schemas["PortableModel-Output"]
export type EntitySpec = Schemas["EntitySpec-Output"]
export type FieldSpec = Schemas["FieldSpec-Output"]
export type DistributionSpec = Schemas["DistributionSpec"]
export type DependencySpec =
  | Schemas["GaussianCopulaDependency"]
  | Schemas["CPTDependency"]
  | Schemas["ConditionalDistributionDependency"]
export type Audit = Schemas["Audit"]
export type SaveModelRequest = Schemas["SaveModelRequest"]
export type DemoBootstrap = Schemas["DemoBootstrap"]
export type GenerateRequest = Schemas["GenerateRequest"]
export type GenerationResult = Schemas["GenerationResult"]
export type RecordResult = Schemas["RecordResult"]
export type EvaluateRequest = Schemas["EvaluateRequest"]
export type EvaluationReport = Schemas["EvaluationReport"]
export type ModelFormat = "toml" | "json"
export type DatabaseStatus = Schemas["DatabaseStatus"]
export type DatabaseTables = Schemas["DatabaseTables"]
export type DatabaseTable = Schemas["DatabaseTable"]
export type CreateModelRequest = Schemas["CreateModelRequest"]
export type CreatedModel = Schemas["CreatedModel"]
export type FillPreview = Schemas["FillPreview"]
export type FillRequest = Schemas["FillRequest"]
export type Filled = Schemas["Filled"]
