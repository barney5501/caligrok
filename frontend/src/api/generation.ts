import { api, type RequestOptions } from "./client"
import type { GenerateRequest, GenerationResult, RecordResult } from "./types"

/** Large datasets take longer than an ordinary request. */
const GENERATE_TIMEOUT_MS = 120_000

/** Every field has a backend default, so callers send only what they change. */
export type GenerateInput = Partial<GenerateRequest>

export const generateRecords = (modelId: string, input: GenerateInput = {}, options?: RequestOptions) =>
  api.post<GenerationResult>(`/api/v1/models/${encodeURIComponent(modelId)}/generate`, input, {
    timeoutMs: GENERATE_TIMEOUT_MS,
    ...options,
  })

export interface RecordParams {
  modelId: string
  entity: string
  recordId: number
  seed?: number
  revision?: number
}

export const getRecord = ({ modelId, entity, recordId, seed, revision }: RecordParams, options?: RequestOptions) =>
  api.get<RecordResult>(
    `/api/v1/models/${encodeURIComponent(modelId)}/entities/${encodeURIComponent(entity)}/record/${recordId}`,
    { ...options, query: { seed, revision } },
  )
