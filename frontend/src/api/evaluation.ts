import { api, type RequestOptions } from "./client"
import type { EvaluateRequest, EvaluationReport } from "./types"

export type EvaluateInput = Partial<EvaluateRequest>

export const evaluateModel = (modelId: string, input: EvaluateInput = {}, options?: RequestOptions) =>
  api.post<EvaluationReport>(`/api/v1/models/${encodeURIComponent(modelId)}/evaluate`, input, {
    timeoutMs: 120_000,
    ...options,
  })
