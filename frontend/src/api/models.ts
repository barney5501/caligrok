import { api, type RequestOptions } from "./client"
import type { DemoBootstrap, ModelFormat, ModelList, ModelWithAudit, SaveModelRequest } from "./types"

const modelPath = (modelId: string) => `/api/v1/models/${encodeURIComponent(modelId)}`

export const listModels = (options?: RequestOptions) => api.get<ModelList>("/api/v1/models", options)

export const getModel = (modelId: string, revision?: number, options?: RequestOptions) =>
  api.get<ModelWithAudit>(modelPath(modelId), { ...options, query: { revision } })

export const saveModel = (modelId: string, body: SaveModelRequest, options?: RequestOptions) =>
  api.put<ModelWithAudit>(modelPath(modelId), body, options)

export const exportModel = (modelId: string, format: ModelFormat = "toml", revision?: number, options?: RequestOptions) =>
  api.text(`${modelPath(modelId)}/export`, { ...options, query: { format, revision } })

export const bootstrapDemo = (options?: RequestOptions) =>
  api.post<DemoBootstrap>("/api/v1/demo/bootstrap", undefined, options)
