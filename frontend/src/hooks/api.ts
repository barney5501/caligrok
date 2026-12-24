/**
 * Server state for the pages. Nothing is persisted: records and source data live in
 * memory only and are dropped as soon as no component uses them (gcTime: 0).
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { evaluateModel, type EvaluateInput } from "@/api/evaluation"
import { generateRecords, getRecord, type GenerateInput, type RecordParams } from "@/api/generation"
import { createModel, fillDatabase, getDatabaseStatus, listTables, previewFill, type DatabaseUrl } from "@/api/database"
import { getHealth } from "@/api/health"
import type { CreateModelRequest, EntitySpec, FillRequest } from "@/api/types"
import { bootstrapDemo, getModel, listModels, saveModel } from "@/api/models"

/** How often to ask again, so that edits to model files show up without a reload. */
const POLL_MS = 2_000

export const queryKeys = {
  health: ["health"] as const,
  models: ["models"] as const,
  model: (modelId: string | undefined, revision?: number) => ["models", modelId, revision ?? "latest"] as const,
  record: (params: Partial<RecordParams>) => ["record", params] as const,
}

export function useHealth() {
  return useQuery({
    queryKey: queryKeys.health,
    queryFn: ({ signal }) => getHealth({ signal }),
    refetchInterval: POLL_MS,
    retry: false,
  })
}

export function useModels() {
  return useQuery({
    queryKey: queryKeys.models,
    queryFn: ({ signal }) => listModels({ signal }),
    refetchInterval: POLL_MS,
  })
}

/** Does nothing until `modelId` is set. */
export function useModel(modelId: string | undefined, revision?: number) {
  return useQuery({
    queryKey: queryKeys.model(modelId, revision),
    queryFn: ({ signal }) => getModel(modelId!, revision, { signal }),
    enabled: Boolean(modelId),
    refetchInterval: POLL_MS,
  })
}

/**
 * Save one entity to its model file. The callbacks run even if the form that started it
 * is gone by then.
 */
export function useSaveEntity(callbacks: { onSaved: () => void; onRefused: (error: Error) => void }) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ modelId, digest, entity, spec }: { modelId: string; digest: string; entity: string; spec: EntitySpec }) =>
      saveModel(modelId, { model_digest: digest, entities: { [entity]: spec } }),
    gcTime: 0,
    onSuccess: async (saved, { modelId }) => {
      const queryKey = queryKeys.model(modelId)
      // A poll already on its way may still bring what the file said before.
      await queryClient.cancelQueries({ queryKey })
      queryClient.setQueryData(queryKey, saved)
      callbacks.onSaved()
    },
    onError: (error, { modelId }) => {
      callbacks.onRefused(error)
      return queryClient.invalidateQueries({ queryKey: queryKeys.model(modelId) })
    },
  })
}

/** Does nothing until `params` is set. */
export function useRecord(params: RecordParams | undefined) {
  return useQuery({
    queryKey: queryKeys.record(params ?? {}),
    queryFn: ({ signal }) => getRecord(params!, { signal }),
    enabled: Boolean(params),
    gcTime: 0,
  })
}

export function useGenerate() {
  return useMutation({
    mutationFn: ({ modelId, signal, ...input }: GenerateInput & { modelId: string; signal?: AbortSignal }) =>
      generateRecords(modelId, input, { signal }),
    gcTime: 0,
  })
}

export function useEvaluate() {
  return useMutation({
    mutationFn: ({ modelId, signal, ...input }: EvaluateInput & { modelId: string; signal?: AbortSignal }) =>
      evaluateModel(modelId, input, { signal }),
    gcTime: 0,
  })
}

export function useDatabaseStatus() {
  return useQuery({
    queryKey: ["database"],
    queryFn: ({ signal }) => getDatabaseStatus({ signal }),
  })
}

// Mutations, not queries: a URL with a password must not become part of a cache key.
export function useListTables() {
  return useMutation({ mutationFn: (url: DatabaseUrl) => listTables(url), gcTime: 0 })
}

export function useCreateModel() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateModelRequest) => createModel(body),
    gcTime: 0,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.models }),
  })
}

export function usePreviewFill() {
  return useMutation({ mutationFn: (url: DatabaseUrl) => previewFill(url), gcTime: 0 })
}

export function useFill() {
  return useMutation({ mutationFn: (body: FillRequest) => fillDatabase(body), gcTime: 0 })
}

export function useLoadDemo() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => bootstrapDemo(),
    gcTime: 0,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.models }),
  })
}
