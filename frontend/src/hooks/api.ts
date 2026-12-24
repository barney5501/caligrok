/**
 * Server state for the pages. Nothing is persisted: records and source data live in
 * memory only and are dropped as soon as no component uses them (gcTime: 0).
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { evaluateModel, type EvaluateInput } from "@/api/evaluation"
import { generateRecords, getRecord, type GenerateInput, type RecordParams } from "@/api/generation"
import { getHealth } from "@/api/health"
import { bootstrapDemo, getModel, listModels } from "@/api/models"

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
    refetchInterval: 10_000,
    retry: false,
  })
}

export function useModels() {
  return useQuery({
    queryKey: queryKeys.models,
    queryFn: ({ signal }) => listModels({ signal }),
    select: (data) => data.models,
  })
}

/** Does nothing until `modelId` is set. */
export function useModel(modelId: string | undefined, revision?: number) {
  return useQuery({
    queryKey: queryKeys.model(modelId, revision),
    queryFn: ({ signal }) => getModel(modelId!, revision, { signal }),
    enabled: Boolean(modelId),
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

export function useLoadDemo() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => bootstrapDemo(),
    gcTime: 0,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.models }),
  })
}
