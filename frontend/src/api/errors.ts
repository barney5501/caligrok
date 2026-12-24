/** Every failed API call throws an ApiError, whatever went wrong. */
export type ApiErrorKind =
  | "http" // the backend answered with an error status
  | "network" // the backend could not be reached
  | "timeout"
  | "aborted" // cancelled by the caller
  | "parse" // the response was not what it claimed to be

export class ApiError extends Error {
  override readonly name = "ApiError"
  readonly kind: ApiErrorKind
  readonly status?: number
  /** The backend's `detail` field, when there is one. */
  readonly detail?: unknown

  constructor(kind: ApiErrorKind, message: string, options: { status?: number; detail?: unknown; cause?: unknown } = {}) {
    super(message, { cause: options.cause })
    this.kind = kind
    this.status = options.status
    this.detail = options.detail
  }
}

export const isApiError = (error: unknown): error is ApiError => error instanceof ApiError

/** Turn the backend's `detail` (string, sanitizer rejection or validation list) into one line. */
export function describeDetail(detail: unknown): string | undefined {
  if (typeof detail === "string") return detail
  if (Array.isArray(detail)) {
    return detail
      .map((issue: { loc?: unknown[]; msg?: string }) => `${(issue.loc ?? []).join(".")}: ${issue.msg ?? "invalid"}`)
      .join("; ")
  }
  if (detail && typeof detail === "object" && "message" in detail) return String(detail.message)
  return undefined
}
