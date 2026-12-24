"""Response contracts of the REST API.

These describe what the routes already return, so that the OpenAPI schema (and the
TypeScript types generated from it) is precise. Field order matches the JSON output.
Free-form parts (generated records, fit summaries, metric details) stay dictionaries.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from caligo.core.schema import EntitySpec, PortableModel

Record = dict[str, Any]
Dataset = dict[str, list[Record]]


# --- errors -----------------------------------------------------------------

class AuditFinding(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str


class Audit(BaseModel):
    passed: bool
    blocker_count: int
    warning_count: int
    findings: list[AuditFinding]
    digest: str


class SanitizerRejection(BaseModel):
    message: str
    audit: Audit


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ApiError(BaseModel):
    detail: str | SanitizerRejection | list[ValidationIssue]


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ApiError, "description": "Rejected by the Model Sanitizer"},
    404: {"model": ApiError, "description": "Model, revision or entity not found"},
    422: {"model": ApiError, "description": "Invalid request or unsatisfiable conditions"},
}

SAVE_RESPONSES: dict[int | str, dict[str, Any]] = {
    403: {"model": ApiError, "description": "Not a project server, or another site's page"},
    409: {"model": ApiError, "description": "The file changed since it was loaded"},
}


# --- health and models ------------------------------------------------------

class Health(BaseModel):
    status: str
    service: str
    version: str
    offline: bool


class ModelSummary(BaseModel):
    model_id: str
    description: str
    latest_revision: int
    revision_count: int
    model_digest: str
    mode: Literal["design", "learn", "hybrid"]
    privacy_profile: str | None
    entities: list[str]
    created_at: str


class ModelList(BaseModel):
    models: list[ModelSummary]
    errors: list[str]  # model files that could not be loaded


class ModelWithAudit(BaseModel):
    model: PortableModel
    audit: Audit
    editable: bool = False  # saved back to a model file with PUT


class ModelRevisions(BaseModel):
    model_id: str
    revisions: list[int]


class ModelDeleted(BaseModel):
    deleted: bool
    model_id: str


class ModelValidation(BaseModel):
    model_id: str
    revision: int
    audit: Audit


class DemoBootstrap(BaseModel):
    model: PortableModel
    sample_source_counts: dict[str, int]
    sample_source_data: Dataset


# --- the database screen ----------------------------------------------------

class DatabaseStatus(BaseModel):
    driver: bool  # the `postgres` extra is installed
    install: str  # how to install it
    env_url: bool  # the server has a DATABASE_URL; the URL itself is never sent


class DatabaseColumn(BaseModel):
    name: str
    type: str
    required: bool


class DatabaseTable(BaseModel):
    name: str
    columns: list[DatabaseColumn]
    references: list[str]  # tables that choosing this one brings in
    defined_in: str | None  # another model file that already defines it


class DatabaseTables(BaseModel):
    database: str
    server: str  # host and port
    db_schema: str
    file: str  # the model file that would be written
    file_exists: bool
    tables: list[DatabaseTable]
    left_out: list[str]  # tables that cannot be chosen, and why


class CreatedModel(BaseModel):
    file: str
    db_schema: str
    added: list[str]  # brought in because a chosen table references them
    tables: dict[str, list[str]]  # table -> fields written
    guessed: list[str]
    left_out: list[str]
    warnings: list[str]


class FillTable(BaseModel):
    name: str
    rows: int  # in the table now
    insert: int


class FillPreview(BaseModel):
    database: str
    server: str
    models: str  # send it back to fill exactly what was shown
    tables: list[FillTable]  # parents first
    add_problem: str | None  # why rows cannot be added to the ones there


class Filled(BaseModel):
    inserted: dict[str, int]


# --- generation -------------------------------------------------------------

class GenerationResult(BaseModel):
    model_id: str
    revision: int
    model_digest: str
    seed: int
    engine_version: str
    counts: dict[str, int]
    generation_time_ms: float
    throughput_rps: float
    data: Dataset


class EntitySample(BaseModel):
    model_id: str
    revision: int
    entity: str
    seed: int
    count: int
    records: list[Record]


class RecordResult(BaseModel):
    model_id: str
    revision: int
    model_digest: str
    entity: str
    record_id: int
    seed: int
    record: Record


# --- /entities mock API -----------------------------------------------------

class EntityItem(BaseModel):
    id: str
    model_id: str
    entity: str
    revision: int
    mode: Literal["design", "learn", "hybrid"]


class EntityList(BaseModel):
    entities: list[EntityItem]


class EntityGeneration(BaseModel):
    entity_id: str
    revision: int
    seed: int
    size: int
    conditions: dict[str, str]
    records: list[Record]


class EntityRecord(BaseModel):
    entity_id: str
    record_id: int
    seed: int
    record: Record


class EntityConfig(BaseModel):
    entity_id: str
    model_id: str
    revision: int
    model_digest: str
    config: EntitySpec


# --- evaluation -------------------------------------------------------------

class EvaluationCard(BaseModel):
    metric: str
    category: Literal["statistical", "privacy", "correctness"]
    value: float | None
    threshold: str
    status: Literal["PASS", "FAIL", "NOT_TESTED"]
    formula: str
    interpretation: str
    limitations: str
    details: dict[str, Any]


class EvaluationSummary(BaseModel):
    passed: int
    failed: int
    not_tested: int
    overall_status: Literal["PASS", "FAIL"]
    generation_time_ms: float | None
    throughput_rps: float | None


class EvaluationReport(BaseModel):
    model_id: str
    revision: int
    model_digest: str
    seed: int
    mode: Literal["source_vs_synthetic", "model_only_offline"]
    summary: EvaluationSummary
    cards: list[EvaluationCard]
