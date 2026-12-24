"""FastAPI routes for Caligo: /api/v1/* management/generation/evaluation + PDF /entities/* Mock API."""

from __future__ import annotations

from typing import Any, Literal
from urllib.parse import urlsplit

from caligo.core.serialization import ModelFormat, dumps_model, loads_model_dict
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from caligo.version import __version__
from caligo.analyzer.io import parse_csv_text, parse_json_payload
from caligo.analyzer.learner import learn_portable_model
from caligo.api import responses as out
from caligo.core.schema import EntitySpec, GenerationPolicy, PortableModel, PrivacyPolicy
from caligo.evaluation.evaluator import evaluate_model_and_data
from caligo.examples.demo_data import build_demo_model, build_demo_source_dataset
from caligo.generator.engine import (
    UnsatisfiableConditionError,
    generate_dataset,
    generate_record,
)
from caligo.privacy.engine import audit_portable_model
from caligo.storage.project import ProjectRegistry, SaveError
from caligo.storage.registry import ModelRegistry

api_router = APIRouter(prefix="/api/v1", tags=["caligo-v1"], responses=out.ERROR_RESPONSES)
entities_router = APIRouter(tags=["entities-mock-api"], responses=out.ERROR_RESPONSES)


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


class DesignModelRequest(BaseModel):
    model: PortableModel | None = None
    toml_text: str | None = None
    json_text: str | None = None


class LearnModelRequest(BaseModel):
    model_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_\-]+$")
    description: str = ""
    entity_name: str = "records"
    format: Literal["json", "csv"] = "json"
    data: Any = None
    csv_text: str | None = None
    privacy_profile: Literal["fidelity", "balanced", "privacy"] = "balanced"
    privacy_policy: PrivacyPolicy | None = None


class ImportModelRequest(BaseModel):
    content: str


class SaveModelRequest(BaseModel):
    model_digest: str  # of the model as it was loaded
    entities: dict[str, EntitySpec]  # only those listed are replaced


def require_own_page(request: Request) -> None:
    """Refuse a write that a page of another site makes this browser send.

    The host check is what stops a site whose name was re-pointed at this machine: the
    browser then treats it as the same origin.
    """
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if (
        urlsplit(f"//{host}").hostname not in ("127.0.0.1", "localhost", "::1")
        or (origin is not None and urlsplit(origin).netloc != host)
        or request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none")
    ):
        raise HTTPException(status_code=403, detail="Only this server's own page can do this")


class GenerateRequest(BaseModel):
    seed: int = Field(default=42, ge=0)
    counts: dict[str, int] = Field(default_factory=dict)
    conditions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    entities: list[str] | None = None
    revision: int | None = None
    max_rejection_attempts: int = Field(default=500, ge=10, le=20_000)


class EvaluateRequest(BaseModel):
    seed: int = Field(default=42, ge=0)
    sample_size: int | None = Field(default=None, ge=10, le=100_000)
    revision: int | None = None
    source_data: dict[str, list[dict[str, Any]]] | None = None
    holdout_data: dict[str, list[dict[str, Any]]] | None = None
    synthetic_data: dict[str, list[dict[str, Any]]] | None = None


@api_router.get("/health", response_model=out.Health)
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "caligo", "version": __version__, "offline": True}


@api_router.get("/models", response_model=out.ModelList)
def list_models(request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    return {"models": reg.list_models(), "errors": reg.load_errors()}


@api_router.post("/models/design", status_code=201, response_model=out.ModelWithAudit)
def design_model(body: DesignModelRequest, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        if body.model is not None:
            model = body.model
        elif body.toml_text:
            model = PortableModel.model_validate(loads_model_dict(body.toml_text))
        elif body.json_text:
            model = PortableModel.model_validate(loads_model_dict(body.json_text))
        else:
            raise ValueError("Provide one of 'model', 'toml_text', or 'json_text'")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    model.model_digest = model.compute_digest()
    audit = audit_portable_model(model)
    if not audit["passed"]:
        raise HTTPException(status_code=400, detail={"message": "Model sanitizer rejected model", "audit": audit})

    saved = reg.save(model)
    return {"model": saved.model_dump(mode="json"), "audit": audit}


@api_router.post(
    "/models/preview",
    response_class=PlainTextResponse,
    responses={200: {"content": {"application/toml": {"schema": {"type": "string"}}}}},
)
def preview_model(body: DesignModelRequest) -> PlainTextResponse:
    """Validate a designed model and return its portable TOML without saving it."""
    try:
        if body.model is not None:
            model = body.model
        elif body.toml_text:
            model = PortableModel.model_validate(loads_model_dict(body.toml_text))
        elif body.json_text:
            model = PortableModel.model_validate(loads_model_dict(body.json_text))
        else:
            raise ValueError("Provide one of 'model', 'toml_text', or 'json_text'")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    model.model_digest = model.compute_digest()
    return PlainTextResponse(content=dumps_model(model, "toml"), media_type="application/toml")


@api_router.post("/models/learn", status_code=201, response_model=out.ModelWithAudit)
def learn_model(body: LearnModelRequest, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        if body.format == "csv":
            if not body.csv_text:
                raise ValueError("csv_text is required when format='csv'")
            rows = parse_csv_text(body.csv_text)
            datasets = {body.entity_name: rows}
        else:
            if body.data is None:
                raise ValueError("data is required when format='json'")
            datasets = parse_json_payload(body.data, default_entity=body.entity_name)

        policy = body.privacy_policy or PrivacyPolicy.from_profile(body.privacy_profile)
        learned = learn_portable_model(
            datasets=datasets,
            model_id=body.model_id,
            description=body.description,
            policy=policy,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    audit = audit_portable_model(learned)
    saved = reg.save(learned)
    return {"model": saved.model_dump(mode="json"), "audit": audit}


@api_router.post("/models/import", status_code=201, response_model=out.ModelWithAudit)
def import_model(body: ImportModelRequest, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        saved = reg.import_text(body.content)
    except SaveError:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    audit = audit_portable_model(saved)
    return {"model": saved.model_dump(mode="json"), "audit": audit}


@api_router.get("/models/{model_id}", response_model=out.ModelWithAudit)
def get_model(model_id: str, request: Request, revision: int | None = None) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        model = reg.get(model_id, revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "model": model.model_dump(mode="json"),
        "audit": audit_portable_model(model),
        "editable": isinstance(reg, ProjectRegistry),
    }


@api_router.put(
    "/models/{model_id}",
    response_model=out.ModelWithAudit,
    responses=out.SAVE_RESPONSES,
    dependencies=[Depends(require_own_page)],
)
def save_model(model_id: str, body: SaveModelRequest, request: Request) -> dict[str, Any]:
    """Save edited entities back to the project's model file (`caligo serve` only)."""
    reg = get_registry(request)
    if not isinstance(reg, ProjectRegistry):
        raise HTTPException(status_code=403, detail="Only `caligo serve` saves to model files")
    try:
        model = reg.update(model_id, body.model_digest, body.entities)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"model": model.model_dump(mode="json"), "audit": audit_portable_model(model), "editable": True}


@api_router.get("/models/{model_id}/revisions", response_model=out.ModelRevisions)
def list_revisions(model_id: str, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    revs = reg.list_revisions(model_id)
    if not revs:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    return {"model_id": model_id, "revisions": revs}


@api_router.delete("/models/{model_id}", response_model=out.ModelDeleted)
def delete_model(model_id: str, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    if not reg.delete(model_id):
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    return {"deleted": True, "model_id": model_id}


@api_router.get(
    "/models/{model_id}/export",
    response_class=PlainTextResponse,
    responses={200: {"content": {
        "application/toml": {"schema": {"type": "string"}},
        "application/json": {"schema": {"type": "string"}},
    }}},
)
def export_model(
    model_id: str,
    request: Request,
    format: ModelFormat = "toml",
    revision: int | None = None,
) -> PlainTextResponse:
    reg = get_registry(request)
    try:
        model = reg.get(model_id, revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    audit = audit_portable_model(model)
    if not audit["passed"]:
        raise HTTPException(status_code=400, detail={"message": "Export blocked by Model Sanitizer", "audit": audit})

    text = reg.export_text(model_id, fmt=format, revision=revision)
    media = "application/toml" if format == "toml" else "application/json"
    return PlainTextResponse(content=text, media_type=media)


@api_router.post("/models/{model_id}/validate", response_model=out.ModelValidation)
def validate_model(model_id: str, request: Request, revision: int | None = None) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        model = reg.get(model_id, revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"model_id": model_id, "revision": model.revision, "audit": audit_portable_model(model)}


@api_router.post("/models/{model_id}/generate", response_model=out.GenerationResult)
def generate_batch(model_id: str, body: GenerateRequest, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        model = reg.get(model_id, body.revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    policy = GenerationPolicy(
        seed=body.seed,
        counts=body.counts,
        conditions=body.conditions,
        max_rejection_attempts=body.max_rejection_attempts,
    )
    try:
        return generate_dataset(model, policy=policy, entity_filter=body.entities)
    except UnsatisfiableConditionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@api_router.get("/models/{model_id}/entities/{entity}/sample", response_model=out.EntitySample)
def sample_entity(
    model_id: str,
    entity: str,
    request: Request,
    count: int = Query(default=10, ge=1, le=50_000),
    seed: int = Query(default=42, ge=0),
    revision: int | None = None,
) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        model = reg.get(model_id, revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if entity not in model.entities:
        raise HTTPException(status_code=404, detail=f"Entity '{entity}' not found in model '{model_id}'")

    reserved = {"count", "seed", "revision"}
    conds = {k: v for k, v in request.query_params.items() if k not in reserved}
    policy = GenerationPolicy(
        seed=seed,
        counts={entity: count},
        conditions={entity: conds} if conds else {},
    )
    try:
        res = generate_dataset(model, policy=policy, entity_filter=[entity])
    except UnsatisfiableConditionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "model_id": model.model_id,
        "revision": model.revision,
        "entity": entity,
        "seed": seed,
        "count": len(res["data"][entity]),
        "records": res["data"][entity],
    }


@api_router.get("/models/{model_id}/entities/{entity}/record/{record_id}", response_model=out.RecordResult)
def get_stateless_record(
    model_id: str,
    entity: str,
    record_id: int,
    request: Request,
    seed: int = Query(default=42, ge=0),
    revision: int | None = None,
) -> dict[str, Any]:
    """Stateless deterministic single-record generation by record ID and seed."""
    reg = get_registry(request)
    try:
        model = reg.get(model_id, revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if entity not in model.entities:
        raise HTTPException(status_code=404, detail=f"Entity '{entity}' not found in model '{model_id}'")
    try:
        rec = generate_record(model, entity, record_id=record_id, seed=seed)
    except (ValueError, UnsatisfiableConditionError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "model_id": model.model_id,
        "revision": model.revision,
        "model_digest": model.model_digest,
        "entity": entity,
        "record_id": record_id,
        "seed": seed,
        "record": rec,
    }


@api_router.post("/models/{model_id}/evaluate", response_model=out.EvaluationReport)
def evaluate_endpoint(model_id: str, body: EvaluateRequest, request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    try:
        model = reg.get(model_id, body.revision)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return evaluate_model_and_data(
        model=model,
        synthetic_data=body.synthetic_data,
        source_data=body.source_data,
        holdout_data=body.holdout_data,
        seed=body.seed,
        sample_size=body.sample_size,
    )


@api_router.post("/demo/bootstrap", response_model=out.DemoBootstrap)
def bootstrap_demo(request: Request) -> dict[str, Any]:
    """Load the built-in employee_management demo model and return a sample source dataset."""
    reg = get_registry(request)
    if not reg.list_revisions("employee_management"):
        saved = reg.save(build_demo_model("employee_management"))
    else:
        saved = reg.get("employee_management")
    source_sample = build_demo_source_dataset(n_employees=150, seed=1234)
    return {
        "model": saved.model_dump(mode="json"),
        "sample_source_counts": {k: len(v) for k, v in source_sample.items()},
        "sample_source_data": source_sample,
    }


# ---------------------------------------------------------------------------
# Developer-friendly /entities/* Mock API directly matching the 10.12 PDF spec
# ---------------------------------------------------------------------------

def _resolve_entity_ref(reg: ModelRegistry, entity_ref: str) -> tuple[PortableModel, str]:
    if ":" in entity_ref:
        model_id, ent_name = entity_ref.split(":", 1)
        try:
            model = reg.get(model_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if ent_name not in model.entities:
            raise HTTPException(status_code=404, detail=f"Entity '{ent_name}' not found in '{model_id}'")
        return model, ent_name

    # Unqualified entity name lookup across models
    matches: list[tuple[PortableModel, str]] = []
    for summary in reg.list_models():
        if entity_ref in summary["entities"]:
            matches.append((reg.get(summary["model_id"]), entity_ref))
    if not matches:
        raise HTTPException(status_code=404, detail=f"Entity '{entity_ref}' not found{reg.problem_summary()}")
    if len(matches) > 1 and reg.unique_entity_names:
        choices = ", ".join(f"'{model.model_id}:{entity_ref}'" for model, _ in matches)
        raise HTTPException(
            status_code=422, detail=f"Entity '{entity_ref}' is in more than one file. Use one of: {choices}"
        )
    return matches[0]


@entities_router.get("/entities", response_model=out.EntityList)
def list_entities(request: Request) -> dict[str, Any]:
    reg = get_registry(request)
    items = []
    for m in reg.list_models():
        for ent in m["entities"]:
            items.append({
                "id": f"{m['model_id']}:{ent}",
                "model_id": m["model_id"],
                "entity": ent,
                "revision": m["latest_revision"],
                "mode": m["mode"],
            })
    return {"entities": items}


@entities_router.get("/entities/{entity_ref}/generate", response_model=out.EntityGeneration)
def generate_entity_mock(
    entity_ref: str,
    request: Request,
    size: int = Query(default=20, ge=1, le=50_000),
    seed: int = Query(default=42, ge=0),
) -> dict[str, Any]:
    """PDF Mock API: GET /entities/{id}/generate?size=100&seed=2260&age_gt=40"""
    reg = get_registry(request)
    model, ent_name = _resolve_entity_ref(reg, entity_ref)
    conds = {k: v for k, v in request.query_params.items() if k not in {"size", "seed"}}
    policy = GenerationPolicy(
        seed=seed,
        counts={ent_name: size},
        conditions={ent_name: conds} if conds else {},
    )
    try:
        res = generate_dataset(model, policy=policy, entity_filter=[ent_name])
    except UnsatisfiableConditionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "entity_id": f"{model.model_id}:{ent_name}",
        "revision": model.revision,
        "seed": seed,
        "size": len(res["data"][ent_name]),
        "conditions": conds,
        "records": res["data"][ent_name],
    }


@entities_router.get("/entities/{entity_ref}/record/{record_id}", response_model=out.EntityRecord)
def generate_entity_record_mock(
    entity_ref: str,
    record_id: int,
    request: Request,
    seed: int = Query(default=42, ge=0),
) -> dict[str, Any]:
    reg = get_registry(request)
    model, ent_name = _resolve_entity_ref(reg, entity_ref)
    try:
        rec = generate_record(model, ent_name, record_id=record_id, seed=seed)
    except (ValueError, UnsatisfiableConditionError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "entity_id": f"{model.model_id}:{ent_name}",
        "record_id": record_id,
        "seed": seed,
        "record": rec,
    }


@entities_router.get("/entities/{entity_ref}/config", response_model=out.EntityConfig)
def get_entity_config(entity_ref: str, request: Request) -> dict[str, Any]:
    """PDF Mock API: GET /entities/{id}/config"""
    reg = get_registry(request)
    model, ent_name = _resolve_entity_ref(reg, entity_ref)
    return {
        "entity_id": f"{model.model_id}:{ent_name}",
        "model_id": model.model_id,
        "revision": model.revision,
        "model_digest": model.model_digest,
        "config": model.entities[ent_name].model_dump(mode="json"),
    }
