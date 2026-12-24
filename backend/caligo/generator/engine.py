"""Caligo Generator Engine — 100% offline, deterministic, independent of source data.

Implements:
  - Per-record deterministic randomness via a counter-based PRNG keyed by
    (model digest, entity, dataset seed, record id, attempt, draw stream), so batch
    generation and stateless record-by-ID generation share one vectorized kernel.
  - Vectorized inverse-CDF sampling (normal, uniform, exponential, lognormal,
    histogram, categorical, boolean) across all records of a batch.
  - Gaussian Copula (including optional per-category correlation matrices).
  - Conditional Probability Tables (CPT) for discrete-on-discrete dependencies.
  - Conditional Distributions for mixed continuous-on-discrete dependencies.
  - Topological relational generation (PK/FK) and nested object/array generation.
  - Safe AST hard-constraint enforcement and conditional query filtering (e.g. age_gt=40),
    retrying only the records that fail, with an incremented attempt counter.

Per-entity artifacts (compiled field samplers, Cholesky factors, CDF tables, CPT lookup
tables, conditional distribution tables, parsed constraint ASTs) are compiled once per
entity and cached for reuse across ``generate_dataset`` and ``generate_record`` calls.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

from caligo.core.constraints import evaluate_compiled_constraints
from caligo.core.rng import entity_key
from caligo.generator._vector import Batch, CompiledEntity
from caligo.core.schema import (
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GenerationPolicy,
    PortableModel,
)
from caligo.core.semantic import email_from_full_name


class UnsatisfiableConditionError(ValueError):
    """Raised when hard constraints or query conditions cannot be satisfied within attempt budget."""


def inverse_cdf_scalar(dist: DistributionSpec, u: float) -> Any:
    """Map u in (0, 1) through the inverse CDF of a DistributionSpec."""
    u = float(np.clip(u, 1e-6, 1.0 - 1e-6))

    if dist.kind == "normal":
        assert dist.mean is not None and dist.std is not None
        val = float(dist.mean + max(dist.std, 1e-9) * ndtri(u))
        if dist.min is not None:
            val = max(dist.min, val)
        if dist.max is not None:
            val = min(dist.max, val)
        return val

    if dist.kind == "uniform":
        assert dist.min is not None and dist.max is not None
        return float(dist.min + u * (dist.max - dist.min))

    if dist.kind == "exponential":
        assert dist.rate is not None
        loc = dist.loc or 0.0
        val = float(loc - np.log(1.0 - u) / dist.rate)
        if dist.min is not None:
            val = max(dist.min, val)
        if dist.max is not None:
            val = min(dist.max, val)
        return val

    if dist.kind == "lognormal":
        assert dist.mu is not None and dist.sigma is not None
        val = float(np.exp(dist.mu + max(dist.sigma, 1e-9) * ndtri(u)))
        if dist.min is not None:
            val = max(dist.min, val)
        if dist.max is not None:
            val = min(dist.max, val)
        return val

    if dist.kind == "histogram":
        assert dist.bin_edges is not None and dist.probabilities is not None
        probs = np.array(dist.probabilities, dtype=float)
        probs = probs / probs.sum()
        cum = np.cumsum(probs)
        idx = int(np.searchsorted(cum, u, side="right"))
        idx = min(idx, len(probs) - 1)
        prev_cum = float(cum[idx - 1]) if idx > 0 else 0.0
        bin_p = float(probs[idx])
        frac = (u - prev_cum) / bin_p if bin_p > 1e-12 else 0.5
        lo, hi = dist.bin_edges[idx], dist.bin_edges[idx + 1]
        return float(lo + np.clip(frac, 0.0, 1.0) * (hi - lo))

    if dist.kind == "categorical":
        assert dist.categories is not None and dist.probabilities is not None
        probs = np.array(dist.probabilities, dtype=float)
        probs = probs / probs.sum()
        cum = np.cumsum(probs)
        idx = int(np.searchsorted(cum, u, side="right"))
        idx = min(idx, len(dist.categories) - 1)
        return dist.categories[idx]

    if dist.kind == "boolean":
        assert dist.p_true is not None
        return bool(u < dist.p_true)

    raise ValueError(f"Unsupported distribution kind: {dist.kind}")


def _format_numeric(val: float, fspec: FieldSpec) -> int | float:
    if fspec.min is not None:
        val = max(fspec.min, val)
    if fspec.max is not None:
        val = min(fspec.max, val)
    if fspec.type == "integer":
        res = int(round(val))
        if fspec.min is not None and res < fspec.min:
            res = int(np.ceil(fspec.min))
        if fspec.max is not None and res > fspec.max:
            res = int(np.floor(fspec.max))
        return res
    decimals = fspec.decimals if fspec.decimals is not None else 4
    res_f = round(float(val), decimals)
    if fspec.min is not None and res_f < fspec.min:
        res_f = fspec.min
    if fspec.max is not None and res_f > fspec.max:
        res_f = fspec.max
    return res_f


def _same_value(actual: Any, expected: Any) -> bool:
    """Equality for eq/ne/in: numbers as numbers, booleans in any case, everything else as text."""
    text = str(expected)
    if str(actual) == text:
        return True
    if isinstance(actual, bool):
        return text.strip().lower() == str(actual).lower()
    if isinstance(actual, (int, float)):
        # int() first: a float cannot hold every large integer exactly.
        for parse in (int, float):
            try:
                return actual == parse(text)
            except ValueError:
                continue
    return False


def _matches_conditions(record: dict[str, Any], conditions: dict[str, Any] | None) -> bool:
    """Evaluate query filter conditions like {'age_gt': 40, 'department_eq': 'Engineering'}."""
    if not conditions:
        return True
    for raw_key, expected in conditions.items():
        if raw_key.endswith("_gte"):
            field, op = raw_key[:-4], "gte"
        elif raw_key.endswith("_lte"):
            field, op = raw_key[:-4], "lte"
        elif raw_key.endswith("_gt"):
            field, op = raw_key[:-3], "gt"
        elif raw_key.endswith("_lt"):
            field, op = raw_key[:-3], "lt"
        elif raw_key.endswith("_ne"):
            field, op = raw_key[:-3], "ne"
        elif raw_key.endswith("_eq"):
            field, op = raw_key[:-3], "eq"
        elif raw_key.endswith("_in"):
            field, op = raw_key[:-3], "in"
        else:
            field, op = raw_key, "eq"

        if field not in record:
            return False
        actual = record[field]
        if actual is None:
            return False

        if op == "eq":
            if not _same_value(actual, expected):
                return False
        elif op == "ne":
            if _same_value(actual, expected):
                return False
        elif op == "in":
            allowed = expected if isinstance(expected, list) else str(expected).split(",")
            # An item as written still counts, for text values that carry spaces themselves.
            if not any(_same_value(actual, x) or _same_value(actual, str(x).strip()) for x in allowed):
                return False
        else:
            try:
                a_num = float(actual)
                e_num = float(expected)
            except (TypeError, ValueError):
                return False
            if op == "gt" and not (a_num > e_num):
                return False
            if op == "gte" and not (a_num >= e_num):
                return False
            if op == "lt" and not (a_num < e_num):
                return False
            if op == "lte" and not (a_num <= e_num):
                return False
    return True


def _topological_entity_order(model: PortableModel) -> list[str]:
    """Order entities so referenced parent entities come before referencing child entities."""
    in_degree: dict[str, int] = {e: 0 for e in model.entities}
    children: dict[str, list[str]] = defaultdict(list)

    for ent_name, ent in model.entities.items():
        parents_seen: set[str] = set()
        for fspec in ent.fields.values():
            if fspec.reference:
                parent_ent = fspec.reference.split(".")[0]
                if parent_ent in model.entities and parent_ent != ent_name and parent_ent not in parents_seen:
                    children[parent_ent].append(ent_name)
                    in_degree[ent_name] += 1
                    parents_seen.add(parent_ent)

    queue = deque(sorted(e for e, deg in in_degree.items() if deg == 0))
    order: list[str] = []
    while queue:
        curr = queue.popleft()
        order.append(curr)
        for nxt in sorted(children[curr]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    # Append any remaining entities (if cyclic) in sorted order
    for e in sorted(model.entities):
        if e not in order:
            order.append(e)
    return order


# ---------------------------------------------------------------------------
# Compiled-entity cache and vectorized batch kernel
# ---------------------------------------------------------------------------
_COMPILED_CACHE: dict[tuple[int, str, str], tuple[EntitySpec, CompiledEntity]] = {}


def get_compiled_entity(model: PortableModel, entity_name: str) -> CompiledEntity:
    """Return the compiled artifacts for an entity, compiling (and caching) them once."""
    entity = model.entities[entity_name]
    cache_key = (id(entity), entity_name, model.model_digest)
    cached = _COMPILED_CACHE.get(cache_key)
    if cached is not None and cached[0] is entity:
        return cached[1]
    compiled = CompiledEntity(entity)
    if len(_COMPILED_CACHE) > 256:
        _COMPILED_CACHE.clear()
    _COMPILED_CACHE[cache_key] = (entity, compiled)
    return compiled


def _apply_nulls(vals: list[Any], mask: np.ndarray | None) -> list[Any]:
    if mask is None or not mask.any():
        return vals
    return [None if m else v for m, v in zip(mask.tolist(), vals)]


def _generate_batch(
    compiled: CompiledEntity,
    key: int,
    ids: np.ndarray,
    attempt: np.ndarray,
    parent_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Vectorized generation of one attempt for a batch of record ids."""
    b = Batch(key, ids, attempt, parent_counts)
    n = b.n
    fields = compiled.fields
    cols: dict[str, list[Any]] = {}

    # Phase 1: Independent scalar/PK/FK/nested/parent categorical fields
    for fname in compiled.independent:
        cols[fname] = fields[fname].sample(b)

    # Phase 2: Discrete-on-Discrete CPT dependencies
    for cpt in compiled.cpts:
        dep = cpt.dep
        target = cpt.target
        null_mask = target.null_mask(b)
        parent_cols = [cols.get(p) for p in dep.parents]
        keys = [
            "|".join(str(pc[r] if pc is not None else "") for pc in parent_cols)
            for r in range(n)
        ] if dep.parents else [""] * n
        groups: dict[str, list[int]] = defaultdict(list)
        fallback_rows: list[int] = []
        out: list[Any] = [None] * n
        for r, k in enumerate(keys):
            if null_mask is not None and null_mask[r]:
                continue
            if k in cpt.table:
                groups[k].append(r)
            else:
                fallback_rows.append(r)
        u = b.uniform(cpt.stream)
        for k, rows in groups.items():
            cats, cum = cpt.table[k]
            idx = np.searchsorted(cum, u[rows], side="right")
            np.minimum(idx, len(cats) - 1, out=idx)
            for r, i in zip(rows, idx.tolist()):
                out[r] = cats[i]
        if fallback_rows:
            fb = target.sample(b)
            for r in fallback_rows:
                out[r] = fb[r]
        cols[dep.target] = out

    # Phase 3: Continuous-on-Continuous Gaussian Copula
    for cop in compiled.copulas:
        dep = cop.dep
        eps = np.column_stack([ndtri(b.uniform(s)) for s in cop.normal_streams]) if n else np.zeros((0, cop.dim))
        if cop.cat_chol and dep.condition_field:
            cond_col = cols.get(dep.condition_field)
            z = np.empty((n, cop.dim))
            row_groups: dict[str | None, list[int]] = defaultdict(list)
            for r in range(n):
                cat_val = str(cond_col[r]) if cond_col is not None else ""
                row_groups[cat_val if cat_val in cop.cat_chol else None].append(r)
            for cat, rows in row_groups.items():
                L = cop.base_chol if cat is None else cop.cat_chol[cat]
                z[rows] = eps[rows] @ L.T
        else:
            z = eps @ cop.base_chol.T
        u_mat = ndtr(z)

        for j, f in enumerate(cop.fields):
            cf = fields[f]
            fspec = cf.fspec
            null_stream = cop.null_streams[j]
            null_mask = (b.uniform(null_stream) < fspec.null_rate) if null_stream is not None else None
            u_col = u_mat[:, j]
            base_dist = cf.dist
            table = cop.cond_tables[j]
            out = [None] * n
            if table is None:
                if base_dist is not None:
                    vals = cf.from_uniform(u_col, base_dist)
                    out = _apply_nulls(vals, null_mask)
                else:
                    fb = cf.sample(b)
                    out = _apply_nulls(fb, null_mask)
            else:
                parent = cop.cond_parents[j]
                pcol = cols.get(parent) if parent is not None else None
                by_dist: dict[int, list[int]] = defaultdict(list)
                dist_objs: list[CompiledDist | None] = []
                fallback_rows = []
                for r in range(n):
                    if null_mask is not None and null_mask[r]:
                        continue
                    pval = str(pcol[r]) if pcol is not None else ""
                    d = table.get(pval, base_dist)
                    if d is None:
                        fallback_rows.append(r)
                        continue
                    k = next((i for i, dd in enumerate(dist_objs) if dd is d), None)
                    if k is None:
                        dist_objs.append(d)
                        k = len(dist_objs) - 1
                    by_dist[k].append(r)
                for k, rows in by_dist.items():
                    d = dist_objs[k]
                    assert d is not None
                    vals = cf.from_uniform(u_col[rows], d)
                    for r, v in zip(rows, vals):
                        out[r] = v
                if fallback_rows:
                    fb = cf.sample(b)
                    for r in fallback_rows:
                        out[r] = fb[r]
            cols[f] = out

    # Phase 4: Remaining Conditional Distributions (not already handled inside Copula)
    for cond in compiled.conds:
        dep = cond.dep
        if dep.target in cols:
            continue
        cf = cond.target
        null_mask = cf.null_mask(b)
        pcol = cols.get(dep.parent)
        u = b.uniform(cond.stream)
        out = [None] * n
        by_dist_rows: dict[int, list[int]] = defaultdict(list)
        dist_list: list[CompiledDist] = []
        fallback_rows = []
        for r in range(n):
            if null_mask is not None and null_mask[r]:
                continue
            pval = str(pcol[r]) if pcol is not None else ""
            d = cond.table.get(pval, cf.dist)
            if d is None:
                fallback_rows.append(r)
                continue
            k = next((i for i, dd in enumerate(dist_list) if dd is d), None)
            if k is None:
                dist_list.append(d)
                k = len(dist_list) - 1
            by_dist_rows[k].append(r)
        for k, rows in by_dist_rows.items():
            vals = cf.from_uniform(u[rows], dist_list[k])
            for r, v in zip(rows, vals):
                out[r] = v
        if fallback_rows:
            fb = cf.sample(b)
            for r in fallback_rows:
                out[r] = fb[r]
        cols[dep.target] = out

    names = compiled.field_names
    records = [{f: cols[f][r] for f in names} for r in range(n)]

    if compiled.name_field is not None and compiled.email_fields:
        for r, rec in enumerate(records):
            full_name = rec.get(compiled.name_field)
            if not isinstance(full_name, str) or not full_name.strip():
                continue
            for fname in compiled.email_fields:
                if isinstance(rec.get(fname), str):
                    rec[fname] = email_from_full_name(full_name, int(ids[r]))
    return records


def _accepts(compiled: CompiledEntity, rec: dict[str, Any], conditions: dict[str, Any] | None) -> bool:
    if compiled.constraints and evaluate_compiled_constraints(compiled.constraints, rec):
        return False
    return _matches_conditions(rec, conditions)


# Records are generated in chunks of growing size, so a request that cannot succeed fails
# after its first few records instead of after trying all of them.
_FIRST_CHUNK = 16
_MAX_CHUNK = 4096
# A retry tries several attempts of each pending record in one kernel call, up to this many rows.
_RETRY_ROWS = 1024


def _first_accepted(
    compiled: CompiledEntity,
    key: int,
    ids: np.ndarray,
    parent_counts: dict[str, int],
    conditions: dict[str, Any] | None,
    max_attempts: int,
) -> list[dict[str, Any] | None]:
    """The first accepted attempt of each record id, or None where every attempt is rejected."""
    results: list[dict[str, Any] | None] = [None] * len(ids)
    pending = np.arange(len(ids))
    tried, width = 0, 1
    while len(pending) and tried < max_attempts:
        width = max(1, min(width, _RETRY_ROWS // len(pending), max_attempts - tried))
        recs = _generate_batch(
            compiled,
            key,
            np.repeat(ids[pending], width),
            np.tile(np.arange(tried, tried + width), len(pending)),
            parent_counts,
        )
        still: list[int] = []
        for i, pos in enumerate(pending.tolist()):
            for rec in recs[i * width : (i + 1) * width]:
                if _accepts(compiled, rec, conditions):
                    results[pos] = rec
                    break
            else:
                still.append(pos)
        pending = np.asarray(still, dtype=np.int64)
        tried += width
        width *= 2
    return results


def _why_rejected(
    compiled: CompiledEntity,
    key: int,
    record_id: int,
    parent_counts: dict[str, int],
    conditions: dict[str, Any] | None,
    max_attempts: int,
) -> str:
    """Name the constraints and conditions that a record's attempts could not meet."""
    ids = np.full(max_attempts, record_id)
    recs = _generate_batch(compiled, key, ids, np.arange(max_attempts), parent_counts)
    met: dict[str, int] = {}
    for constraint in compiled.constraints:
        met[f"constraint '{constraint[0]}'"] = sum(
            not evaluate_compiled_constraints([constraint], rec) for rec in recs
        )
    for name, value in (conditions or {}).items():
        text = ",".join(map(str, value)) if isinstance(value, list) else value
        met[f"condition {name}={text}"] = sum(_matches_conditions(rec, {name: value}) for rec in recs)
    never = [label for label, count in met.items() if count == 0]
    if never:
        return f"Too narrow: {', '.join(never)}, met by none of those attempts"
    partly = sorted((count, label) for label, count in met.items() if count < max_attempts)
    listed = ", ".join(f"{label} (met {count} times)" for count, label in partly)
    return f"Too narrow together, never all met by the same attempt: {listed}"


def generate_records_by_ids(
    model: PortableModel,
    entity_name: str,
    record_ids: list[int] | np.ndarray,
    seed: int = 42,
    parent_counts: dict[str, int] | None = None,
    conditions: dict[str, Any] | None = None,
    max_attempts: int = 500,
) -> list[dict[str, Any]]:
    """Generate records for arbitrary record ids (any order) with the vectorized kernel."""
    if entity_name not in model.entities:
        raise KeyError(f"Unknown entity '{entity_name}' in model '{model.model_id}'")
    ids = np.asarray(list(record_ids), dtype=np.int64)
    if ids.size and int(ids.min()) < 1:
        raise ValueError("record_id must be >= 1")
    compiled = get_compiled_entity(model, entity_name)
    p_counts = {e: spec.count for e, spec in model.entities.items()}
    if parent_counts:
        p_counts.update(parent_counts)
    key = entity_key(model.model_digest, entity_name, seed)

    results: list[dict[str, Any]] = []
    start, size = 0, _FIRST_CHUNK
    while start < len(ids):
        chunk = ids[start : start + size]
        found = _first_accepted(compiled, key, chunk, p_counts, conditions, max_attempts)
        for record_id, rec in zip(chunk.tolist(), found):
            if rec is None:
                why = _why_rejected(compiled, key, record_id, p_counts, conditions, max_attempts)
                raise UnsatisfiableConditionError(
                    f"Could not satisfy constraints/conditions for '{entity_name}' record {record_id} "
                    f"within {max_attempts} attempts. {why}"
                )
            results.append(rec)
        start += len(chunk)
        size = min(size * 4, _MAX_CHUNK)
    return results


def generate_record(
    model: PortableModel,
    entity_name: str,
    record_id: int,
    seed: int = 42,
    parent_counts: dict[str, int] | None = None,
    conditions: dict[str, Any] | None = None,
    max_attempts: int = 500,
) -> dict[str, Any]:
    """Stateless deterministic generation of a single record by ID (1-based)."""
    if entity_name not in model.entities:
        raise KeyError(f"Unknown entity '{entity_name}' in model '{model.model_id}'")
    if record_id < 1:
        raise ValueError("record_id must be >= 1")
    return generate_records_by_ids(
        model,
        entity_name,
        [record_id],
        seed=seed,
        parent_counts=parent_counts,
        conditions=conditions,
        max_attempts=max_attempts,
    )[0]


def generate_dataset(
    model: PortableModel,
    policy: GenerationPolicy | None = None,
    entity_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a full deterministic synthetic dataset (single or multi-entity relational)."""
    t0 = time.perf_counter()
    pol = policy or GenerationPolicy()
    order = _topological_entity_order(model)
    if entity_filter:
        selected = set(entity_filter)
        order = [e for e in order if e in selected]

    parent_counts = {e: pol.counts.get(e, spec.count) for e, spec in model.entities.items()}
    data: dict[str, list[dict[str, Any]]] = {}
    total_records = 0

    for ent_name in order:
        count = parent_counts[ent_name]
        try:
            rows = generate_records_by_ids(
                model,
                ent_name,
                np.arange(1, count + 1),
                seed=pol.seed,
                parent_counts=parent_counts,
                conditions=pol.conditions.get(ent_name),
                max_attempts=pol.max_rejection_attempts,
            )
        except UnsatisfiableConditionError as exc:
            raise exc
        data[ent_name] = rows
        total_records += len(rows)

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    return {
        "model_id": model.model_id,
        "revision": model.revision,
        "model_digest": model.model_digest,
        "seed": pol.seed,
        "engine_version": model.metadata.engine_version,
        "counts": {k: len(v) for k, v in data.items()},
        "generation_time_ms": round(elapsed_s * 1000.0, 2),
        "throughput_rps": round(total_records / elapsed_s, 1),
        "data": data,
    }
