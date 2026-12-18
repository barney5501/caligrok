"""Caligo Generator Engine — 100% offline, deterministic, independent of source data.

Implements:
  - Per-record deterministic seeding via SeedSequence (stateless record-by-ID & batch).
  - Univariate inverse-CDF sampling (normal, uniform, exponential, lognormal, histogram, categorical, boolean).
  - Gaussian Copula (including optional per-category correlation matrices).
  - Conditional Probability Tables (CPT) for discrete-on-discrete dependencies.
  - Conditional Distributions for mixed continuous-on-discrete dependencies.
  - Topological relational generation (PK/FK) and nested object/array generation.
  - Safe AST hard-constraint enforcement and conditional query filtering (e.g. age_gt=40).
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

import numpy as np
from scipy import stats

from caligo.core.constraints import check_constraints
from caligo.core.determinism import record_rng
from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GaussianCopulaDependency,
    GenerationPolicy,
    PortableModel,
)
from caligo.core.semantic import email_from_full_name, generate_semantic
from caligo.privacy.engine import project_to_psd_correlation


class UnsatisfiableConditionError(ValueError):
    """Raised when hard constraints or query conditions cannot be satisfied within attempt budget."""


def inverse_cdf_scalar(dist: DistributionSpec, u: float) -> Any:
    """Map u in (0, 1) through the inverse CDF of a DistributionSpec."""
    u = float(np.clip(u, 1e-6, 1.0 - 1e-6))

    if dist.kind == "normal":
        assert dist.mean is not None and dist.std is not None
        val = float(stats.norm.ppf(u, loc=dist.mean, scale=max(dist.std, 1e-9)))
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
        val = float(np.exp(stats.norm.ppf(u, loc=dist.mu, scale=max(dist.sigma, 1e-9))))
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


def _sample_field_independent(
    fname: str,
    fspec: FieldSpec,
    rng: np.random.Generator,
    record_index: int,
    parent_counts: dict[str, int],
) -> Any:
    if fspec.primary_key:
        if fspec.type == "integer":
            return record_index
        return generate_semantic(fspec.generator or "uuid", rng, record_index)

    if fspec.nullable and fspec.null_rate > 0 and float(rng.random()) < fspec.null_rate:
        return None

    if fspec.reference:
        parent_ent = fspec.reference.split(".")[0]
        p_count = max(1, parent_counts.get(parent_ent, 1))
        return int(rng.integers(1, p_count + 1))

    if fspec.type == "object":
        obj: dict[str, Any] = {}
        for sub_name, sub_spec in (fspec.fields or {}).items():
            obj[sub_name] = _sample_field_independent(
                f"{fname}.{sub_name}", sub_spec, rng, record_index, parent_counts
            )
        return obj

    if fspec.type == "array":
        if fspec.length_probabilities:
            lens = list(fspec.length_probabilities.keys())
            probs = np.array(list(fspec.length_probabilities.values()), dtype=float)
            probs = probs / probs.sum()
            length = int(rng.choice(lens, p=probs))
        else:
            length = int(rng.integers(fspec.min_items, max(fspec.min_items, fspec.max_items) + 1))
        item_spec = fspec.item_field or FieldSpec(type="string", generator="skill")
        return [
            _sample_field_independent(
                f"{fname}[{i}]", item_spec, rng, record_index * 100 + i, parent_counts
            )
            for i in range(length)
        ]

    if fspec.generator:
        return generate_semantic(fspec.generator, rng, record_index)

    if fspec.distribution is not None:
        raw = inverse_cdf_scalar(fspec.distribution, float(rng.random()))
        if fspec.type in {"integer", "float"} and isinstance(raw, (int, float)):
            return _format_numeric(float(raw), fspec)
        return raw

    if fspec.type == "integer":
        return int(rng.integers(int(fspec.min or 0), int(fspec.max or 100) + 1))
    if fspec.type == "float":
        lo = fspec.min if fspec.min is not None else 0.0
        hi = fspec.max if fspec.max is not None else 1.0
        return round(float(rng.uniform(lo, hi)), fspec.decimals or 4)
    if fspec.type == "boolean":
        return bool(rng.random() < 0.5)
    return generate_semantic("code", rng, record_index)


def _cholesky_for_matrix(matrix: list[list[float]]) -> np.ndarray:
    arr = np.array(matrix, dtype=float)
    psd = project_to_psd_correlation(arr)
    return np.linalg.cholesky(psd)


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
            if str(actual) != str(expected):
                return False
        elif op == "ne":
            if str(actual) == str(expected):
                return False
        elif op == "in":
            allowed = expected if isinstance(expected, list) else str(expected).split(",")
            if str(actual) not in {str(x) for x in allowed}:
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


def _generate_single_attempt(
    model_digest: str,
    entity_name: str,
    entity: EntitySpec,
    dataset_seed: int,
    record_index: int,
    attempt: int,
    parent_counts: dict[str, int],
    cholesky_cache: dict[str, np.ndarray],
) -> dict[str, Any]:
    rng = record_rng(model_digest, entity_name, dataset_seed, record_index, f"att:{attempt}")
    record: dict[str, Any] = {}

    cpt_deps = [d for d in entity.dependencies if isinstance(d, CPTDependency)]
    cond_deps = [d for d in entity.dependencies if isinstance(d, ConditionalDistributionDependency)]
    copula_deps = [d for d in entity.dependencies if isinstance(d, GaussianCopulaDependency)]

    cpt_targets = {d.target for d in cpt_deps}
    cond_by_target = {d.target: d for d in cond_deps}
    copula_fields = {f for d in copula_deps for f in d.fields}

    # Phase 1: Independent scalar/PK/FK/nested/parent categorical fields
    for fname, fspec in entity.fields.items():
        if fname in cpt_targets or fname in copula_fields or fname in cond_by_target:
            continue
        record[fname] = _sample_field_independent(fname, fspec, rng, record_index, parent_counts)

    # Phase 2: Discrete-on-Discrete CPT dependencies
    for dep in cpt_deps:
        fspec = entity.fields[dep.target]
        if fspec.nullable and fspec.null_rate > 0 and float(rng.random()) < fspec.null_rate:
            record[dep.target] = None
            continue
        parent_key = "|".join(str(record.get(p, "")) for p in dep.parents)
        weights = dep.table.get(parent_key)
        if weights:
            cats = list(weights.keys())
            probs = np.array(list(weights.values()), dtype=float)
            s = probs.sum()
            if s > 0:
                probs = probs / s
                u = float(rng.random())
                idx = min(int(np.searchsorted(np.cumsum(probs), u, side="right")), len(cats) - 1)
                record[dep.target] = cats[idx]
                continue
        # Fallback to marginal if parent combination absent
        record[dep.target] = _sample_field_independent(dep.target, fspec, rng, record_index, parent_counts)

    # Phase 3: Continuous-on-Continuous Gaussian Copula (respecting conditional marginals & per-category matrices)
    for idx_c, dep in enumerate(copula_deps):
        cache_key = f"copula:{idx_c}"
        if dep.condition_field and dep.per_category_correlations:
            cat_val = str(record.get(dep.condition_field, ""))
            if cat_val in dep.per_category_correlations:
                cache_key = f"copula:{idx_c}:{cat_val}"
                if cache_key not in cholesky_cache:
                    cholesky_cache[cache_key] = _cholesky_for_matrix(dep.per_category_correlations[cat_val])
        if cache_key not in cholesky_cache:
            cholesky_cache[cache_key] = _cholesky_for_matrix(dep.correlation_matrix)

        L = cholesky_cache[cache_key]
        eps = rng.standard_normal(len(dep.fields))
        z = L @ eps
        u_vec = stats.norm.cdf(z)

        for f, u_val in zip(dep.fields, u_vec):
            fspec = entity.fields[f]
            if fspec.nullable and fspec.null_rate > 0 and float(rng.random()) < fspec.null_rate:
                record[f] = None
                continue
            # Use conditional distribution if this field also has one conditioned on a discrete parent
            dist_to_use = fspec.distribution
            if f in cond_by_target:
                cdep = cond_by_target[f]
                pval = str(record.get(cdep.parent, ""))
                if pval in cdep.distributions:
                    dist_to_use = cdep.distributions[pval]
            if dist_to_use is not None:
                raw = inverse_cdf_scalar(dist_to_use, float(u_val))
                if fspec.type in {"integer", "float"} and isinstance(raw, (int, float)):
                    record[f] = _format_numeric(float(raw), fspec)
                else:
                    record[f] = raw
            else:
                record[f] = _sample_field_independent(f, fspec, rng, record_index, parent_counts)

    # Phase 4: Remaining Conditional Distributions (not already handled inside Copula)
    for dep in cond_deps:
        if dep.target in record:
            continue
        fspec = entity.fields[dep.target]
        if fspec.nullable and fspec.null_rate > 0 and float(rng.random()) < fspec.null_rate:
            record[dep.target] = None
            continue
        pval = str(record.get(dep.parent, ""))
        dist_to_use = dep.distributions.get(pval, fspec.distribution)
        if dist_to_use is not None:
            raw = inverse_cdf_scalar(dist_to_use, float(rng.random()))
            if fspec.type in {"integer", "float"} and isinstance(raw, (int, float)):
                record[dep.target] = _format_numeric(float(raw), fspec)
            else:
                record[dep.target] = raw
        else:
            record[dep.target] = _sample_field_independent(dep.target, fspec, rng, record_index, parent_counts)

    _align_email_with_name(entity, record, record_index)

    # Preserve canonical field ordering
    return {fname: record.get(fname) for fname in entity.fields}


def _align_email_with_name(entity: EntitySpec, record: dict[str, Any], record_index: int) -> None:
    """Make 'email'-generated fields consistent with the record's full name.

    If the entity has exactly one field produced by the full_name generator,
    every field produced by the email generator is derived from that name.
    The derivation is a pure function of the generated name and record index, so
    per-record determinism and stateless record-by-ID generation are preserved.
    """
    name_fields = [f for f, fs in entity.fields.items() if fs.generator == "full_name"]
    if len(name_fields) != 1:
        return
    full_name = record.get(name_fields[0])
    if not isinstance(full_name, str) or not full_name.strip():
        return
    for fname, fspec in entity.fields.items():
        if fspec.generator == "email" and isinstance(record.get(fname), str):
            record[fname] = email_from_full_name(full_name, record_index)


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

    entity = model.entities[entity_name]
    p_counts = {e: spec.count for e, spec in model.entities.items()}
    if parent_counts:
        p_counts.update(parent_counts)

    cholesky_cache: dict[str, np.ndarray] = {}
    for attempt in range(max_attempts):
        rec = _generate_single_attempt(
            model_digest=model.model_digest,
            entity_name=entity_name,
            entity=entity,
            dataset_seed=seed,
            record_index=record_id,
            attempt=attempt,
            parent_counts=p_counts,
            cholesky_cache=cholesky_cache,
        )
        if check_constraints(entity.constraints, rec):
            continue
        if not _matches_conditions(rec, conditions):
            continue
        return rec

    raise UnsatisfiableConditionError(
        f"Could not satisfy constraints/conditions for '{entity_name}' record {record_id} within {max_attempts} attempts"
    )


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
        ent = model.entities[ent_name]
        count = parent_counts[ent_name]
        conds = pol.conditions.get(ent_name)
        cholesky_cache: dict[str, np.ndarray] = {}
        rows: list[dict[str, Any]] = []

        for rec_id in range(1, count + 1):
            satisfied = None
            for attempt in range(pol.max_rejection_attempts):
                rec = _generate_single_attempt(
                    model_digest=model.model_digest,
                    entity_name=ent_name,
                    entity=ent,
                    dataset_seed=pol.seed,
                    record_index=rec_id,
                    attempt=attempt,
                    parent_counts=parent_counts,
                    cholesky_cache=cholesky_cache,
                )
                if check_constraints(ent.constraints, rec):
                    continue
                if not _matches_conditions(rec, conds):
                    continue
                satisfied = rec
                break
            if satisfied is None:
                raise UnsatisfiableConditionError(
                    f"Could not satisfy constraints/conditions for '{ent_name}' record {rec_id} "
                    f"within {pol.max_rejection_attempts} attempts"
                )
            rows.append(satisfied)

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
