"""Compiled per-entity artifacts and the vectorized batch sampling kernel.

Internal helper for :mod:`caligo.generator.engine`. Every random draw is addressed by a
dedicated *stream* id (allocated once at compile time) of the counter-based PRNG, so a
record's values depend only on its record id and attempt.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable

import numpy as np
from scipy.special import ndtr, ndtri

from caligo.core.constraints import compile_constraints
from caligo.core.rng import counter_uniform, uniform_to_index
from caligo.core.schema import (
    CPTDependency,
    ConditionalDistributionDependency,
    DistributionSpec,
    EntitySpec,
    FieldSpec,
    GaussianCopulaDependency,
)
from caligo.core.semantic import CITIES, DEPARTMENTS, FIRST_NAMES, LAST_NAMES, SKILLS, STREETS
from caligo.privacy.engine import project_to_psd_correlation

PHONE_PREFIXES = ["050", "052", "053", "054", "058"]


def format_numeric_scalar(val: float, fspec: FieldSpec) -> int | float:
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


def format_numeric_vec(vals: Any, fspec: FieldSpec) -> list[Any]:
    """Vectorized ``_format_numeric``: returns a list of Python int/float values."""
    if not (isinstance(vals, np.ndarray) and vals.dtype.kind == "f"):
        return [
            format_numeric_scalar(float(x), fspec)
            if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
            else x
            for x in vals
        ]
    v = np.array(vals, dtype=float)
    if fspec.min is not None:
        v = np.maximum(v, fspec.min)
    if fspec.max is not None:
        v = np.minimum(v, fspec.max)
    if fspec.type == "integer":
        res = np.rint(v).astype(np.int64)  # rint == round-half-to-even, like Python round()
        if fspec.min is not None:
            res = np.maximum(res, int(np.ceil(fspec.min)))
        if fspec.max is not None:
            res = np.minimum(res, int(np.floor(fspec.max)))
        return res.tolist()
    decimals = fspec.decimals if fspec.decimals is not None else 4
    res_f = np.round(v, decimals)
    if fspec.min is not None:
        res_f = np.maximum(res_f, fspec.min)
    if fspec.max is not None:
        res_f = np.minimum(res_f, fspec.max)
    return res_f.tolist()


def _clip_dist(val: np.ndarray, spec: DistributionSpec) -> np.ndarray:
    if spec.min is not None:
        val = np.maximum(val, spec.min)
    if spec.max is not None:
        val = np.minimum(val, spec.max)
    return val


class CompiledDist:
    """A DistributionSpec with CDF tables pre-computed for vectorized inverse-CDF sampling."""

    __slots__ = ("spec", "kind", "cum", "prev", "probs", "lo", "width", "categories", "numeric")

    def __init__(self, spec: DistributionSpec) -> None:
        self.spec = spec
        self.kind = spec.kind
        self.cum = self.prev = self.probs = self.lo = self.width = None
        self.categories: list[Any] | None = None
        self.numeric = spec.kind in {"normal", "uniform", "exponential", "lognormal", "histogram"}
        if spec.kind in {"histogram", "categorical"}:
            probs = np.array(spec.probabilities, dtype=float)
            probs = probs / probs.sum()
            cum = np.cumsum(probs)
            self.probs = probs
            self.cum = cum
            self.prev = np.concatenate([[0.0], cum[:-1]])
            if spec.kind == "histogram":
                edges = np.array(spec.bin_edges, dtype=float)
                self.lo = edges[:-1]
                self.width = edges[1:] - edges[:-1]
            else:
                self.categories = list(spec.categories or [])

    def ppf(self, u: np.ndarray) -> Any:
        """Vectorized inverse CDF (float array for numeric kinds, list otherwise)."""
        spec = self.spec
        u = np.clip(np.asarray(u, dtype=float), 1e-6, 1.0 - 1e-6)
        kind = self.kind
        if kind == "normal":
            assert spec.mean is not None and spec.std is not None
            return _clip_dist(spec.mean + max(spec.std, 1e-9) * ndtri(u), spec)
        if kind == "uniform":
            assert spec.min is not None and spec.max is not None
            return spec.min + u * (spec.max - spec.min)
        if kind == "exponential":
            assert spec.rate is not None
            return _clip_dist((spec.loc or 0.0) - np.log(1.0 - u) / spec.rate, spec)
        if kind == "lognormal":
            assert spec.mu is not None and spec.sigma is not None
            return _clip_dist(np.exp(spec.mu + max(spec.sigma, 1e-9) * ndtri(u)), spec)
        if kind in {"histogram", "categorical"}:
            assert self.cum is not None
            idx = np.searchsorted(self.cum, u, side="right")
            np.minimum(idx, len(self.cum) - 1, out=idx)
            if kind == "categorical":
                cats = self.categories or []
                return [cats[int(i)] for i in idx]
            assert self.probs is not None and self.prev is not None
            bin_p = self.probs[idx]
            ok = bin_p > 1e-12
            frac = np.where(ok, (u - self.prev[idx]) / np.where(ok, bin_p, 1.0), 0.5)
            frac = np.clip(frac, 0.0, 1.0)
            return self.lo[idx] + frac * self.width[idx]
        if kind == "boolean":
            assert spec.p_true is not None
            return [bool(x) for x in (u < spec.p_true)]
        raise ValueError(f"Unsupported distribution kind: {kind}")


class _Allocator:
    def __init__(self) -> None:
        self.next_stream = 0

    def alloc(self) -> int:
        s = self.next_stream
        self.next_stream += 1
        return s


class Batch:
    """A set of records generated together, identified by record id and attempt."""

    __slots__ = ("key", "ids", "attempt", "n", "parent_counts")

    def __init__(self, key: int, ids: np.ndarray, attempt: np.ndarray, parent_counts: dict[str, int]) -> None:
        self.key = key
        self.ids = np.asarray(ids, dtype=np.int64)
        self.attempt = np.asarray(attempt, dtype=np.int64)
        self.n = len(self.ids)
        self.parent_counts = parent_counts

    def uniform(self, stream: int) -> np.ndarray:
        return counter_uniform(self.key, self.ids, self.attempt, stream)


_SEMANTIC_DRAWS = {
    "first_name": 1,
    "last_name": 1,
    "full_name": 2,
    "email": 3,
    "phone": 2,
    "city": 1,
    "street_address": 2,
    "uuid": 16,
    "skill": 1,
    "code": 1,
}


class CompiledField:
    """Independent sampler for one field, compiled once (recursive for nested objects/arrays)."""

    def __init__(
        self,
        path: str,
        fspec: FieldSpec,
        alloc: _Allocator,
        index_factor: int | None = None,
        index_offset: int = 0,
    ) -> None:
        self.path = path
        self.fspec = fspec
        self.index_factor = index_factor  # array items: semantic index = record_id * 100 + i
        self.index_offset = index_offset
        self.null_stream: int | None = None
        self.streams: list[int] = []
        self.sub: list[tuple[str, CompiledField]] = []
        self.item_samplers: list[CompiledField] = []
        self.dist: CompiledDist | None = None
        self.lengths: list[Any] = []
        self.length_cum: np.ndarray | None = None
        self.int_lo = 0
        self.int_n = 1
        self.semantic_name = ""

        if fspec.primary_key:
            if fspec.type == "integer":
                self.mode = "pk_int"
            else:
                self.mode = "pk_semantic"
                self._compile_semantic(fspec.generator or "uuid", alloc)
            return

        if fspec.nullable and fspec.null_rate > 0:
            self.null_stream = alloc.alloc()

        if fspec.reference:
            self.mode = "fk"
            self.streams = [alloc.alloc()]
            self.parent_entity = fspec.reference.split(".")[0]
        elif fspec.type == "object":
            self.mode = "object"
            for sub_name, sub_spec in (fspec.fields or {}).items():
                self.sub.append(
                    (sub_name, CompiledField(f"{path}.{sub_name}", sub_spec, alloc, index_factor, index_offset))
                )
        elif fspec.type == "array":
            self.mode = "array"
            self.streams = [alloc.alloc()]
            if fspec.length_probabilities:
                self.lengths = list(fspec.length_probabilities.keys())
                probs = np.array(list(fspec.length_probabilities.values()), dtype=float)
                probs = probs / probs.sum()
                self.length_cum = np.cumsum(probs)
                max_len = max([int(x) for x in self.lengths] + [0])
            else:
                lo = fspec.min_items
                hi = max(fspec.min_items, fspec.max_items)
                self.int_lo, self.int_n = lo, hi - lo + 1
                max_len = hi
            item_spec = fspec.item_field or FieldSpec(type="string", generator="skill")
            self.item_samplers = [
                CompiledField(f"{path}[{i}]", item_spec, alloc, index_factor=100, index_offset=i)
                for i in range(max_len)
            ]
        elif fspec.generator:
            self.mode = "semantic"
            self._compile_semantic(fspec.generator, alloc)
        elif fspec.distribution is not None:
            self.mode = "distribution"
            self.streams = [alloc.alloc()]
            self.dist = CompiledDist(fspec.distribution)
        elif fspec.type == "integer":
            self.mode = "rand_int"
            self.streams = [alloc.alloc()]
            lo = int(fspec.min or 0)
            hi = int(fspec.max or 100)
            self.int_lo, self.int_n = lo, hi - lo + 1
        elif fspec.type == "float":
            self.mode = "rand_float"
            self.streams = [alloc.alloc()]
        elif fspec.type == "boolean":
            self.mode = "rand_bool"
            self.streams = [alloc.alloc()]
        else:
            self.mode = "semantic"
            self._compile_semantic("code", alloc)

    def _compile_semantic(self, name: str, alloc: _Allocator) -> None:
        self.semantic_name = name
        self.streams = [alloc.alloc() for _ in range(_SEMANTIC_DRAWS.get(name, 0))]

    def semantic_indices(self, b: Batch) -> np.ndarray:
        if self.index_factor is None:
            return b.ids
        return b.ids * self.index_factor + self.index_offset

    def null_mask(self, b: Batch) -> np.ndarray | None:
        if self.null_stream is None:
            return None
        return b.uniform(self.null_stream) < self.fspec.null_rate

    def sample(self, b: Batch) -> list[Any]:
        """Sample this field independently for every record of the batch (with null mask)."""
        vals = self.sample_core(b)
        if self.mode in {"pk_int", "pk_semantic"}:
            return vals
        mask = self.null_mask(b)
        if mask is not None and mask.any():
            vals = [None if m else v for m, v in zip(mask.tolist(), vals)]
        return vals

    def from_uniform(self, u: np.ndarray, dist: CompiledDist | None = None) -> list[Any]:
        """Map uniforms through a (compiled) distribution and format for this field."""
        d = dist if dist is not None else self.dist
        assert d is not None
        raw = d.ppf(u)
        if self.fspec.type in {"integer", "float"}:
            return format_numeric_vec(raw, self.fspec)
        return list(raw)

    def sample_core(self, b: Batch) -> list[Any]:
        fspec = self.fspec
        mode = self.mode
        if mode == "pk_int":
            return b.ids.tolist()
        if mode == "pk_semantic":
            return self.semantic(b)
        if mode == "fk":
            p_count = max(1, b.parent_counts.get(self.parent_entity, 1))
            return (uniform_to_index(b.uniform(self.streams[0]), p_count) + 1).tolist()
        if mode == "object":
            cols = [cf.sample(b) for _, cf in self.sub]
            names = [name for name, _ in self.sub]
            return [dict(zip(names, row)) for row in zip(*cols)] if cols else [{} for _ in range(b.n)]
        if mode == "array":
            u = b.uniform(self.streams[0])
            if self.length_cum is not None:
                idx = np.searchsorted(self.length_cum, u, side="right")
                np.minimum(idx, len(self.lengths) - 1, out=idx)
                lengths = np.array([int(self.lengths[int(i)]) for i in idx], dtype=np.int64)
            else:
                lengths = uniform_to_index(u, self.int_n) + self.int_lo
            item_cols = [s.sample(b) for s in self.item_samplers]
            return [[item_cols[i][r] for i in range(int(lengths[r]))] for r in range(b.n)]
        if mode == "semantic":
            return self.semantic(b)
        if mode == "distribution":
            return self.from_uniform(b.uniform(self.streams[0]))
        if mode == "rand_int":
            return (uniform_to_index(b.uniform(self.streams[0]), self.int_n) + self.int_lo).tolist()
        if mode == "rand_float":
            lo = fspec.min if fspec.min is not None else 0.0
            hi = fspec.max if fspec.max is not None else 1.0
            vals = lo + b.uniform(self.streams[0]) * (hi - lo)
            dec = fspec.decimals or 4
            return np.round(vals, dec).tolist()
        if mode == "rand_bool":
            return (b.uniform(self.streams[0]) < 0.5).tolist()
        raise ValueError(f"Unknown sampler mode {mode}")

    def semantic(self, b: Batch) -> list[Any]:
        name = self.semantic_name
        st = self.streams

        def pick(stream: int, options: list[str]) -> list[str]:
            idx = uniform_to_index(b.uniform(stream), len(options))
            return [options[int(i)] for i in idx]

        if name == "first_name":
            return pick(st[0], FIRST_NAMES)
        if name == "last_name":
            return pick(st[0], LAST_NAMES)
        if name == "full_name":
            return [f"{f} {l}" for f, l in zip(pick(st[0], FIRST_NAMES), pick(st[1], LAST_NAMES))]
        if name == "email":
            first = pick(st[0], FIRST_NAMES)
            last = pick(st[1], LAST_NAMES)
            nums = uniform_to_index(b.uniform(st[2]), 999 - 10) + 10
            return [
                f"{f.lower()}.{l.lower().replace('-', '')}{int(k)}@synthetic.caligo.local"
                for f, l, k in zip(first, last, nums.tolist())
            ]
        if name == "phone":
            pre = pick(st[0], PHONE_PREFIXES)
            body = uniform_to_index(b.uniform(st[1]), 9999999 - 1000000) + 1000000
            return [f"{p}-{int(x)}" for p, x in zip(pre, body.tolist())]
        if name == "department_name":
            return [str(DEPARTMENTS[int(i) % len(DEPARTMENTS)]) for i in self.semantic_indices(b).tolist()]
        if name == "city":
            return pick(st[0], CITIES)
        if name == "street_address":
            street = pick(st[0], STREETS)
            num = uniform_to_index(b.uniform(st[1]), 180 - 1) + 1
            return [f"{s} {int(k)}" for s, k in zip(street, num.tolist())]
        if name == "uuid":
            cols = [uniform_to_index(b.uniform(s), 256).tolist() for s in st]
            return [
                str(uuid.UUID(bytes=bytes(col[r] for col in cols), version=4)) for r in range(b.n)
            ]
        if name == "skill":
            return pick(st[0], SKILLS)
        if name == "code":
            num = uniform_to_index(b.uniform(st[0]), 99999 - 10000) + 10000
            return [f"CAL-{int(k)}" for k in num.tolist()]
        return [f"syn_{name}_{int(i)}" for i in self.semantic_indices(b).tolist()]


def cholesky_for_matrix(matrix: list[list[float]]) -> np.ndarray:
    arr = np.array(matrix, dtype=float)
    psd = project_to_psd_correlation(arr)
    return np.linalg.cholesky(psd)


class _CPT:
    def __init__(self, dep: CPTDependency, fields: dict[str, CompiledField], alloc: _Allocator) -> None:
        self.dep = dep
        self.target = fields[dep.target]
        self.null_stream = self.target.null_stream
        self.stream = alloc.alloc()
        self.table: dict[str, tuple[list[Any], np.ndarray]] = {}
        for key, weights in dep.table.items():
            if weights:
                cats = list(weights.keys())
                probs = np.array(list(weights.values()), dtype=float)
                s = probs.sum()
                if s > 0:
                    self.table[key] = (cats, np.cumsum(probs / s))


class _Copula:
    def __init__(
        self,
        dep: GaussianCopulaDependency,
        fields: dict[str, CompiledField],
        cond_by_target: dict[str, ConditionalDistributionDependency],
        alloc: _Allocator,
    ) -> None:
        self.dep = dep
        self.fields = dep.fields
        self.dim = len(dep.fields)
        self.base_chol = cholesky_for_matrix(dep.correlation_matrix)
        self.cat_chol: dict[str, np.ndarray] = {}
        if dep.condition_field and dep.per_category_correlations:
            for cat, mat in dep.per_category_correlations.items():
                self.cat_chol[cat] = cholesky_for_matrix(mat)
        self.normal_streams = [alloc.alloc() for _ in range(self.dim)]
        self.null_streams = [fields[f].null_stream for f in dep.fields]
        self.fallback_streams = [alloc.alloc() for _ in dep.fields]
        self.cond_tables: list[dict[str, CompiledDist] | None] = []
        self.cond_parents: list[str | None] = []
        for f in dep.fields:
            if f in cond_by_target:
                cdep = cond_by_target[f]
                self.cond_tables.append({k: CompiledDist(v) for k, v in cdep.distributions.items()})
                self.cond_parents.append(cdep.parent)
            else:
                self.cond_tables.append(None)
                self.cond_parents.append(None)


class _Cond:
    def __init__(self, dep: ConditionalDistributionDependency, fields: dict[str, CompiledField], alloc: _Allocator) -> None:
        self.dep = dep
        self.target = fields[dep.target]
        self.stream = alloc.alloc()
        self.table = {k: CompiledDist(v) for k, v in dep.distributions.items()}


class CompiledEntity:
    """All pre-computed artifacts needed to generate an entity's records."""

    def __init__(self, entity: EntitySpec) -> None:
        alloc = _Allocator()
        self.entity = entity
        self.field_names = list(entity.fields)
        self.fields = {f: CompiledField(f, fs, alloc) for f, fs in entity.fields.items()}

        cpt_deps = [d for d in entity.dependencies if isinstance(d, CPTDependency)]
        cond_deps = [d for d in entity.dependencies if isinstance(d, ConditionalDistributionDependency)]
        copula_deps = [d for d in entity.dependencies if isinstance(d, GaussianCopulaDependency)]
        cpt_targets = {d.target for d in cpt_deps}
        self.cond_by_target = {d.target: d for d in cond_deps}
        copula_fields = {f for d in copula_deps for f in d.fields}

        self.independent = [
            f for f in self.field_names
            if f not in cpt_targets and f not in copula_fields and f not in self.cond_by_target
        ]
        self.cpts = [_CPT(d, self.fields, alloc) for d in cpt_deps]
        self.copulas = [_Copula(d, self.fields, self.cond_by_target, alloc) for d in copula_deps]
        self.conds = [_Cond(d, self.fields, alloc) for d in cond_deps]
        self.constraints = compile_constraints(entity.constraints)

        name_fields = [f for f, fs in entity.fields.items() if fs.generator == "full_name"]
        self.name_field = name_fields[0] if len(name_fields) == 1 else None
        self.email_fields = (
            [f for f, fs in entity.fields.items() if fs.generator == "email"] if self.name_field else []
        )
