"""Deterministic RNG hierarchy using SHA-256 and numpy.random.SeedSequence.

Avoids Python's salted built-in hash() so record-level and field-level seeds are
reproducible across processes given the same model digest, entity, dataset seed,
record index, and engine version.
"""

from __future__ import annotations

import hashlib
import numpy as np


def derive_seed_int(*parts: str | int) -> int:
    """Derive a deterministic 128-bit unsigned integer seed from ordered key parts."""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest()[:16], byteorder="big", signed=False)


def make_rng(*parts: str | int) -> np.random.Generator:
    """Create an isolated numpy Generator seeded via SeedSequence."""
    entropy = derive_seed_int(*parts)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def record_rng(
    model_digest: str,
    entity: str,
    dataset_seed: int,
    record_index: int,
    subkey: str = "record",
) -> np.random.Generator:
    """Deterministic per-record RNG enabling stateless record-by-ID generation."""
    return make_rng("caligo-v1", model_digest, entity, dataset_seed, record_index, subkey)
