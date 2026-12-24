"""Pure-NumPy counter-based PRNG for stateless, vectorized per-record generation.

Every random draw used by the generator is addressed by a counter tuple
``(key, record_id, attempt, stream)`` instead of by position in a sequential stream.
The value of a draw therefore depends only on *which* draw it is, never on the
batch size, the order of records, or which other records are generated, so batch
generation and stateless record-by-ID generation share one vectorized kernel and
produce bit-for-bit identical records.

The mixing function is SplitMix64 (Steele, Lea & Flood, 2014) applied to a
Weyl-sequence combination of the counters, evaluated on ``numpy.uint64`` arrays
(wrapping mod 2**64), which is deterministic across processes and platforms.
"""

from __future__ import annotations

import hashlib

import numpy as np

_U64 = np.uint64
_GOLDEN = _U64(0x9E3779B97F4A7C15)
_MIX1 = _U64(0xBF58476D1CE4E5B9)
_MIX2 = _U64(0x94D049BB133111EB)
_STREAM_STEP = _U64(0xD1B54A32D192ED03)
_ATTEMPT_STEP = _U64(0xA24BAED4963EE407)
_LANE_STEP = _U64(0x9FB21C651E98DF25)
_S30 = _U64(30)
_S27 = _U64(27)
_S31 = _U64(31)
_S11 = _U64(11)
_TWO_POW_NEG_53 = 1.0 / 9007199254740992.0


def derive_key_u64(*parts: str | int) -> int:
    """Derive a deterministic 64-bit key from ordered key parts (SHA-256 based)."""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest()[:8], byteorder="big", signed=False)


def entity_key(model_digest: str, entity: str, dataset_seed: int) -> int:
    """Counter-PRNG key for one (model, entity, dataset seed) combination."""
    return derive_key_u64("caligo-ctr-v1", model_digest, entity, dataset_seed)


def splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer on a uint64 array."""
    z = x + _GOLDEN
    z = (z ^ (z >> _S30)) * _MIX1
    z = (z ^ (z >> _S27)) * _MIX2
    return z ^ (z >> _S31)


def counter_u64(
    key: int,
    record_ids: np.ndarray,
    attempt: np.ndarray | int,
    stream: int,
    lane: int = 0,
) -> np.ndarray:
    """Return one uint64 random word per record for the given (attempt, stream, lane)."""
    ids = np.asarray(record_ids, dtype=np.uint64)
    att = np.asarray(attempt, dtype=np.uint64)
    with np.errstate(over="ignore"):  # uint64 arithmetic intentionally wraps mod 2**64
        return _counter_u64_impl(key, ids, attempt, stream, lane)


def _counter_u64_impl(
    key: int,
    ids: np.ndarray,
    attempt: np.ndarray | int,
    stream: int,
    lane: int,
) -> np.ndarray:
    att = np.asarray(attempt, dtype=np.uint64)
    x = splitmix64(ids * _GOLDEN + _U64(key))
    x = splitmix64(x ^ ((att + _U64(1)) * _ATTEMPT_STEP))
    x = splitmix64(x + _U64(int(stream) + 1) * _STREAM_STEP)
    if lane:
        x = splitmix64(x + _U64(int(lane)) * _LANE_STEP)
    return x


def counter_uniform(
    key: int,
    record_ids: np.ndarray,
    attempt: np.ndarray | int,
    stream: int,
    lane: int = 0,
) -> np.ndarray:
    """Uniform float64 values in [0, 1) with 53 random bits, one per record."""
    words = counter_u64(key, record_ids, attempt, stream, lane)
    return (words >> _S11).astype(np.float64) * _TWO_POW_NEG_53


def uniform_to_index(u: np.ndarray, n: int) -> np.ndarray:
    """Map uniforms to integer indices in ``[0, n)`` (floor(u * n), clipped)."""
    idx = np.floor(np.asarray(u, dtype=np.float64) * float(n)).astype(np.int64)
    return np.clip(idx, 0, max(n - 1, 0))
