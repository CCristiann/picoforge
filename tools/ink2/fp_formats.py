"""The two quantized expert formats of the official Inkling 2 checkpoint and their GGUF layouts.

Checkpoint (decoding as in Transformers b62646bb, `Inkling2LoopDequantizeExperts`):
- NVFP4: two E2M1 codes per byte, the even element in the LOW nibble; one float8 E4M3 scale per 16
  values; one float32 factor per expert, `amax / outer_scale_denominator`.
- MXFP8: one float8 E4M3 value per byte, one power-of-two scale `2^(s - 127)` (E8M0) per 32 values.

GGUF (picoforge file, nothing re-quantized, only bytes moved):
- NVFP4 = ggml type 40 (llama.cpp 5917b39f, ggml-common.h / ggml-quants.c): 64-value blocks of
  4 unsigned-E4M3 scales then 32 bytes; inside each 16-value sub-block byte j holds element j (low
  nibble) and element j+8 (high nibble). ggml's scale decoder halves the value because its E2M1 table
  is doubled; the product is the same. Its scales are unsigned, so a negative or NaN checkpoint scale
  cannot be stored and is rejected. The per-expert factor goes in its own F32 tensor.
- MXFP8 = picoforge block (no ggml type exists): per 32 values, 1 byte E8M0 then 32 bytes E4M3.
"""
from __future__ import annotations

import numpy as np

from st_reader import e4m3_table

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_E4M3 = e4m3_table()
GGML_NVFP4 = 40          # ggml type id, block 64 values / 36 bytes
PF_MXFP8 = 1001          # picoforge type id, block 32 values / 33 bytes (outside ggml's range)


def _unpack_pairs(codes: np.ndarray) -> np.ndarray:
    """Checkpoint nibbles -> one 4-bit code per element, in element order."""
    return np.stack([codes & 0xF, codes >> 4], axis=-1).reshape(*codes.shape[:-1], -1)


def nvfp4_decode(codes: np.ndarray, scale: np.ndarray, factor) -> np.ndarray:
    """codes [..., C/2] u8, scale [..., C/16] E4M3 codes, factor: scalar or [E] (leading axis)."""
    q = _unpack_pairs(codes).reshape(*scale.shape, 16)
    values = (E2M1[q] * _E4M3[scale][..., None]).reshape(*codes.shape[:-1], -1)
    factor = np.asarray(factor, dtype=np.float32)
    return values * factor.reshape(factor.shape + (1,) * (values.ndim - factor.ndim))


def nvfp4_to_ggml(codes: np.ndarray, scale: np.ndarray) -> bytes:
    """Repack rows of checkpoint NVFP4 (row length a multiple of 64) into ggml type-40 blocks."""
    if np.any((scale & 0x80) | (scale == 0x7F)):
        raise ValueError("NVFP4 scale negative or NaN: not representable as ggml UE4M3")
    q = _unpack_pairs(codes).reshape(-1, 4, 16)          # [blocks, sub-block, element]
    packed = (q[..., :8] | (q[..., 8:] << 4)).astype(np.uint8)
    blocks = np.concatenate([scale.reshape(-1, 4), packed.reshape(-1, 32)], axis=1)
    return blocks.tobytes()


def ggml_nvfp4_decode(blob: bytes, n: int) -> np.ndarray:
    """Independent decoder of the ggml layout (as dequantize_row_nvfp4 reads it), for the tests."""
    b = np.frombuffer(blob, dtype=np.uint8).reshape(n // 64, 36)
    d = _E4M3[b[:, :4]]                                  # sign bit known to be clear
    qs = b[:, 4:].reshape(-1, 4, 8)
    q = np.concatenate([qs & 0xF, qs >> 4], axis=-1)     # element j, then j+8
    return (E2M1[q] * d[..., None]).reshape(n)


def mxfp8_decode(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """values [..., C] E4M3 codes, scale [..., C/32] E8M0."""
    v = _E4M3[values].reshape(*scale.shape, 32)
    return (v * np.exp2(scale.astype(np.float32) - 127)[..., None]).reshape(values.shape)


def mxfp8_to_blocks(values: np.ndarray, scale: np.ndarray) -> bytes:
    return np.concatenate([scale.reshape(-1, 1), values.reshape(-1, 32)], axis=1).astype(np.uint8).tobytes()


def mxfp8_blocks_decode(blob: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(blob, dtype=np.uint8).reshape(n // 32, 33)
    return (_E4M3[b[:, 1:]] * np.exp2(b[:, :1].astype(np.float32) - 127)).reshape(n)


def f8_value(top: np.ndarray, code: np.ndarray) -> np.ndarray:
    """The BF16 bits of f5o2 codes in blocks with head `top` (src/ink2_f8.h); uint32 arrays."""
    sign, d, m = (code >> 7) << 15, (code >> 5) & 3, code & 31
    p = (m >= 2).astype(np.uint32) + (m >= 4) + (m >= 8) + (m >= 16)          # m = 2^p (1 + ...)
    low = np.where(m == 0, 0, (top - 7 + p) << 7 | ((m << (7 - p)) & 127))
    return sign | np.where(d < 3, (top - d) << 7 | m << 2, low)


def f8_round(bits: np.ndarray):
    """src/ink2_f8.c in numpy, with the same integer arithmetic: BF16 bits, a multiple of 32 of
    them -> (the rounded BF16 bits, one head byte per block, one code per weight)."""
    b = bits.reshape(-1, 32).astype(np.uint32)
    sign, e, M = b >> 15, (b >> 7) & 255, 128 | (b & 127)
    top = e.max(axis=1, keepdims=True)
    stay = (top < 16) | (top == 255)
    d = top - e                                                                 # uint32: never negative

    def half_even(x, shift):
        q, rest, half = x >> shift, x & ((1 << shift) - 1), 1 << (shift - 1)
        return q + ((rest > half) | ((rest == half) & (q & 1 == 1)))

    k = half_even(M, 2)                                                         # d <= 2: 6 significant bits
    up = k == 64
    near = np.where(up & (d > 0), d - 1, d) << 5 | (np.where(up, np.where(d > 0, 32, 63), k) - 32)
    k = np.where(d < 16, half_even(M, np.clip(d, 3, 15)), 0)                    # the rest: steps of 2^(top - 134)
    far = np.where(k == 32, 2 << 5, 3 << 5 | k)
    code = sign << 7 | np.where(e == 0, 3 << 5, np.where(d <= 2, near, far))
    out = np.where(stay, b, f8_value(top, code))
    return out.astype(np.uint16).reshape(bits.shape), np.where(stay, 0, top).astype(np.uint8).reshape(-1), code.astype(np.uint8).reshape(bits.shape)

