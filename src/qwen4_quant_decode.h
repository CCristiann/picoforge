/* Decode helpers shared by the R1 fast kernels (ruling R3). The oracle in
 * qwen4_packed.metal keeps its own copy and stays untouched. Metal only. */
#ifndef PICOFORGE_QWEN4_QUANT_DECODE_H
#define PICOFORGE_QWEN4_QUANT_DECODE_H
#include <metal_stdlib>

/* fp16 bits -> FP32, exact for all 65536 patterns: signed zero, subnormals,
 * Inf and NaN payloads. The bits are built by hand like the oracle's
 * half_value(), because Metal arithmetic flushes subnormals. A subnormal
 * fraction f is f * 2^-24, a normal FP32: shift its top bit to bit 10 (the
 * implicit one) and lower the exponent by the shift; clz replaces the
 * oracle's loop and gives the same bits (test_q8_0_scale_decode_matches_oracle). */
static inline float qw4_fp16_bits(uint h) {
    uint sign = (h & 0x8000u) << 16, exponent = (h >> 10) & 31u, fraction = h & 1023u;
    if (!exponent) {
        if (!fraction) return as_type<float>(sign);
        uint shift = metal::clz(fraction) - 21u;
        return as_type<float>(sign | ((113u - shift) << 23) | (((fraction << shift) & 1023u) << 13));
    }
    return as_type<float>(sign | ((exponent == 31u ? 255u : exponent + 112u) << 23) | (fraction << 13));
}
/* A block scale (Q8_0, IQ2_XXS, Q2_K, Q4_K d and dmin) goes through the GPU's
 * half -> float conversion instead (R1.9c): one instruction instead of the
 * bit build, 75.4 -> 64.8 us on the Q2_K down at 10 slots. It cannot meet the
 * FP32 subnormal flush (every fp16 value, subnormals included, is a normal
 * FP32), and it gives the same bits for all 63488 finite patterns
 * (test_*_decode_matches_oracle); a nonfinite scale only has to set bit 1
 * (assert_scale_nonfinite), its NaN payload is not specified. */
static inline float qw4_fp16(device const uchar *p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}

/* ---- Block formats of the routed experts (R1.5) ----
 * Each format decodes one CHUNK of consecutive columns of a row into FP32,
 * every value bit-identical to the oracle's packed_value() (same FP32
 * operations in the same order, contraction off in every including file),
 * and qw4_quant_row<F> is the cooperative dot of one row with one x row:
 * lane l takes chunks l, l+32, ..., sums each chunk in column order and its
 * chunks in chunk order, and simd_sum joins the 32 lanes. That order is a
 * function of K and the format only, never of the rows, slots or expert of
 * the dispatch. The indexed matvecs and the fused down+reduce call it; the
 * fused gate+up runs qw4_quant_chunk in the same order (R1.9b), so their
 * outputs stay bit-identical. */
static inline uint qw4_le32(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
static constant ulong qw4_iq2_grid[256] = {
#include "qwen4_iq2_grid.inc"
};
/* IQ2_XXS (66-byte blocks of 256): fp16 d, then 8 groups of 32 columns, each
 * 4 grid indices (8 magnitudes each) + a word of 4x7 sign bits (the 8th by
 * even parity) and a 4-bit scale. Chunk = one group. */
struct QW4Iq2Xxs {
    static constant constexpr uint CHUNK = 32;
    static inline void decode(device const uchar *row, uint c, thread float *w) {
        device const uchar *b = row + ulong(c / 8) * 66, *g = b + 2 + (c % 8) * 8;
        /* Decode III: 2-byte loads (blocks and groups are 2-byte aligned in a 2-byte aligned
         * row; the callers' rows are), the same values as byte loads: byte loads cost ~12%. */
        device const ushort *g2 = (device const ushort *)g;
        const uint idx = uint(g2[0]) | (uint(g2[1]) << 16), bits = uint(g2[2]) | (uint(g2[3]) << 16);
        const float db = (float(*(device const half *)b) * float(2 * (bits >> 28) + 1)) * 0.125f;
        for (uint s = 0; s < 4; s++) {
            uint signs = (bits >> (7 * s)) & 127u;
            signs |= (metal::popcount(signs) & 1u) << 7;
            const ulong grid = qw4_iq2_grid[(idx >> (8 * s)) & 255u];
            for (uint i = 0; i < 8; i++) {
                const float v = db * float(uint(grid >> (8 * i)) & 255u);
                w[8 * s + i] = signs & (1u << i) ? -v : v;
            }
        }
    }
};
/* Q2_K (84-byte blocks of 256): 16 scale bytes (low nibble scale, high
 * nibble min, 16 columns each), 64 bytes of 2-bit codes (two halves of 128
 * columns, four bit planes of 32), fp16 d and dmin at 80 and 82. Chunk = the
 * 16 columns of one scale byte. */
struct QW4Q2K {
    static constant constexpr uint CHUNK = 16;
    static inline void decode(device const uchar *row, uint c, thread float *w) {
        device const uchar *b = row + ulong(c / 16) * 84;
        const uint j = c % 16, scale = b[j], shift = 2 * ((j % 8) / 2);
        /* Decode III: d/dmin as one 4-byte load and the 16 code bytes as four (84-byte blocks
         * keep 4-byte alignment in a 4-byte aligned row), the same values as byte loads. */
        const half2 dm = *(device const half2 *)(b + 80);
        const float dl = float(dm.x) * float(scale & 15u), ml = float(dm.y) * float(scale >> 4);
        device const uint *q = (device const uint *)(b + 16 + (j / 8) * 32 + (j % 2) * 16);
        for (uint i = 0; i < 16; i++) w[i] = dl * float((((q[i / 4] >> (8 * (i % 4))) & 255u) >> shift) & 3u) - ml;
    }
};
/* Q4_K (144-byte blocks of 256): fp16 d and dmin, 12 bytes of 6-bit scales
 * and mins for 8 sub-blocks of 32 columns, 128 bytes of 4-bit codes (sub-blocks
 * 2j and 2j+1 share 32 bytes: low and high nibbles). Chunk = one sub-block. */
struct QW4Q4K {
    static constant constexpr uint CHUNK = 32;
    static inline void decode(device const uchar *row, uint c, thread float *w) {
        device const uchar *b = row + ulong(c / 8) * 144, *sc = b + 4;
        const uint g = c % 8;
        const uint scale = g < 4 ? sc[g] & 63u : (sc[g + 4] & 15u) | ((sc[g - 4] & 192u) >> 2);
        const uint minimum = g < 4 ? sc[g + 4] & 63u : (sc[g + 4] >> 4) | ((sc[g] & 192u) >> 2);
        const float dl = qw4_fp16(b) * float(scale), ml = qw4_fp16(b + 2) * float(minimum);
        device const uchar *q = b + 16 + (g / 2) * 32;
        const uint shift = (g % 2) * 4;
        for (uint i = 0; i < 32; i++) w[i] = dl * float((q[i] >> shift) & 15u) - ml;
    }
};
/* One MXFP4 value: E2M1 code times 2^(e-127), built as exact FP32 bits as the
 * oracle does (Metal arithmetic flushes subnormals; a power of two times an
 * E2M1 value needs no rounding). Magnitudes 1..7 = 0.5, 1, 1.5, 2, 3, 4, 6:
 * exponent field 126 + m/2, fraction 0.5 for the odd m above 1. e = 255 is
 * the escape: Inf, or NaN for magnitude 0. */
static inline float qw4_mxfp4_value(uint e, uint code) {
    const uint sign = (code & 8u) << 28, magnitude = code & 7u;
    if (e == 255) return as_type<float>(sign | 0x7f800000u | (magnitude ? 0u : 0x400000u));
    if (!magnitude) return as_type<float>(sign);
    const uint fraction = magnitude > 1 ? (magnitude & 1u) << 22 : 0u;
    const int exponent = int(126 + magnitude / 2) + int(e) - 127;
    const uint bits = exponent <= 0 ? (0x800000u | fraction) >> uint(1 - exponent) :
        exponent >= 255 ? 0x7f800000u : (uint(exponent) << 23) | fraction;
    return as_type<float>(sign | bits);
}
/* MXFP4 (17-byte blocks of 32): the E8M0 exponent byte, then 16 bytes of codes
 * (column i in the low nibble of byte i, column 16+i in the high one).
 * Chunk = one block. A block whose every value is normal and finite (e in
 * 2..252) takes a branch-free form of the same bits (95.7 vs 140.5 us on the
 * down shape at 10 slots); the others go through qw4_mxfp4_value. */
struct QW4Mxfp4 {
    static constant constexpr uint CHUNK = 32;
    static inline void decode(device const uchar *row, uint c, thread float *w) {
        device const uchar *b = row + ulong(c) * 17;
        const uint e = b[0];
        if (e >= 2 && e <= 252) { /* every code normal and finite: exponent field e - 1 + m/2 */
            for (uint i = 0; i < 32; i++) {
                const uint code = (b[1 + i % 16] >> (i / 16 * 4)) & 15u, m = code & 7u;
                const uint bits = m ? ((e - 1 + m / 2) << 23) | (m > 1 ? (m & 1u) << 22 : 0u) : 0u;
                w[i] = as_type<float>(((code & 8u) << 28) | bits);
            }
            return;
        }
        for (uint i = 0; i < 16; i++) {
            const uint byte = b[1 + i];
            w[i] = qw4_mxfp4_value(e, byte & 15u);
            w[16 + i] = qw4_mxfp4_value(e, byte >> 4);
        }
    }
};
/* Column-ordered sum of chunk c of one packed row with x[0..k): columns
 * past k are read neither from the weights' sum nor from x (a partial last
 * chunk sums only its first columns). */
template <typename F>
static inline float qw4_quant_chunk(device const uchar *row, device const float *x, uint k, uint c) {
    const uint cols = metal::min(F::CHUNK, k - c * F::CHUNK);
    float w[F::CHUNK];
    F::decode(row, c, w);
    device const float *xb = x + c * F::CHUNK;
    float s = 0.0f;
    if (cols == F::CHUNK)
        for (uint i = 0; i < F::CHUNK; i++) s += w[i] * xb[i];
    else
        for (uint i = 0; i < cols; i++) s += w[i] * xb[i];
    return s;
}
/* Qwen4 decode: the MXFP4 chunk dot with the block's power of two taken out of the sum.
 * Every weight of a block is E2M1 magnitude m (a table) times 2^(e-127), so
 * sum(w x) = 2^(e-127) sum(m x): the same products and additions in the same column order, and a
 * power of two commutes with FP32 rounding, so the bits are those of the generic chunk whenever
 * nothing leaves the normal range. Blocks with e in 64..190 (2^-63 .. 2^63) take this form; the
 * others, and a partial last chunk, the generic one. Per weight: a nibble, a table load, a
 * multiply and an add instead of building the float's bits (down 2048x512, 8 slots: see
 * bench/qwen4-35b/decode_20261205). */
static constant float qw4_e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
template <>
inline float qw4_quant_chunk<QW4Mxfp4>(device const uchar *row, device const float *x, uint k, uint c) {
    device const uchar *b = row + ulong(c) * 17;
    device const float *xb = x + c * 32;
    const uint cols = metal::min(32u, k - c * 32), e = b[0];
    float s = 0.0f;
    if (cols == 32 && e >= 64 && e <= 190) {
        for (uint i = 0; i < 16; i++) s += qw4_e2m1[b[1 + i] & 15u] * xb[i];
        for (uint i = 0; i < 16; i++) s += qw4_e2m1[b[1 + i] >> 4] * xb[16 + i];
        return s * as_type<float>(e << 23);
    }
    float w[32];
    QW4Mxfp4::decode(row, c, w);
    for (uint i = 0; i < cols; i++) s += w[i] * xb[i];
    return s;
}
/* Dot of one packed row with x[0..k). Every lane returns the same total. */
template <typename F>
static inline float qw4_quant_row(device const uchar *row, device const float *x, uint k, uint lane) {
    float acc = 0.0f;
    const uint chunks = (k + F::CHUNK - 1) / F::CHUNK;
    for (uint c = lane; c < chunks; c += 32) acc += qw4_quant_chunk<F>(row, x, k, c);
    return metal::simd_sum(acc);
}
/* R2.7: qw4_quant_row of nr <= R consecutive rows (row0 + r * row_bytes) with
 * the same x, out[r] bit-identical to qw4_quant_row of row r: each lane keeps
 * its partial sums in the same order (chunks lane, lane+32, ...), but the rows'
 * tail chunks (chunks % 32 each) share rounds of the 32 lanes and each sum goes
 * back to the lane that adds it last, as in the fused gate+up. The Q2_K down
 * (K 640: 40 chunks of 16) takes 5 rounds for 4 rows instead of 8. */
template <typename F, uint R>
static inline void qw4_quant_rows(device const uchar *row0, ulong row_bytes, uint nr, device const float *x, uint k,
        uint lane, thread float *out) {
    const uint chunks = (k + F::CHUNK - 1) / F::CHUNK, head = chunks / 32 * 32, tail = chunks - head;
    float acc[R], pooled[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    for (uint c = lane; c < head; c += 32)
        for (uint r = 0; r < nr; r++) acc[r] += qw4_quant_chunk<F>(row0 + r * row_bytes, x, k, c);
    for (uint j = 0; j < R; j++) {
        const uint i = 32 * j + lane, r = tail ? i / tail : 0;
        pooled[j] = i < nr * tail ? qw4_quant_chunk<F>(row0 + r * row_bytes, x, k, head + i % tail) : 0.0f;
    }
    for (uint r = 0; r < R; r++) {
        const uint i = r * tail + lane;
        /* Row r's tail sums sit in rounds j0 and j0 + 1 at most (tail < 32): two shuffles
         * instead of R, the same value selected. Every lane shuffles: uniform control. */
        const uint j0 = r * tail / 32;
        float v = metal::simd_shuffle(pooled[j0], ushort(i % 32));
        if (j0 + 1 < R) {
            const float s = metal::simd_shuffle(pooled[j0 + 1], ushort(i % 32));
            if (i / 32 == j0 + 1) v = s;
        }
        if (lane < tail) acc[r] += v;
        out[r] = metal::simd_sum(acc[r]);
    }
}
#endif
