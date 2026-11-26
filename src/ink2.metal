/* Metal kernels of the Inkling 2 decode (experimental looped-model branch).
 *
 * L3 is correctness first: one kernel per operation, float32 activations and accumulators, no
 * fast-math, no FMA contraction, compared with the C CPU path (src/ink2_ops.c) that passed G3.
 * Only the summation order differs from the CPU: a row's dot product is split across the 32 lanes
 * of one simdgroup and joined with simd_sum. */
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#define INK2_NVFP4 40u
#define INK2_MXFP8 1001u

static inline float bf16(ushort b) { return as_type<float>(uint(b) << 16); }

/* float8 E4M3 (fn variant), as in the checkpoint's scales and MXFP8 values */
static inline float e4m3(uchar code) {
    uint e = (code >> 3) & 15u, m = code & 7u;
    float v = e == 0 ? float(m) * 0x1p-9f : (1.0f + float(m) / 8.0f) * exp2(float(e) - 7.0f);
    return (code & 0x80) ? -v : v;
}

constant float E2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

/* ------------------------------------------------------------------ dense matvec */

struct MatArgs { uint rows, cols, type; };        /* type 30 BF16, 0 F32; W row-major [rows, cols] */

/* y[r] = sum_c W[r, c] x[c]: one simdgroup per row, lane l takes columns l, l+32, ... */
kernel void ink2_matvec(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant MatArgs &a [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (row >= a.rows) return;
    float acc = 0;
    if (a.type == 30) {
        device const ushort *wr = (device const ushort *)w + ulong(row) * a.cols;
        for (uint c = lane; c < a.cols; c += 32) acc += bf16(wr[c]) * x[c];
    } else {
        device const float *wr = (device const float *)w + ulong(row) * a.cols;
        for (uint c = lane; c < a.cols; c += 32) acc += wr[c] * x[c];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

/* ------------------------------------------------------------------ routed experts */

/* rows, cols: of one expert's matrix; expert_bytes: its size; k: experts per token */
struct ExpertArgs { uint type, rows, cols, k; ulong expert_bytes; float gate_softcap, up_softcap; };

/* One row of an expert against x: NVFP4 rows are 64-value ggml blocks (4 unsigned-E4M3 scales,
 * then per 16-value sub-block byte j = element j low nibble, j+8 high nibble), MXFP8 rows are
 * 33-byte blocks (E8M0 scale, 32 E4M3 values). Lane l takes blocks l, l+32, ... */
static inline float expert_row(device const uchar *row, device const float *x, uint type, uint cols, uint lane) {
    float acc = 0;
    if (type == INK2_NVFP4) {
        for (uint b = lane; b < cols / 64; b += 32) {
            device const uchar *blk = row + ulong(b) * 36;
            for (uint s = 0; s < 4; s++) {
                float d = e4m3(blk[s]);
                device const uchar *q = blk + 4 + 8 * s;
                device const float *xs = x + 64 * b + 16 * s;
                float part = 0;
                for (uint j = 0; j < 8; j++) part += E2M1[q[j] & 15] * xs[j] + E2M1[q[j] >> 4] * xs[j + 8];
                acc += part * d;
            }
        }
    } else {
        for (uint b = lane; b < cols / 32; b += 32) {
            device const uchar *blk = row + ulong(b) * 33;
            float part = 0;
            for (uint j = 0; j < 32; j++) part += e4m3(blk[1 + j]) * x[32 * b + j];
            acc += part * exp2(float(blk[0]) - 127.0f);
        }
    }
    return simd_sum(acc);
}

static inline ulong row_bytes(uint type, uint cols) { return type == INK2_NVFP4 ? ulong(cols / 64) * 36 : ulong(cols / 32) * 33; }

/* act[k][j] = softcap(g, gate_softcap) * sigmoid(g) * softcap(u, up_softcap), with g = row j and
 * u = row j + rows/2 of expert ids[k] applied to x (gate rows first, then up rows).
 * Grid: (rows/2, k) threadgroups of one simdgroup. */
kernel void ink2_expert_gate_up(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],
                                device const int *ids [[buffer(2)]], device const float *x [[buffer(3)]],
                                device float *act [[buffer(4)]], constant ExpertArgs &a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint half_rows = a.rows / 2, j = tg.x, k = tg.y;
    if (j >= half_rows || k >= a.k) return;
    uint e = uint(ids[k]);
    device const uchar *base = w + ulong(e) * a.expert_bytes;
    ulong rb = row_bytes(a.type, a.cols);
    float g = expert_row(base + ulong(j) * rb, x, a.type, a.cols, lane);
    float u = expert_row(base + ulong(j + half_rows) * rb, x, a.type, a.cols, lane);
    if (a.type == INK2_NVFP4) { g *= factor[e]; u *= factor[e]; }
    if (lane == 0) {
        float sg = 1.0f / (1.0f + exp(-g));
        act[ulong(k) * half_rows + j] = tanh(g / a.gate_softcap) * a.gate_softcap * sg * (tanh(u / a.up_softcap) * a.up_softcap);
    }
}

/* out[r] = sum_k weights[k] * (W_ids[k] row r . act[k]), the k experts summed in order inside the
 * kernel (deterministic, no atomics). Grid: rows threadgroups of one simdgroup. */
kernel void ink2_expert_down(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],
                             device const int *ids [[buffer(2)]], device const float *act [[buffer(3)]],
                             device const float *weights [[buffer(4)]], device float *out [[buffer(5)]],
                             constant ExpertArgs &a [[buffer(6)]],
                             uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (r >= a.rows) return;
    ulong rb = row_bytes(a.type, a.cols);
    float total = 0;
    for (uint k = 0; k < a.k; k++) {
        uint e = uint(ids[k]);
        float y = expert_row(w + ulong(e) * a.expert_bytes + ulong(r) * rb, act + ulong(k) * a.cols, a.type, a.cols, lane);
        if (a.type == INK2_NVFP4) y *= factor[e];
        total += weights[k] * y;
    }
    if (lane == 0) out[r] = total;
}
