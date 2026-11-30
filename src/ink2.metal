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

/* ------------------------------------------------------------------ small vector ops */

/* Sum over the threadgroup in a fixed order (simdgroup sums, then simdgroups in index order), the
 * same value in every thread. tmp: 32 floats of threadgroup memory. */
static inline float tg_sum(float v, threadgroup float *tmp, uint tid, uint nt) {
    v = simd_sum(v);
    if ((tid & 31) == 0) tmp[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < (nt + 31) / 32; i++) total += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline float tg_max(float v, threadgroup float *tmp, uint tid, uint nt) {
    v = simd_max(v);
    if ((tid & 31) == 0) tmp[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (uint i = 0; i < (nt + 31) / 32; i++) m = max(m, tmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

/* y = rms(x) (* w): one threadgroup per row of n; wtype 0 = unweighted, 30 BF16, 1 F32.
 * y may be x: every read happens before the reduction's barrier. */
struct RmsArgs { uint n, wtype; float eps; };
kernel void ink2_rms(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device float *y [[buffer(2)]],
                     constant RmsArgs &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *xr = x + ulong(row) * a.n;
    device float *yr = y + ulong(row) * a.n;
    float ss = 0;
    for (uint i = tid; i < a.n; i += nt) ss += xr[i] * xr[i];
    float inv = 1.0f / sqrt(tg_sum(ss, tmp, tid, nt) / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += nt) {
        float v = xr[i] * inv;
        yr[i] = a.wtype == 0 ? v : v * (a.wtype == 30 ? bf16(((device const ushort *)w)[i]) : ((device const float *)w)[i]);
    }
}

/* Per head of d values: x *= scale (BF16 [rows, d], when has_scale), then scale down to
 * `threshold` when longer, then x *= tau. One threadgroup per head. */
struct ClipArgs { uint d, has_scale; float threshold, tau; };
kernel void ink2_head_clip(device float *x [[buffer(0)]], device const ushort *scale [[buffer(1)]],
                           constant ClipArgs &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device float *xr = x + ulong(row) * a.d;
    float ss = 0;
    for (uint i = tid; i < a.d; i += nt) {
        float v = a.has_scale ? xr[i] * bf16(scale[ulong(row) * a.d + i]) : xr[i];
        ss += v * v;
    }
    float s = a.threshold / (sqrt(tg_sum(ss, tmp, tid, nt)) + 1e-6f);
    for (uint i = tid; i < a.d; i += nt) {
        float v = a.has_scale ? xr[i] * bf16(scale[ulong(row) * a.d + i]) : xr[i];
        if (s < 1.0f) v *= s;
        xr[i] = v * a.tau;
    }
}

struct VecArgs { uint n; float value; };
kernel void ink2_copy(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]], constant VecArgs &a [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) { if (i < a.n) dst[i] = src[i]; }
kernel void ink2_add(device const float *x [[buffer(0)]], device const float *y [[buffer(1)]], device float *out [[buffer(2)]],
                     constant VecArgs &a [[buffer(3)]], uint i [[thread_position_in_grid]]) { if (i < a.n) out[i] = x[i] + y[i]; }
kernel void ink2_mul_sigmoid(device float *x [[buffer(0)]], device const float *g [[buffer(1)]], constant VecArgs &a [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) { if (i < a.n) x[i] *= 1.0f / (1.0f + exp(-g[i])); }
kernel void ink2_softcap(device float *x [[buffer(0)]], constant VecArgs &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) x[i] = tanh(x[i] / a.value) * a.value;
}
/* (1 - tanh f) h + tanh g m, in place on h (the loop's message gate) */
kernel void ink2_gate_mix(device float *h [[buffer(0)]], device const float *m [[buffer(1)]], device const float *f [[buffer(2)]],
                          device const float *g [[buffer(3)]], constant VecArgs &a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) h[i] = (1.0f - tanh(f[i])) * h[i] + tanh(g[i]) * m[i];
}
/* one embedding row (BF16 table) widened to float */
struct EmbedArgs { uint n; int token; };
kernel void ink2_embed(device const ushort *table [[buffer(0)]], device float *out [[buffer(1)]], constant EmbedArgs &a [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) { if (i < a.n) out[i] = bf16(table[ulong(a.token) * a.n + i]); }

/* ------------------------------------------------------------------ attention over depth */

/* out[q] = sum_s softmax_s(<query_q, rms(state_s)> / sqrt(n)) rms(state_s): the block attention
 * residuals and the loop messages. states: ns rows of n (contiguous); one threadgroup per query. */
#define INK2_MAX_STATES 64
struct DepthArgs { uint n, ns; };
kernel void ink2_depth(device const float *queries [[buffer(0)]], device const float *states [[buffer(1)]],
                       device float *out [[buffer(2)]], constant DepthArgs &a [[buffer(3)]],
                       uint q [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32], inv[INK2_MAX_STATES], p[INK2_MAX_STATES];
    device const float *qv = queries + ulong(q) * a.n;
    for (uint s = 0; s < a.ns; s++) {
        device const float *st = states + ulong(s) * a.n;
        float ss = 0;
        for (uint i = tid; i < a.n; i += nt) ss += st[i] * st[i];
        float r = 1.0f / sqrt(tg_sum(ss, tmp, tid, nt) / float(a.n) + 1e-6f);
        float dot = 0;
        for (uint i = tid; i < a.n; i += nt) dot += qv[i] * (st[i] * r);
        dot = tg_sum(dot, tmp, tid, nt);
        if (tid == 0) { inv[s] = r; p[s] = dot / sqrt(float(a.n)); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY, sum = 0;
    for (uint s = 0; s < a.ns; s++) mx = max(mx, p[s]);
    for (uint s = 0; s < a.ns; s++) sum += exp(p[s] - mx);
    for (uint i = tid; i < a.n; i += nt) {
        float o = 0;
        for (uint s = 0; s < a.ns; s++) o += exp(p[s] - mx) / sum * (states[ulong(s) * a.n + i] * inv[s]);
        out[ulong(q) * a.n + i] = o;
    }
}

/* ------------------------------------------------------------------ short convolutions */

/* Depthwise causal conv with residual, w BF16 [C, taps] (last tap = current token); hist holds the
 * previous taps-1 inputs, oldest first, and is shifted in place. One thread per channel. */
struct ConvArgs { uint C, taps, head_dim; };
kernel void ink2_short_conv(device const ushort *w [[buffer(0)]], device float *hist [[buffer(1)]],
                            device const float *x [[buffer(2)]], device float *out [[buffer(3)]],
                            constant ConvArgs &a [[buffer(4)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= a.C) return;
    float acc = bf16(w[ulong(ch) * a.taps + a.taps - 1]) * x[ch];
    for (uint j = 0; j + 1 < a.taps; j++) acc += bf16(w[ulong(ch) * a.taps + j]) * hist[ulong(j) * a.C + ch];
    out[ch] = (acc + x[ch]) * (1.0f / sqrt(float(a.taps + 1)));
    for (uint j = 0; j + 2 < a.taps; j++) hist[ulong(j) * a.C + ch] = hist[ulong(j + 1) * a.C + ch];
    hist[ulong(a.taps - 2) * a.C + ch] = x[ch];
}

/* Dynamic conv of the full layers: taps = static BF16 [taps, C] (tap 0 = current token) plus
 * per-token dyn [kv_heads, taps] shared by the channels of each kv head. */
kernel void ink2_dynamic_conv(device const ushort *stat [[buffer(0)]], device const float *dyn [[buffer(1)]],
                              device float *hist [[buffer(2)]], device const float *x [[buffer(3)]],
                              device float *out [[buffer(4)]], constant ConvArgs &a [[buffer(5)]],
                              uint ch [[thread_position_in_grid]]) {
    if (ch >= a.C) return;
    device const float *d = dyn + ulong(ch / a.head_dim) * a.taps;
    float acc = 0;
    for (uint lag = 0; lag < a.taps; lag++) {
        float past = lag == 0 ? x[ch] : hist[ulong(a.taps - 1 - lag) * a.C + ch];
        acc += (bf16(stat[ulong(lag) * a.C + ch]) + d[lag]) * past;
    }
    out[ch] = (acc + x[ch]) * (1.0f / sqrt(float(2 * a.taps + 1)));
    for (uint j = 0; j + 2 < a.taps; j++) hist[ulong(j) * a.C + ch] = hist[ulong(j + 1) * a.C + ch];
    hist[ulong(a.taps - 2) * a.C + ch] = x[ch];
}

/* ------------------------------------------------------------------ attention (decode) */

/* profile[h, d] = sum_i rel[h, i] * bank[i, d] for distances d < reach (bank BF16 [d_rel, extent]) */
struct RelArgs { uint heads, rel_dim, extent, reach; };
kernel void ink2_rel_profile(device const float *rel [[buffer(0)]], device const ushort *bank [[buffer(1)]],
                             device float *profile [[buffer(2)]], constant RelArgs &a [[buffer(3)]],
                             uint2 g [[thread_position_in_grid]]) {
    uint d = g.x, h = g.y;
    if (d >= a.reach || h >= a.heads) return;
    float acc = 0;
    for (uint i = 0; i < a.rel_dim; i++) acc += rel[h * a.rel_dim + i] * bf16(bank[ulong(i) * a.extent + d]);
    profile[ulong(h) * a.extent + d] = acc;
}

/* One head per threadgroup: scores over keys lo..t (keys at p % cap in the cache), plus the
 * relative bias for distances < extent, plus a sink logit with no value; then the weighted sum of
 * the values. scores: scratch [heads, n_ctx]. */
struct AttnArgs { uint heads, kv_heads, head_dim, t, lo, cap, extent, n_ctx; };
kernel void ink2_attend(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                        device const float *vc [[buffer(2)]], device const float *profile [[buffer(3)]],
                        device const float *sink [[buffer(4)]], device float *scores [[buffer(5)]],
                        device float *out [[buffer(6)]], constant AttnArgs &a [[buffer(7)]],
                        uint h [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    uint g = h / (a.heads / a.kv_heads), kv = a.kv_heads * a.head_dim;
    device const float *qh = q + ulong(h) * a.head_dim;
    device float *sc = scores + ulong(h) * a.n_ctx;
    float inv = 1.0f / sqrt(float(a.head_dim)), local_max = -INFINITY;
    for (uint p = a.lo + tid; p <= a.t; p += nt) {
        device const float *kp = kc + ulong(p % a.cap) * kv + ulong(g) * a.head_dim;
        float dot = 0;
        for (uint d = 0; d < a.head_dim; d++) dot += qh[d] * kp[d];
        uint dist = a.t - p;
        float s = dot * inv + (dist < a.extent ? profile[ulong(h) * a.extent + dist] : 0.0f);
        sc[p] = s;
        local_max = max(local_max, s);
    }
    float mx = max(tg_max(local_max, tmp, tid, nt), sink[h]);
    float local_sum = 0;
    for (uint p = a.lo + tid; p <= a.t; p += nt) local_sum += (sc[p] = exp(sc[p] - mx));
    float sum = tg_sum(local_sum, tmp, tid, nt) + exp(sink[h] - mx);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint d = tid; d < a.head_dim; d += nt) {
        float o = 0;
        for (uint p = a.lo; p <= a.t; p++) o += sc[p] / sum * vc[ulong(p % a.cap) * kv + ulong(g) * a.head_dim + d];
        out[ulong(h) * a.head_dim + d] = o;
    }
}

/* ------------------------------------------------------------------ router */

/* Sigmoid scores; top-k by score + bias (the lower index wins a tie), weights = chosen scores
 * normalized and scaled. A single thread: 128 experts, 8 picks. */
struct RouterArgs { uint experts, k; float scale; };
kernel void ink2_router(device float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device int *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                        constant RouterArgs &a [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    for (uint e = 0; e < a.experts; e++) logits[e] = 1.0f / (1.0f + exp(-logits[e]));
    float total = 0;
    for (uint k = 0; k < a.k; k++) {
        int best = -1;
        for (uint e = 0; e < a.experts; e++) {
            bool taken = false;
            for (uint j = 0; j < k; j++) taken = taken || ids[j] == int(e);
            if (!taken && (best < 0 || logits[e] + bias[e] > logits[best] + bias[best])) best = int(e);
        }
        ids[k] = best;
        total += weights[k] = logits[best];
    }
    for (uint k = 0; k < a.k; k++) weights[k] = weights[k] / (total + 1e-20f) * a.scale;
}

/* ------------------------------------------------------------------ prefill: dense GEMM */

/* Y[T, N] = X[T, K] . W[N, K]^T for a block of T tokens, on the Neural Accelerators (Metal 4
 * matmul2d, the pattern of qwen4's prefill GEMMs): a tile of GM tokens x GN outputs, K in GK-wide
 * steps. W is BF16 (or F32) widened to float in threadgroup memory and X is float, so every product
 * is exact and accumulates in FP32: FP32 operands, not half. The tile goes back through
 * threadgroup memory so partial tiles write only their valid elements. */
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define GM 32u
#define GN 64u
#define GK 32u
#define G_THREADS 128u
using Ink2Mm = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(GM, GN, GK, false, true, false,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<4>>;

struct GemmArgs { uint t, n, k, wtype, x_stride, y_stride; };   /* strides in floats */

kernel void ink2_gemm(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[GM * GK], ws[GN * GK], out[GM * GN];
    uint n0 = tg.x * GN, t0 = tg.y * GM;
    if (n0 >= a.n || t0 >= a.t) return;
    uint nt = min(GN, a.n - n0), mt = min(GM, a.t - t0);
    auto tx = tensor(xs, dextents<int32_t, 2>(GK, GM));
    auto tw = tensor(ws, dextents<int32_t, 2>(GK, GN));
    Ink2Mm mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < a.k; k0 += GK) {
        uint kc = min(GK, a.k - k0);
        for (uint i = tid; i < GM * GK; i += G_THREADS) {
            uint r = i / GK, c = i % GK;
            xs[i] = r < mt && c < kc ? x[ulong(t0 + r) * a.x_stride + k0 + c] : 0.0f;
        }
        for (uint i = tid; i < GN * GK; i += G_THREADS) {
            uint r = i / GK, c = i % GK;
            float v = 0.0f;
            if (r < nt && c < kc) {
                ulong at = ulong(n0 + r) * a.k + k0 + c;
                v = a.wtype == 30 ? bf16(((device const ushort *)w)[at]) : ((device const float *)w)[at];
            }
            ws[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(0, 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto to = tensor(out, dextents<int32_t, 2>(GN, GM));
    acc.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < GM * GN; i += G_THREADS) {
        uint r = i / GN, c = i % GN;
        if (r < mt && c < nt) y[ulong(t0 + r) * a.y_stride + n0 + c] = out[i];
    }
}

/* ------------------------------------------------------------------ prefill: routed experts */

/* Router for T tokens: one thread per token, the decode router's exact steps. */
struct RouterBatchArgs { uint t, experts, k; float scale; };
kernel void ink2_router_batch(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                              device int *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                              constant RouterBatchArgs &a [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if (t >= a.t) return;
    device const float *l = logits + ulong(t) * a.experts;
    device int *id = ids + ulong(t) * a.k;
    device float *wt = weights + ulong(t) * a.k;
    float total = 0;
    for (uint k = 0; k < a.k; k++) {
        int best = -1;
        float best_score = 0;
        for (uint e = 0; e < a.experts; e++) {
            bool taken = false;
            for (uint j = 0; j < k; j++) taken = taken || id[j] == int(e);
            float s = 1.0f / (1.0f + exp(-l[e]));
            if (!taken && (best < 0 || s + bias[e] > best_score + bias[best])) { best = int(e); best_score = s; }
        }
        id[k] = best;
        total += wt[k] = best_score;
    }
    for (uint k = 0; k < a.k; k++) wt[k] = wt[k] / (total + 1e-20f) * a.scale;
}

/* Pairs (token, slot) grouped by expert, in token order inside each expert (deterministic):
 * group[0..E] = row offsets, then for each tile size (64, 32, 16, 8) E+1 tile offsets,
 * order[row] = pair (t * k + slot), where[pair] = row. One threadgroup, a thread per expert. */
struct GroupArgs { uint pairs, experts, tile_rows; };

/* The tiles of 64, 32, 16 and 8 rows for an expert's n rows. A tile decodes its weights once, the
 * cost of ~7 rows, and computes its empty rows too (a 32-row tile costs 58 us, 10.5 + 1.5 per row):
 * so 64-row tiles while they fill, then 1 or 2 smaller ones. fixed: one size for all (tests). */
static inline uint4 tile_split(uint n, uint fixed) {
    if (fixed) return select(uint4(0), uint4((n + fixed - 1) / fixed), uint4(64, 32, 16, 8) == fixed);
    uint r = n % 64, after = r > 32 && r <= 48 ? r - 32 : r <= 16 ? r : 0;    /* rows left for a 16 or an 8 */
    return uint4(n / 64 + (r > 48), r > 16 && r <= 48, after > 8, after > 0 && after <= 8);
}
kernel void ink2_group(device const int *ids [[buffer(0)]], device uint *group [[buffer(1)]],
                       device uint *order [[buffer(2)]], device uint *where_ [[buffer(3)]],
                       constant GroupArgs &a [[buffer(4)]], uint e [[thread_position_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]]) {
    threadgroup uint count[512];
    device const packed_int4 *ids4 = (device const packed_int4 *)ids;      /* 4 pairs at a time, then the last ones */
    uint fours = a.pairs / 4;
    for (uint x = e; x < a.experts; x += nt) {
        uint4 n4 = 0;
        uint n = 0;
        for (uint p = 0; p < fours; p++) n4 += uint4(int4(ids4[p]) == int(x));
        for (uint p = 4 * fours; p < a.pairs; p++) n += ids[p] == int(x);
        count[x] = n + n4.x + n4.y + n4.z + n4.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint rows = 0, E1 = a.experts + 1;
        uint4 tiles = 0;
        for (uint x = 0; x <= a.experts; x++) {
            group[x] = rows;
            for (uint c = 0; c < 4; c++) group[(c + 1) * E1 + x] = tiles[c];
            if (x < a.experts) { rows += count[x]; tiles += tile_split(count[x], a.tile_rows); }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint x = e; x < a.experts; x += nt) {
        uint row = group[x];
        for (uint q = 0; q < fours; q++) {
            bool4 mine = int4(ids4[q]) == int(x);
            if (!any(mine)) continue;
            for (uint j = 0; j < 4; j++) if (mine[j]) { order[row] = 4 * q + j; where_[4 * q + j] = row; row++; }
        }
        for (uint p = 4 * fours; p < a.pairs; p++)
            if (ids[p] == int(x)) { order[row] = p; where_[p] = row; row++; }
    }
}

/* Decode 32 consecutive weights (chunk j of a row) to float, without the NVFP4 per-expert factor
 * (applied to the output, as the CPU path does). NVFP4: 64-value ggml blocks of 4 UE4M3 scales and
 * 32 bytes, element q of a 16-value sub-block in byte q % 8, low nibble for q < 8. MXFP8: a block. */
static inline float4 e4m3x4(uchar4 code) {                   /* e4m3 of four codes, the same bits */
    uint4 c = uint4(code), e = (c >> 3) & 15u, m = c & 7u;
    float4 v = select(as_type<float4>(((e + 120u) << 23) | (m << 20)), float4(m) * 0x1p-9f, e == 0u);
    return as_type<float4>(as_type<uint4>(v) | ((c & 0x80u) << 24));
}
static inline float4 e2m1_bytes(uint q, uint shift) {        /* one nibble of each of the 4 bytes of q */
    q >>= shift;
    return float4(E2M1[q & 15], E2M1[(q >> 8) & 15], E2M1[(q >> 16) & 15], E2M1[(q >> 24) & 15]);
}
static inline void decode32(device const uchar *row, uint type, uint j, threadgroup float *dst) {
    threadgroup float4 *d4 = (threadgroup float4 *)dst;
    if (type == INK2_NVFP4) {
        device const uchar *blk = row + ulong(j / 2) * 36;
        for (uint h = 0; h < 2; h++) {
            uint s = 2 * (j % 2) + h;
            float d = e4m3(blk[s]);
            uint2 q = *(device const uint2 *)(blk + 4 + 8 * s);
            d4[4 * h] = e2m1_bytes(q.x, 0) * d;
            d4[4 * h + 1] = e2m1_bytes(q.y, 0) * d;
            d4[4 * h + 2] = e2m1_bytes(q.x, 4) * d;
            d4[4 * h + 3] = e2m1_bytes(q.y, 4) * d;
        }
    } else {
        device const uchar *blk = row + ulong(j) * 33;
        float sc = exp2(float(blk[0]) - 127.0f);
        for (uint i = 0; i < 8; i++) d4[i] = e4m3x4(uchar4(*(device const packed_uchar4 *)(blk + 1 + 4 * i))) * sc;
    }
}

struct ExpertGemmArgs { uint type, n, k, experts, tile_rows; ulong expert_bytes; float gate_softcap, up_softcap; };

template <uint M>
using Ink2MmM = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(M, GN, GK, false, true, false,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<4>>;
#define SMEM_MAX(a, b) ((a) > (b) ? (a) : (b))

/* out[t, :] = sum over the token's k slots, in slot order, of weight * y[where[t*k + slot], :] */
struct CombineArgs { uint t, n, k; };
kernel void ink2_expert_combine(device const float *y [[buffer(0)]], device const uint *where_ [[buffer(1)]],
                                device const float *weights [[buffer(2)]], device float *out [[buffer(3)]],
                                constant CombineArgs &a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    uint c = g.x, t = g.y;
    if (c >= a.n || t >= a.t) return;
    float total = 0;
    for (uint s = 0; s < a.k; s++) total += weights[t * a.k + s] * y[ulong(where_[t * a.k + s]) * a.n + c];
    out[ulong(t) * a.n + c] = total;
}

/* ------------------------------------------------------------------ T-generic ops (decode is T = 1) */

/* y = rms(x) (* w) for T rows with their own strides (the message gate writes two halves of a row) */
struct RmsTArgs { uint n, wtype, rows, x_stride, y_stride; float eps; };
kernel void ink2_rms_t(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device float *y [[buffer(2)]],
                       constant RmsTArgs &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    if (row >= a.rows) return;
    device const float *xr = x + ulong(row) * a.x_stride;
    device float *yr = y + ulong(row) * a.y_stride;
    float ss = 0;
    for (uint i = tid; i < a.n; i += nt) ss += xr[i] * xr[i];
    float inv = 1.0f / sqrt(tg_sum(ss, tmp, tid, nt) / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += nt) {
        float v = xr[i] * inv;
        yr[i] = a.wtype == 0 ? v : v * (a.wtype == 30 ? bf16(((device const ushort *)w)[i]) : ((device const float *)w)[i]);
    }
}

/* Per head: scale (BF16 [heads, d]), clip to `threshold`, then the log scaling of the full layers
 * at the row's position: tau = 1 + alpha * log(max((pos + 1) / floor, 1)). rows = T * heads. */
struct ClipTArgs { uint d, heads, has_scale, log_scale, pos0, log_floor; float threshold, log_alpha; };
kernel void ink2_head_clip_t(device float *x [[buffer(0)]], device const ushort *scale [[buffer(1)]],
                             constant ClipTArgs &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device float *xr = x + ulong(row) * a.d;
    uint h = row % a.heads, pos = a.pos0 + row / a.heads;
    float ss = 0;
    for (uint i = tid; i < a.d; i += nt) {
        float v = a.has_scale ? xr[i] * bf16(scale[ulong(h) * a.d + i]) : xr[i];
        ss += v * v;
    }
    float s = a.threshold / (sqrt(tg_sum(ss, tmp, tid, nt)) + 1e-6f);
    float r = float(pos + 1) / float(a.log_floor);
    float tau = a.log_scale ? 1.0f + a.log_alpha * log(r > 1.0f ? r : 1.0f) : 1.0f;
    for (uint i = tid; i < a.d; i += nt) {
        float v = a.has_scale ? xr[i] * bf16(scale[ulong(h) * a.d + i]) : xr[i];
        if (s < 1.0f) v *= s;
        xr[i] = v * tau;
    }
}

/* Keys / values just written into the cache, per (token, kv head): L2 clip (keys, mode 0) or
 * RMS (values, mode 1). Rows sit at ring positions (pos0 + t) % cap. */
struct KvPostArgs { uint kv_heads, head_dim, pos0, cap, mode; float threshold, eps; };
kernel void ink2_kv_post(device float *cache [[buffer(0)]], constant KvPostArgs &a [[buffer(1)]],
                         uint2 g [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 nt2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float tmp[32];
    uint h = g.x, t = g.y;
    device float *xr = cache + ulong((a.pos0 + t) % a.cap) * a.kv_heads * a.head_dim + ulong(h) * a.head_dim;
    float ss = 0;
    for (uint i = tid; i < a.head_dim; i += nt) ss += xr[i] * xr[i];
    float total = tg_sum(ss, tmp, tid, nt);
    if (a.mode == 0) {
        float s = a.threshold / (sqrt(total) + 1e-6f);
        if (s < 1.0f) for (uint i = tid; i < a.head_dim; i += nt) xr[i] *= s;
    } else {
        float inv = 1.0f / sqrt(total / float(a.head_dim) + a.eps);
        for (uint i = tid; i < a.head_dim; i += nt) xr[i] *= inv;
    }
}

/* Attention over depth for T tokens: state s of token t at act + off[s] + t * n (every state is a
 * [T, n] region of the activation buffer); out[q] of token t at out + q * q_stride + t * n.
 * Grid: (queries, T). */
struct DepthTArgs { uint n, ns, q_stride; uint off[INK2_MAX_STATES]; };
kernel void ink2_depth_t(device const float *queries [[buffer(0)]], device const float *act [[buffer(1)]],
                         device float *out [[buffer(2)]], constant DepthTArgs &a [[buffer(3)]],
                         uint2 g [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                         uint2 nt2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float tmp[32], inv[INK2_MAX_STATES], p[INK2_MAX_STATES];
    uint q = g.x, t = g.y;
    device const float *qv = queries + ulong(q) * a.n;
    for (uint s = 0; s < a.ns; s++) {
        device const float *st = act + a.off[s] + ulong(t) * a.n;
        float ss = 0;
        for (uint i = tid; i < a.n; i += nt) ss += st[i] * st[i];
        float r = 1.0f / sqrt(tg_sum(ss, tmp, tid, nt) / float(a.n) + 1e-6f);
        float dot = 0;
        for (uint i = tid; i < a.n; i += nt) dot += qv[i] * (st[i] * r);
        dot = tg_sum(dot, tmp, tid, nt);
        if (tid == 0) { inv[s] = r; p[s] = dot / sqrt(float(a.n)); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY, sum = 0;
    for (uint s = 0; s < a.ns; s++) mx = max(mx, p[s]);
    for (uint s = 0; s < a.ns; s++) sum += exp(p[s] - mx);
    device float *o = out + ulong(q) * a.q_stride + ulong(t) * a.n;
    for (uint i = tid; i < a.n; i += nt) {
        float acc = 0;
        for (uint s = 0; s < a.ns; s++) acc += exp(p[s] - mx) / sum * (act[a.off[s] + ulong(t) * a.n + i] * inv[s]);
        o[i] = acc;
    }
}

/* The decode version (one token): one simdgroup scores one state in a single pass (q . (r s) =
 * r (q . s), so the sum of squares and the query dot share the loads) and the states are scored in
 * parallel; ink2_depth_t walks them in series with two threadgroup reductions each. Short-prompt
 * decode 35.3 -> 36.2 tok/s (5 alternating pairs, 2026-11-30). n is a multiple of 64 (ink2_config.c)
 * and every state 64-float aligned.
 * Decode only: on average it is as accurate as ink2_depth_t (router logits of the 1100-token golden
 * against FP64: median error 8.2e-6 for both), but in prefill its rounding flips a near tie of the
 * router (layer 18, token 1041, FP64 margin 9.4e-5) and 3 of the 4 gated positions exceed 1e-3. */
kernel void ink2_depth1(device const float *queries [[buffer(0)]], device const float *act [[buffer(1)]],
                        device float *out [[buffer(2)]], constant DepthTArgs &a [[buffer(3)]],
                        uint2 g [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                        uint2 nt2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x, nt = nt2.x, lane = tid & 31, nsg = (nt + 31) / 32, n4 = a.n / 4;
    threadgroup float p[INK2_MAX_STATES], inv[INK2_MAX_STATES], coef[INK2_MAX_STATES];
    uint q = g.x, t = g.y;
    device const float4 *qv = (device const float4 *)(queries + ulong(q) * a.n);
    for (uint s = tid >> 5; s < a.ns; s += nsg) {
        device const float4 *st = (device const float4 *)(act + a.off[s] + ulong(t) * a.n);
        float ss = 0, qd = 0;
        for (uint i = lane; i < n4; i += 32) { float4 v = st[i]; ss += dot(v, v); qd += dot(qv[i], v); }
        ss = simd_sum(ss);
        qd = simd_sum(qd);
        float r = 1.0f / sqrt(ss / float(a.n) + 1e-6f);
        if (lane == 0) { inv[s] = r; p[s] = qd * r / sqrt(float(a.n)); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.ns) {
        float mx = -INFINITY, sum = 0;
        for (uint s = 0; s < a.ns; s++) mx = max(mx, p[s]);
        for (uint s = 0; s < a.ns; s++) sum += exp(p[s] - mx);
        coef[tid] = exp(p[tid] - mx) / sum * inv[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float4 *o = (device float4 *)(out + ulong(q) * a.q_stride + ulong(t) * a.n);
    for (uint i = tid; i < n4; i += nt) {
        float4 acc = 0;
        for (uint s = 0; s < a.ns; s++) acc += coef[s] * ((device const float4 *)(act + a.off[s] + ulong(t) * a.n))[i];
        o[i] = acc;
    }
}

/* Short convolutions over T tokens, one thread per channel and CONV_T tokens, walked in order with the
 * previous taps-1 inputs (at most 8 taps): rows of x, or the history before the block. Only the
 * first tokens' threads touch the history: they read it, then write the block's last inputs. Static (w BF16 [C, taps], last tap = current
 * token) or dynamic (stat BF16 [taps, C], tap 0 = current, plus dyn [T, kv_heads, taps]). The
 * output row of token t is out + t * out_stride, or the cache ring row (pos0 + t) % cap. add: plus
 * the row of `base` (strided as out), the residual sum that follows the post convs.
 * LOG (ink2_conv_log, for ink2_gpu_rows, at most CONV_T tokens): the old history and then the T inputs
 * also go to `log` [taps - 1 + T, C], oldest first. After n of the tokens the history is its rows
 * n .. n + taps - 2, so any number of them can be taken back. Plain decode and prefill compile
 * without it. */
#define CONV_T 64u
struct ConvTArgs { uint C, taps, head_dim, t, x_stride, out_stride, ring, pos0, cap, dynamic, dyn_stride, add; };
template <bool LOG>
static inline void conv_impl(device const ushort *w, device const float *dyn, device float *hist, device const float *x,
                             device float *out, device const float *base, device float *log, constant ConvTArgs &a, uint2 g) {
    uint ch = g.x, t0 = g.y * CONV_T;
    if (ch >= a.C) return;
    float past[8], before[8];                        /* past[j]: input j+1 tokens back */
    for (uint j = 0; j + 1 < a.taps; j++)
        past[j] = before[j] = t0 ? x[ulong(t0 - 1 - j) * a.x_stride + ch] : hist[ulong(a.taps - 2 - j) * a.C + ch];
    if (LOG) for (uint r = 0; r + 1 < a.taps; r++) log[ulong(r) * a.C + ch] = hist[ulong(r) * a.C + ch];
    float sc = a.dynamic ? 1.0f / sqrt(float(2 * a.taps + 1)) : 1.0f / sqrt(float(a.taps + 1));
    for (uint t = t0; t < min(t0 + CONV_T, a.t); t++) {
        float xv = x[ulong(t) * a.x_stride + ch], acc;
        if (LOG) log[ulong(a.taps - 1 + t) * a.C + ch] = xv;
        if (a.dynamic) {
            device const float *d = dyn + ulong(t) * a.dyn_stride + ulong(ch / a.head_dim) * a.taps;
            acc = (bf16(w[ch]) + d[0]) * xv;
            for (uint lag = 1; lag < a.taps; lag++) acc += (bf16(w[ulong(lag) * a.C + ch]) + d[lag]) * past[lag - 1];
        } else {
            acc = bf16(w[ulong(ch) * a.taps + a.taps - 1]) * xv;
            for (uint j = 0; j + 1 < a.taps; j++) acc += bf16(w[ulong(ch) * a.taps + j]) * past[a.taps - 2 - j];
        }
        ulong row = a.ring ? ulong((a.pos0 + t) % a.cap) : ulong(t);
        float v = (acc + xv) * sc;
        out[row * a.out_stride + ch] = a.add ? base[row * a.out_stride + ch] + v : v;
        for (uint j = a.taps - 2; j > 0; j--) past[j] = past[j - 1];
        past[0] = xv;
    }
    if (!t0)
        for (uint j = 0; j + 1 < a.taps; j++)
            hist[ulong(a.taps - 2 - j) * a.C + ch] = j < a.t ? x[ulong(a.t - 1 - j) * a.x_stride + ch] : before[j - a.t];
}

kernel void ink2_conv_t(device const ushort *w [[buffer(0)]], device const float *dyn [[buffer(1)]],
                        device float *hist [[buffer(2)]], device const float *x [[buffer(3)]],
                        device float *out [[buffer(4)]], device const float *base [[buffer(5)]],
                        constant ConvTArgs &a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    conv_impl<false>(w, dyn, hist, x, out, base, nullptr, a, g);
}
kernel void ink2_conv_log(device const ushort *w [[buffer(0)]], device const float *dyn [[buffer(1)]],
                          device float *hist [[buffer(2)]], device const float *x [[buffer(3)]],
                          device float *out [[buffer(4)]], device const float *base [[buffer(5)]],
                          device float *log [[buffer(6)]], constant ConvTArgs &a [[buffer(7)]],
                          uint2 g [[thread_position_in_grid]]) {
    conv_impl<true>(w, dyn, hist, x, out, base, log, a, g);
}

/* Blocked attention: one threadgroup per (head, token), head_dim threads. Keys lo..pos of the token
 * (pos = pos0 + t; the cache holds the whole block, a ring of capacity >= window + T in sliding
 * layers), 64 at a time with an online softmax that starts from the sink (logit sink, value 0);
 * the relative bias rel[t, h] . bank[:, dist] is formed on the fly. */
#define ATT_CHUNK 64u
struct AttnTArgs { uint heads, kv_heads, head_dim, pos0, window, full, cap, extent, rel_dim; };
kernel void ink2_attend_t(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                          device const float *vc [[buffer(2)]], device const float *rel [[buffer(3)]],
                          device const ushort *bank [[buffer(4)]], device const float *sink [[buffer(5)]],
                          device float *out [[buffer(6)]], constant AttnTArgs &a [[buffer(7)]],
                          uint2 g [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                          uint2 nt2 [[threads_per_threadgroup]]) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float qs[256], rs[64], ps[ATT_CHUNK];
    uint h = g.x, t = g.y, pos = a.pos0 + t, grp = h / (a.heads / a.kv_heads), kv = a.kv_heads * a.head_dim;
    uint lo = a.full ? 0 : (pos + 1 > a.window ? pos + 1 - a.window : 0);
    device const float *qh = q + (ulong(t) * a.heads + h) * a.head_dim;
    for (uint i = tid; i < a.head_dim; i += nt) qs[i] = qh[i];
    for (uint i = tid; i < a.rel_dim; i += nt) rs[i] = rel[(ulong(t) * a.heads + h) * a.rel_dim + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(float(a.head_dim));
    float m = sink[ulong(t) * a.heads + h], l = 1.0f, o = 0.0f;   /* the sink: exp(sink - m) = 1, value 0 */
    for (uint c0 = lo; c0 <= pos; c0 += ATT_CHUNK) {
        uint nk = min(ATT_CHUNK, pos + 1 - c0);
        for (uint j = tid; j < nk; j += nt) {     /* head_dim threads may be fewer than the chunk's keys */
            uint p = c0 + j, dist = pos - p;
            device const float *kp = kc + ulong(p % a.cap) * kv + ulong(grp) * a.head_dim;
            float dot = 0;
            for (uint d = 0; d < a.head_dim; d++) dot += qs[d] * kp[d];
            float bias = 0;
            if (dist < a.extent) for (uint i = 0; i < a.rel_dim; i++) bias += rs[i] * bf16(bank[ulong(i) * a.extent + dist]);
            ps[j] = dot * inv + bias;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float cm = m;
        for (uint j = 0; j < nk; j++) cm = max(cm, ps[j]);
        float scale = exp(m - cm), cl = l * scale;
        float co = o * scale;
        for (uint j = 0; j < nk; j++) {
            float e = exp(ps[j] - cm);
            cl += e;
            if (tid < a.head_dim) co += e * vc[ulong((c0 + j) % a.cap) * kv + ulong(grp) * a.head_dim + tid];
        }
        m = cm; l = cl; o = co;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < a.head_dim) out[(ulong(t) * a.heads + h) * a.head_dim + tid] = o / l;
}

/* T embedding rows (BF16 table) widened to float */
kernel void ink2_embed_t(device const ushort *table [[buffer(0)]], device const int *tokens [[buffer(1)]],
                         device float *out [[buffer(2)]], constant VecArgs &a [[buffer(3)]],
                         uint2 g [[thread_position_in_grid]]) {
    if (g.x < a.n) out[ulong(g.y) * a.n + g.x] = bf16(table[ulong(tokens[g.y]) * a.n + g.x]);
}

/* ------------------------------------------------------------------ prefill: attention on the Neural Accelerators */

/* One head x a tile of AQ tokens per threadgroup, keys in chunks of 64, in two passes so no
 * accumulator needs rescaling inside the cooperative tensors (whose element -> row map is not
 * exposed): pass 1 forms S = Q K^T with matmul2d (FP32 operands), adds the relative bias, masks,
 * keeps each row's max and sum (starting from the sink: logit sink, value 0) and writes S to
 * `scores`; pass 2 reads S back (or forms it again past the keys that fit), P = exp(S - max) / sum,
 * and accumulates O = P V with matmul2d. The softmax and the bias run on the threads, 4 per row.
 * Whole, contiguous chunks of keys and values are read in place; the others go through `kvs` (8 KB:
 * more threadgroup memory makes the kernel slower). head_dim <= 128 is
 * staged 64 dims at a time (zero-padded), so 16-wide fixture heads take the same path. */
#define AQ 32u
#define AK 64u
using Ink2MmNT = mpp::tensor_ops::matmul2d<      /* right operand stored [k][n]: V as [key][dim] */
    mpp::tensor_ops::matmul2d_descriptor(AQ, AK, 32, false, false, false,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<4>>;
using Ink2MmQK = mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(AQ, AK, 32, false, true, false,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroups<4>>;

/* t_first: the dispatch's first token; stride: the keys (from the tile's first, a multiple of AK)
 * whose scores each row keeps; the others' are formed again in pass 2 */
struct AttnMmArgs { uint heads, kv_heads, head_dim, pos0, window, full, cap, extent, rel_dim, t, t_first, stride; };

static inline float4 bf16x4(ushort4 v) { return as_type<float4>(uint4(v) << 16); }

/* S tile [AQ][AK] of keys c0.. against the tile's queries into sp (scale, bias and mask applied) */
static inline void ink2_scores(device const float *q, device const float *kc, device const ushort *bank,
                               constant AttnMmArgs &a, uint h, uint t0, uint mt, uint c0, uint nk,
                               threadgroup float *kvs, threadgroup float *sp, threadgroup const float *rel_s, uint tid) {
    uint grp = h / (a.heads / a.kv_heads), kv = a.kv_heads * a.head_dim;
    auto tq = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *)(q + (ulong(t0) * a.heads + h) * a.head_dim), dextents<int32_t, 2>(int(a.head_dim), int(mt)),
        array<int32_t, 2>({1, int(a.heads * a.head_dim)}));
    auto ts = tensor(sp, dextents<int32_t, 2>(AK, AQ));
    Ink2MmQK mm;
    if (nk == AK && c0 % a.cap + AK <= a.cap && a.head_dim % 32 == 0) {   /* whole, contiguous keys: read in place */
        auto tk = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            (device float *)(kc + ulong(c0 % a.cap) * kv + ulong(grp) * a.head_dim), dextents<int32_t, 2>(int(a.head_dim), AK),
            array<int32_t, 2>({1, int(kv)}));
        auto acc = mm.get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (uint kk = 0; kk < a.head_dim; kk += 32) {
            auto sq = tq.slice(int(kk), 0);
            auto sk = tk.slice(int(kk), 0);
            mm.run(sq, sk, acc);
        }
        acc.store(ts);
    } else {
    auto tk = tensor(kvs, dextents<int32_t, 2>(32, AK));
    auto acc = mm.get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint d0 = 0; d0 < a.head_dim; d0 += 32) {
        for (uint i = tid; i < AK * 32; i += 128) {
            uint r = i / 32, c = i % 32;
            kvs[i] = r < nk && d0 + c < a.head_dim ? kc[ulong((c0 + r) % a.cap) * kv + ulong(grp) * a.head_dim + d0 + c] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sq = tq.slice(int(d0), 0);
        auto sk = tk.slice(0, 0);
        mm.run(sq, sk, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(ts);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* 4 threads per row: scale, relative bias for distances < extent, causal / window mask */
    uint r = tid / 4, part = tid % 4, pos = a.pos0 + t0 + r;
    float inv = 1.0f / sqrt(float(a.head_dim));
    for (uint four = part; four < AK / 4; four += 4) {          /* 4 keys at a time, where they are all visible */
        uint col = 4 * four, p = c0 + col;
        bool all = r < mt && col + 4 <= nk && p + 3 <= pos && (a.full || p + a.window > pos);
        if (all && (pos - p < a.extent || pos - p - 3 >= a.extent)) {
            float4 bias = 0;
            if (pos - p < a.extent)
                for (uint i = 0; i < a.rel_dim; i++)
                    bias += rel_s[r * a.rel_dim + i] * bf16x4(ushort4(*(device const packed_ushort4 *)(bank + ulong(i) * a.extent + pos - p - 3)).wzyx);
            threadgroup float4 *s4 = (threadgroup float4 *)(sp + r * AK + col);
            *s4 = *s4 * inv + bias;
            continue;
        }
        for (uint j = 0; j < 4; j++, col++, p++) {
        bool ok = r < mt && col < nk && p <= pos && (a.full || p + a.window > pos);
        float s = -INFINITY;
        if (ok) {
            uint dist = pos - p;
            float bias = 0;
            if (dist < a.extent) for (uint i = 0; i < a.rel_dim; i++) bias += rel_s[r * a.rel_dim + i] * bf16(bank[ulong(i) * a.extent + dist]);
            s = sp[r * AK + col] * inv + bias;
        }
        sp[r * AK + col] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void ink2_attend_mm(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                           device const float *vc [[buffer(2)]], device const float *rel [[buffer(3)]],
                           device const ushort *bank [[buffer(4)]], device const float *sink [[buffer(5)]],
                           device float *out [[buffer(6)]], device float4 *scores [[buffer(7)]],
                           constant AttnMmArgs &a [[buffer(8)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]) {
    threadgroup float4 sp4[AQ * AK / 4];
    threadgroup float kvs[AK * 32], rel_s[AQ * 16], row_m[AQ], row_l[AQ];
    threadgroup float *sp = (threadgroup float *)sp4;
    uint tid = tid2.x, h = tg.x, t0 = a.t_first + tg.y * AQ;
    if (t0 >= a.t) return;
    device float4 *kept = scores + (ulong(tg.y) * a.heads + h) * AQ * a.stride / 4;   /* this tile's, chunk by chunk */
    uint mt = min(AQ, a.t - t0), grp = h / (a.heads / a.kv_heads), kv = a.kv_heads * a.head_dim;
    uint first = a.pos0 + t0, last = first + mt - 1;
    uint lo = a.full ? 0 : (first + 1 > a.window ? first + 1 - a.window : 0);
    for (uint i = tid; i < AQ * a.rel_dim; i += 128) {
        uint r = i / a.rel_dim, d = i % a.rel_dim;
        rel_s[i] = r < mt ? rel[(ulong(t0 + r) * a.heads + h) * a.rel_dim + d] : 0.0f;
    }
    if (tid < AQ) { row_m[tid] = tid < mt ? sink[ulong(t0 + tid) * a.heads + h] : 0.0f; row_l[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = tid / 4, part = tid % 4;
    /* pass 1: row max and sum */
    for (uint c0 = lo; c0 <= last; c0 += AK) {
        uint nk = min(AK, last + 1 - c0);
        ink2_scores(q, kc, bank, a, h, t0, mt, c0, nk, kvs, sp, rel_s, tid);
        if (c0 - lo < a.stride)
            for (uint i = tid; i < AQ * AK / 4; i += 128) kept[ulong(c0 - lo) * AQ / 4 + i] = sp4[i];
        float cm = -INFINITY;
        for (uint col = part; col < AK; col += 4) cm = max(cm, sp[r * AK + col]);
        cm = max(cm, simd_shuffle_xor(cm, 1));
        cm = max(cm, simd_shuffle_xor(cm, 2));
        float m_old = row_m[r], m_new = max(m_old, cm), sum = 0;
        for (uint col = part; col < AK; col += 4) sum += exp(sp[r * AK + col] - m_new);
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) { row_l[r] = row_l[r] * exp(m_old - m_new) + sum; row_m[r] = m_new; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* pass 2: O = P V, P normalized with the final max and sum */
    auto tp = tensor(sp, dextents<int32_t, 2>(AK, AQ));
    auto tv = tensor(kvs, dextents<int32_t, 2>(64, 32));
    Ink2MmNT mm;
    auto o0 = mm.get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    auto o1 = mm.get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    for (uint16_t i = 0; i < o0.get_capacity(); i++) if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; }
    for (uint c0 = lo; c0 <= last; c0 += AK) {
        uint nk = min(AK, last + 1 - c0);
        if (c0 - lo < a.stride) {
            for (uint i = tid; i < AQ * AK / 4; i += 128) sp4[i] = kept[ulong(c0 - lo) * AQ / 4 + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else ink2_scores(q, kc, bank, a, h, t0, mt, c0, nk, kvs, sp, rel_s, tid);
        float m = row_m[r], inv_l = 1.0f / row_l[r];
        for (uint col = part; col < AK; col += 4) sp[r * AK + col] = exp(sp[r * AK + col] - m) * inv_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool whole = nk == AK && c0 % a.cap + AK <= a.cap && a.head_dim % 64 == 0;
        auto dv = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            (device float *)(vc + ulong(c0 % a.cap) * kv + ulong(grp) * a.head_dim), dextents<int32_t, 2>(int(a.head_dim), AK),
            array<int32_t, 2>({1, int(kv)}));
        for (uint d0 = 0; d0 < a.head_dim; d0 += 64)
            for (uint kk = 0; kk < AK; kk += 32) {
                auto spp = tp.slice(int(kk), 0);
                if (whole) {
                    auto svv = dv.slice(int(d0), int(kk));
                    if (d0 == 0) mm.run(spp, svv, o0); else mm.run(spp, svv, o1);
                    continue;
                }
                for (uint i = tid; i < 32 * 64; i += 128) {
                    uint kr = kk + i / 64, c = i % 64;
                    kvs[i] = kr < nk && d0 + c < a.head_dim ? vc[ulong((c0 + kr) % a.cap) * kv + ulong(grp) * a.head_dim + d0 + c] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto svv = tv.slice(0, 0);
                if (d0 == 0) mm.run(spp, svv, o0); else mm.run(spp, svv, o1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* O through threadgroup memory (sp is free now), valid rows and dims only */
    for (uint d0 = 0; d0 < a.head_dim; d0 += 64) {
        auto to = tensor(sp, dextents<int32_t, 2>(64, AQ));
        if (d0 == 0) o0.store(to); else o1.store(to);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < AQ * 64; i += 128) {
            uint rr = i / 64, c = i % 64;
            if (rr < mt && d0 + c < a.head_dim) out[(ulong(t0 + rr) * a.heads + h) * a.head_dim + d0 + c] = sp[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Y[T, N] = X[T, K] . W[N, K]^T in tiles of M tokens, with 4-wide loads when the shapes allow them (K
 * a multiple of 4, full K steps): same products and K order as ink2_gemm, so the same bits. */
template <uint M>
static inline void gemm_impl(device const uchar *w, device const float *x, device float *y, constant GemmArgs &a,
                             uint2 tg, uint tid, threadgroup float *smem) {
    threadgroup float *xs = smem, *ws = smem + M * GK;          /* staging; then the output tile */
    uint n0 = tg.x * GN, t0 = tg.y * M;
    if (n0 >= a.n || t0 >= a.t) return;
    uint nt = min(GN, a.n - n0), mt = min(M, a.t - t0);
    bool vec = a.k % 4 == 0 && a.x_stride % 4 == 0;
    auto tx = tensor(xs, dextents<int32_t, 2>(GK, M));
    auto tw = tensor(ws, dextents<int32_t, 2>(GK, GN));
    Ink2MmM<M> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < a.k; k0 += GK) {
        uint kc = min(GK, a.k - k0);
        if (vec && kc == GK) {
            for (uint i = tid; i < M * GK / 4; i += G_THREADS) {
                uint r = i / (GK / 4), c = (i % (GK / 4)) * 4;
                float4 v = r < mt ? *(device const float4 *)(x + ulong(t0 + r) * a.x_stride + k0 + c) : float4(0.0f);
                *(threadgroup float4 *)(xs + r * GK + c) = v;
            }
            for (uint i = tid; i < GN * GK / 4; i += G_THREADS) {
                uint r = i / (GK / 4), c = (i % (GK / 4)) * 4;
                float4 v = float4(0.0f);
                if (r < nt) {
                    ulong at = ulong(n0 + r) * a.k + k0 + c;
                    if (a.wtype == 30) {
                        ushort4 b = *(device const ushort4 *)((device const ushort *)w + at);
                        v = float4(bf16(b.x), bf16(b.y), bf16(b.z), bf16(b.w));
                    } else v = *(device const float4 *)((device const float *)w + at);
                }
                *(threadgroup float4 *)(ws + r * GK + c) = v;
            }
        } else {
            for (uint i = tid; i < M * GK; i += G_THREADS) {
                uint r = i / GK, c = i % GK;
                xs[i] = r < mt && c < kc ? x[ulong(t0 + r) * a.x_stride + k0 + c] : 0.0f;
            }
            for (uint i = tid; i < GN * GK; i += G_THREADS) {
                uint r = i / GK, c = i % GK;
                float v = 0.0f;
                if (r < nt && c < kc) {
                    ulong at = ulong(n0 + r) * a.k + k0 + c;
                    v = a.wtype == 30 ? bf16(((device const ushort *)w)[at]) : ((device const float *)w)[at];
                }
                ws[i] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(0, 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto to = tensor(smem, dextents<int32_t, 2>(GN, M));
    acc.store(to);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < M * GN; i += G_THREADS) {
        uint r = i / GN, c = i % GN;
        if (r < mt && c < nt) y[ulong(t0 + r) * a.y_stride + n0 + c] = smem[i];
    }
}
#define GEMM_KERNEL(name, M)                                                                                        \
kernel void name(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                         \
                 device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],                                \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {            \
    threadgroup float smem[SMEM_MAX((M) * GK + GN * GK, (M) * GN)];                                                \
    gemm_impl<M>(w, x, y, a, tg, tid, smem);                                                                       \
}
GEMM_KERNEL(ink2_gemm64, 64)
GEMM_KERNEL(ink2_gemm16, 16)

/* The same tile for K a multiple of GK: the unit reads x and writes y in device memory, so only the
 * weight tile is staged (8 KB, not 16): the same products in the same order, the same bits. */
static inline tensor<device float, dextents<int32_t, 2>, tensor_inline> rows_at(device const float *p, uint cols, uint rows, uint stride) {
    return tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *)p, dextents<int32_t, 2>(int(cols), int(rows)), array<int32_t, 2>({1, int(stride)}));
}
template <uint M>
static inline void gemm_direct(device const uchar *w, device const float *x, device float *y, constant GemmArgs &a,
                               uint2 tg, uint tid, threadgroup float4 *ws4) {
    uint n0 = tg.x * GN, t0 = tg.y * M;
    if (n0 >= a.n || t0 >= a.t) return;
    uint nt = min(GN, a.n - n0), mt = min(M, a.t - t0);
    auto tx = rows_at(x + ulong(t0) * a.x_stride, a.k, mt, a.x_stride);
    auto ty = rows_at(y + ulong(t0) * a.y_stride + n0, nt, mt, a.y_stride);
    auto tw = tensor((threadgroup float *)ws4, dextents<int32_t, 2>(GK, GN));
    Ink2MmM<M> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < a.k; k0 += GK) {
        for (uint i = tid; i < GN * GK / 4; i += G_THREADS) {
            uint r = i / (GK / 4), c = (i % (GK / 4)) * 4;
            float4 v = float4(0.0f);
            if (r < nt) {
                ulong at = ulong(n0 + r) * a.k + k0 + c;
                if (a.wtype == 30) v = bf16x4(*(device const ushort4 *)((device const ushort *)w + at));
                else v = *(device const float4 *)((device const float *)w + at);
            }
            ws4[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(k0), 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto sy = ty.slice(0, 0);
    acc.store(sy);
}
#define GEMM_DIRECT(name, M)                                                                                        \
kernel void name(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],                         \
                 device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],                                \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {            \
    threadgroup float4 ws[GN * GK / 4];                                                                            \
    gemm_direct<M>(w, x, y, a, tg, tid, ws);                                                                       \
}
GEMM_DIRECT(ink2_gemm64d, 64)
GEMM_DIRECT(ink2_gemm16d, 16)

/* The grouped experts, in the same way (K is always a multiple of GK: the formats' blocks are). Their
 * rows of x are contiguous (`down`: they are; gate+up: ink2_gather puts them in group order), only
 * weights are staged, and the activation and the NVFP4 factor run on the accumulators' registers
 * (elements of gate and up at the same index are the same output). Rows past a tile's last pair are
 * never read nor written. One kernel per tile size, over that size's list of tiles. */
kernel void ink2_gather(device const float4 *x [[buffer(0)]], device const uint *order [[buffer(1)]],
                        device float4 *out [[buffer(2)]], constant CombineArgs &a [[buffer(3)]],   /* t: pairs, n: floats, k: slots */
                        uint2 g [[thread_position_in_grid]]) {
    out[ulong(g.y) * (a.n / 4) + g.x] = x[ulong(order[g.y] / a.k) * (a.n / 4) + g.x];
}
struct TileAt { uint e, r0, mt; };                  /* tile ti of those of M rows; mt = 0: past the last one */
template <uint M>
static inline TileAt tile_at(device const uint *group, uint experts, uint fixed, uint ti) {
    uint c = M == 64 ? 0 : M == 32 ? 1 : M == 16 ? 2 : 3;
    device const uint *first = group + (c + 1) * (experts + 1);
    if (ti >= first[experts]) return {0, 0, 0};
    uint lo = 0, hi = experts;
    while (hi - lo > 1) { uint mid = (lo + hi) / 2; if (first[mid] <= ti) lo = mid; else hi = mid; }
    uint4 larger = tile_split(group[lo + 1] - group[lo], fixed) * uint4(64, 32, 16, 8);   /* rows the larger tiles took */
    uint r0 = group[lo] + (ti - first[lo]) * M;
    for (uint j = 0; j < c; j++) r0 += larger[j];
    return {lo, r0, min(M, group[lo + 1] - r0)};
}
template <uint M>
static inline void gate_up_direct(device const uchar *w, device const float *factor, device const uint *group,
                                  device const float *x, device float *act, constant ExpertGemmArgs &a, uint2 tg,
                                  uint tid, threadgroup float4 *ws4) {
    threadgroup float *ws = (threadgroup float *)ws4;
    uint half_n = a.n / 2, n0 = tg.x * GN;
    TileAt t = tile_at<M>(group, a.experts, a.tile_rows, tg.y);
    if (!t.mt || n0 >= half_n) return;
    uint nt = min(GN, half_n - n0);
    ulong rb = row_bytes(a.type, a.k);
    device const uchar *base = w + ulong(t.e) * a.expert_bytes;
    auto tx = rows_at(x + ulong(t.r0) * a.k, a.k, t.mt, a.k);
    auto to = rows_at(act + ulong(t.r0) * half_n + n0, nt, t.mt, half_n);
    auto tgt = tensor(ws, dextents<int32_t, 2>(GK, GN));
    auto tut = tensor(ws + GN * GK, dextents<int32_t, 2>(GK, GN));
    Ink2MmM<M> mm;
    auto cg = mm.template get_destination_cooperative_tensor<decltype(tx), decltype(tgt), float>();
    auto cu = mm.template get_destination_cooperative_tensor<decltype(tx), decltype(tut), float>();
    for (uint16_t i = 0; i < cg.get_capacity(); i++) if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
    for (uint k0 = 0; k0 < a.k; k0 += GK) {
        for (uint job = tid; job < 2 * GN; job += G_THREADS) {
            uint m = job / GN, r = job % GN;
            threadgroup float *dst = ws + job * GK;
            if (r < nt) decode32(base + ulong(n0 + r + m * half_n) * rb, a.type, k0 / GK, dst);
            else for (uint i = 0; i < GK; i++) dst[i] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(k0), 0);
        auto sg = tgt.slice(0, 0);
        auto su = tut.slice(0, 0);
        mm.run(sx, sg, cg);
        mm.run(sx, su, cu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float f = a.type == INK2_NVFP4 ? factor[t.e] : 1.0f;
    for (uint16_t i = 0; i < cg.get_capacity(); i++)
        if (cg.is_valid_element(i)) {
            float g = cg[i] * f, u = cu[i] * f;
            cg[i] = tanh(g / a.gate_softcap) * a.gate_softcap * (1.0f / (1.0f + exp(-g))) * (tanh(u / a.up_softcap) * a.up_softcap);
        }
    auto so = to.slice(0, 0);
    cg.store(so);
}
template <uint M>
static inline void down_direct(device const uchar *w, device const float *factor, device const uint *group,
                               device const float *act, device float *y, constant ExpertGemmArgs &a, uint2 tg,
                               uint tid, threadgroup float4 *ws4) {
    threadgroup float *ws = (threadgroup float *)ws4;
    uint n0 = tg.x * GN;
    TileAt t = tile_at<M>(group, a.experts, a.tile_rows, tg.y);
    if (!t.mt || n0 >= a.n) return;
    uint nt = min(GN, a.n - n0);
    ulong rb = row_bytes(a.type, a.k);
    device const uchar *base = w + ulong(t.e) * a.expert_bytes;
    auto tx = rows_at(act + ulong(t.r0) * a.k, a.k, t.mt, a.k);
    auto ty = rows_at(y + ulong(t.r0) * a.n + n0, nt, t.mt, a.n);
    auto tw = tensor(ws, dextents<int32_t, 2>(GK, GN));
    Ink2MmM<M> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint k0 = 0; k0 < a.k; k0 += GK) {
        for (uint r = tid; r < GN; r += G_THREADS) {
            threadgroup float *dst = ws + r * GK;
            if (r < nt) decode32(base + ulong(n0 + r) * rb, a.type, k0 / GK, dst);
            else for (uint i = 0; i < GK; i++) dst[i] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(k0), 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.type == INK2_NVFP4) {
        float f = factor[t.e];
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = acc[i] * f;
    }
    auto sy = ty.slice(0, 0);
    acc.store(sy);
}
#define GATE_UP_DIRECT(name, M)                                                                                     \
kernel void name(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],                    \
                 device const uint *group [[buffer(2)]], device const float *x [[buffer(3)]],                      \
                 device float *act [[buffer(4)]], constant ExpertGemmArgs &a [[buffer(5)]],                        \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {            \
    threadgroup float4 ws[2 * GN * GK / 4];                                                                        \
    gate_up_direct<M>(w, factor, group, x, act, a, tg, tid, ws);                                                   \
}
#define DOWN_DIRECT(name, M)                                                                                        \
kernel void name(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],                    \
                 device const uint *group [[buffer(2)]], device const float *act [[buffer(3)]],                    \
                 device float *y [[buffer(4)]], constant ExpertGemmArgs &a [[buffer(5)]],                          \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {            \
    threadgroup float4 ws[GN * GK / 4];                                                                            \
    down_direct<M>(w, factor, group, act, y, a, tg, tid, ws);                                                      \
}
GATE_UP_DIRECT(ink2_gate_up_direct64, 64)
GATE_UP_DIRECT(ink2_gate_up_direct32, 32)
GATE_UP_DIRECT(ink2_gate_up_direct16, 16)
GATE_UP_DIRECT(ink2_gate_up_direct8, 8)
DOWN_DIRECT(ink2_down_direct64, 64)
DOWN_DIRECT(ink2_down_direct32, 32)
DOWN_DIRECT(ink2_down_direct16, 16)
DOWN_DIRECT(ink2_down_direct8, 8)

/* ------------------------------------------------------------------ decode: split-key attention */

/* One token (decode), keys split across threadgroups ("flash decoding"): grid (heads, splits), each
 * threadgroup takes DSPLIT consecutive keys of the head's range; its 4 simdgroups walk them, one key
 * at a time per simdgroup, the 32 lanes holding 4 dims each (head_dim <= 128) so a key's dot product
 * is one float4 load per lane and a simd_sum. Each simdgroup keeps an online softmax (max, sum, the
 * lane's 4 output dims); the 4 are merged in threadgroup memory and the split's (max, sum, out[d])
 * goes to `part`. ink2_attend_merge then joins the splits with the sink (logit sink, value 0). */
#define DSPLIT 256u
struct AttnDecArgs { uint heads, kv_heads, head_dim, pos, window, full, cap, extent, rel_dim, splits; };

kernel void ink2_attend_split(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                              device const float *vc [[buffer(2)]], device const float *rel [[buffer(3)]],
                              device const ushort *bank [[buffer(4)]], device float *part [[buffer(5)]],
                              constant AttnDecArgs &a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint2 tid2 [[thread_position_in_threadgroup]]) {
    threadgroup float sm[4], sl[4], so[4 * 128], rs[16];
    uint tid = tid2.x, lane = tid % 32, sg = tid / 32, h = tg.x, split = tg.y;
    uint grp = h / (a.heads / a.kv_heads), kv = a.kv_heads * a.head_dim;
    uint lo = a.full ? 0 : (a.pos + 1 > a.window ? a.pos + 1 - a.window : 0);
    uint k0 = lo + split * DSPLIT, k1 = min(a.pos + 1, k0 + DSPLIT);
    if (tid < a.rel_dim) rs[tid] = rel[ulong(h) * a.rel_dim + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d = lane * 4;
    bool have = d < a.head_dim;
    float4 qv = have ? *(device const float4 *)(q + ulong(h) * a.head_dim + d) : float4(0.0f);
    float inv = 1.0f / sqrt(float(a.head_dim)), m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint p = k0 + sg; p < k1; p += 4) {
        ulong row = ulong(p % a.cap) * kv + ulong(grp) * a.head_dim;
        float4 kk = have ? *(device const float4 *)(kc + row + d) : float4(0.0f);
        float s = simd_sum(dot(qv, kk)) * inv;
        uint dist = a.pos - p;
        if (dist < a.extent) {
            float b = lane < a.rel_dim ? rs[lane] * bf16(bank[ulong(lane) * a.extent + dist]) : 0.0f;
            s += simd_sum(b);
        }
        float mn = max(m, s), sc = exp(m - mn), e = exp(s - mn);
        float4 vv = have ? *(device const float4 *)(vc + row + d) : float4(0.0f);
        o = o * sc + e * vv;
        l = l * sc + e;
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    if (have) *(threadgroup float4 *)(so + sg * 128 + d) = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {                                    /* merge the 4 simdgroups */
        float mm = max(max(sm[0], sm[1]), max(sm[2], sm[3])), ll = 0.0f;
        float4 oo = float4(0.0f);
        for (uint g = 0; g < 4; g++) {
            float w = sm[g] == -INFINITY ? 0.0f : exp(sm[g] - mm);
            ll += sl[g] * w;
            if (have) oo += *(threadgroup float4 *)(so + g * 128 + d) * w;
        }
        device float *dst = part + (ulong(h) * a.splits + split) * (a.head_dim + 2);
        if (lane == 0) { dst[0] = mm; dst[1] = ll; }
        if (have) *(device float4 *)(dst + 2 + d) = oo;
    }
}

/* out[h] = the splits' outputs joined with the sink: max over the splits and the sink logit,
 * sum = exp(sink - max) + sum of l * exp(m - max); then times the sigmoid of the output gate (the
 * ink2_mul_sigmoid of the other attention paths). One threadgroup of 32 lanes per head. */
kernel void ink2_attend_merge(device const float *part [[buffer(0)]], device const float *sink [[buffer(1)]],
                              device float *out [[buffer(2)]], device const float *gate [[buffer(3)]],
                              constant AttnDecArgs &a [[buffer(4)]],
                              uint h [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    device const float *ph = part + ulong(h) * a.splits * (a.head_dim + 2);
    float mx = sink[h];
    for (uint s = 0; s < a.splits; s++) mx = max(mx, ph[s * (a.head_dim + 2)]);
    float total = exp(sink[h] - mx);
    for (uint s = 0; s < a.splits; s++) {
        float m = ph[s * (a.head_dim + 2)];
        if (m != -INFINITY) total += ph[s * (a.head_dim + 2) + 1] * exp(m - mx);
    }
    for (uint d = lane; d < a.head_dim; d += 32) {
        float o = 0.0f;
        for (uint s = 0; s < a.splits; s++) {
            float m = ph[s * (a.head_dim + 2)];
            if (m != -INFINITY) o += ph[s * (a.head_dim + 2) + 2 + d] * exp(m - mx);
        }
        float v = o / total;
        v *= 1.0f / (1.0f + exp(-gate[ulong(h) * a.head_dim + d]));
        out[ulong(h) * a.head_dim + d] = v;
    }
}

/* ------------------------------------------------------------------ decode: wide matvec */

/* y[r] = sum_c W[r, c] x[c] with 4 rows per threadgroup (one per simdgroup); each lane takes 8
 * columns per step: 8 BF16 weights in one 16-byte load, x as two float4. Columns past the last
 * multiple of 256 go one at a time. */
kernel void ink2_matvec8(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], constant MatArgs &a [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, row = tg * 4 + tid / 32;
    if (row >= a.rows) return;
    float acc = 0;
    uint body = a.cols / 256 * 256;
    if (a.type == 30) {
        device const ushort *wr = (device const ushort *)w + ulong(row) * a.cols;
        bool aligned = (a.cols % 8) == 0;
        if (aligned)
            for (uint c = lane * 8; c < body; c += 256) {
                uint4 p = *(device const uint4 *)(wr + c);
                float4 x0 = *(device const float4 *)(x + c), x1 = *(device const float4 *)(x + c + 4);
                acc += as_type<float>(p.x << 16) * x0.x + as_type<float>(p.x & 0xFFFF0000u) * x0.y
                     + as_type<float>(p.y << 16) * x0.z + as_type<float>(p.y & 0xFFFF0000u) * x0.w
                     + as_type<float>(p.z << 16) * x1.x + as_type<float>(p.z & 0xFFFF0000u) * x1.y
                     + as_type<float>(p.w << 16) * x1.z + as_type<float>(p.w & 0xFFFF0000u) * x1.w;
            }
        for (uint c = (aligned ? body : 0) + lane; c < a.cols; c += 32) acc += bf16(wr[c]) * x[c];
    } else {
        device const float *wr = (device const float *)w + ulong(row) * a.cols;
        for (uint c = lane; c < a.cols; c += 32) acc += wr[c] * x[c];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

/* ink2_matvec8 on packed weights (ink2_pack.h): the same products in the same order, so the same
 * bits, from 23% fewer bytes. On 1.84 GB of synthetic weights: 6.64 -> 5.05 ms, both at ~279 GB/s
 * of the bytes they read, so unpacking costs nothing measurable (bench/ink2/l6_pack_20261130). An
 * exponent byte of 0 means a block read from the BF16 weights. cols is a multiple of 256.
 * For N tokens (x [N, cols], y [N, rows]) the weights are read once and each token keeps its own
 * sum, in the same order, so every row has the bits of the one-token kernel: 4 tokens take 2%
 * longer than one, 8 take 40% (bench/ink2/dspark_20261130). */
template <uint N>
static inline void matvec12_impl(device const uchar *head, device const packed_uint3 *data, device const ushort *raw,
                                 device const float *x, device float *y, constant MatArgs &a, uint tg, uint tid) {
    uint lane = tid % 32, row = tg * 4 + tid / 32;
    if (row >= a.rows) return;
    device const uchar *h = head + ulong(row) * (a.cols / 32);
    device const packed_uint3 *d = data + ulong(row) * (a.cols / 8);
    float acc[N];
    for (uint t = 0; t < N; t++) acc[t] = 0;
    for (uint c = lane * 8; c < a.cols; c += 256) {
        float4 w0, w1;
        uint e = h[c / 32];
        if (e) {
            uint3 p = uint3(d[c / 8]);
            uint4 b0 = uint4(as_type<uchar4>(p.x)), b1 = uint4(as_type<uchar4>(p.y));
            uint4 o0 = (uint4(p.z) >> uint4(0, 4, 8, 12)) & 15u, o1 = (uint4(p.z) >> uint4(16, 20, 24, 28)) & 15u;
            w0 = as_type<float4>(((b0 & 0x80u) << 24) | ((e - o0) << 23) | ((b0 & 0x7Fu) << 16));
            w1 = as_type<float4>(((b1 & 0x80u) << 24) | ((e - o1) << 23) | ((b1 & 0x7Fu) << 16));
        } else {
            device const ushort4 *r = (device const ushort4 *)(raw + ulong(row) * a.cols + c);
            w0 = as_type<float4>(uint4(r[0]) << 16);
            w1 = as_type<float4>(uint4(r[1]) << 16);
        }
        for (uint t = 0; t < N; t++) {
            device const float4 *xt = (device const float4 *)(x + ulong(t) * a.cols + c);
            float4 x0 = xt[0], x1 = xt[1];
            acc[t] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w
                    + w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
        }
    }
    for (uint t = 0; t < N; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0) y[ulong(t) * a.rows + row] = v;
    }
}
#define MATVEC12_KERNEL(name, N)                                                                                    \
kernel void name(device const uchar *head [[buffer(0)]], device const packed_uint3 *data [[buffer(1)]],            \
                 device const ushort *raw [[buffer(2)]], device const float *x [[buffer(3)]],                      \
                 device float *y [[buffer(4)]], constant MatArgs &a [[buffer(5)]],                                 \
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {             \
    matvec12_impl<N>(head, data, raw, x, y, a, tg, tid);                                                           \
}
MATVEC12_KERNEL(ink2_matvec12, 1)
MATVEC12_KERNEL(ink2_matvec12_2, 2)
MATVEC12_KERNEL(ink2_matvec12_3, 3)
MATVEC12_KERNEL(ink2_matvec12_4, 4)
MATVEC12_KERNEL(ink2_matvec12_5, 5)
MATVEC12_KERNEL(ink2_matvec12_6, 6)
MATVEC12_KERNEL(ink2_matvec12_7, 7)
MATVEC12_KERNEL(ink2_matvec12_8, 8)

/* ------------------------------------------------------------------ router, in parallel */

/* One threadgroup per token, a thread per expert (experts <= 4 * 32 * 8 handled by striding):
 * sigmoid scores in parallel, then k rounds of an argmax of score + bias (the lower index wins a
 * tie, as in the serial router) by simdgroup reductions and one combine. Weights = chosen scores
 * normalized and scaled, summed in slot order as before. */
kernel void ink2_router_par(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                            device int *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                            constant RouterBatchArgs &a [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float score[1024], key[1024], best_v[32];
    threadgroup uint best_i[32];
    threadgroup int chosen[64];
    device const float *l = logits + ulong(t) * a.experts;
    for (uint e = tid; e < a.experts; e += nt) {
        float s = 1.0f / (1.0f + exp(-l[e]));
        score[e] = s;
        key[e] = s + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid % 32, sg = tid / 32, nsg = (nt + 31) / 32;
    for (uint k = 0; k < a.k; k++) {
        float v = -INFINITY;
        uint idx = 0xFFFFFFFFu;
        for (uint e = tid; e < a.experts; e += nt)
            if (key[e] > v || (key[e] == v && e < idx)) { v = key[e]; idx = e; }
        float m = simd_max(v);
        uint mi = simd_min(v == m ? idx : 0xFFFFFFFFu);
        if (lane == 0) { best_v[sg] = m; best_i[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0; s < nsg; s++)
                if (best_v[s] > bv || (best_v[s] == bv && best_i[s] < bi)) { bv = best_v[s]; bi = best_i[s]; }
            chosen[k] = int(bi);
            key[bi] = -INFINITY;                     /* taken */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float total = 0;
        for (uint k = 0; k < a.k; k++) total += score[chosen[k]];
        for (uint k = 0; k < a.k; k++) {
            ids[ulong(t) * a.k + k] = chosen[k];
            weights[ulong(t) * a.k + k] = score[chosen[k]] / (total + 1e-20f) * a.scale;
        }
    }
}

/* ------------------------------------------------------------------ decode experts, finer lane work */

/* expert_row with finer units, so the 32 lanes stay busy on short rows (a gate_up row has 36 NVFP4
 * blocks, a down row 18): NVFP4 lane work = one 16-value sub-block (its scale byte, 8 code bytes in
 * one load); MXFP8 = 8 values of a block (8 bytes) with the block's scale. */
static inline float expert_row16(device const uchar *row, device const float *x, uint type, uint cols, uint lane) {
    float acc = 0;
    if (type == INK2_NVFP4) {
        for (uint j = lane; j < cols / 16; j += 32) {
            device const uchar *blk = row + ulong(j / 4) * 36;
            uint s = j % 4;
            float d = e4m3(blk[s]);
            uint2 q = *(device const uint2 *)(blk + 4 + 8 * s);
            device const float *xs = x + 16 * j;
            float4 x0 = *(device const float4 *)(xs), x1 = *(device const float4 *)(xs + 4);
            float4 x2 = *(device const float4 *)(xs + 8), x3 = *(device const float4 *)(xs + 12);
            float part = E2M1[q.x & 15] * x0.x + E2M1[(q.x >> 8) & 15] * x0.y + E2M1[(q.x >> 16) & 15] * x0.z + E2M1[(q.x >> 24) & 15] * x0.w
                       + E2M1[q.y & 15] * x1.x + E2M1[(q.y >> 8) & 15] * x1.y + E2M1[(q.y >> 16) & 15] * x1.z + E2M1[(q.y >> 24) & 15] * x1.w
                       + E2M1[(q.x >> 4) & 15] * x2.x + E2M1[(q.x >> 12) & 15] * x2.y + E2M1[(q.x >> 20) & 15] * x2.z + E2M1[(q.x >> 28) & 15] * x2.w
                       + E2M1[(q.y >> 4) & 15] * x3.x + E2M1[(q.y >> 12) & 15] * x3.y + E2M1[(q.y >> 20) & 15] * x3.z + E2M1[(q.y >> 28) & 15] * x3.w;
            acc += part * d;
        }
    } else {
        for (uint j = lane; j < cols / 8; j += 32) {
            device const uchar *blk = row + ulong(j / 4) * 33;
            float sc = exp2(float(blk[0]) - 127.0f);
            device const uchar *v = blk + 1 + 8 * (j % 4);
            device const float *xs = x + 8 * j;
            float part = 0;
            for (uint i = 0; i < 8; i++) part += e4m3(v[i]) * xs[i];
            acc += part * sc;
        }
    }
    return simd_sum(acc);
}

kernel void ink2_expert_gate_up16(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],
                                  device const int *ids [[buffer(2)]], device const float *x [[buffer(3)]],
                                  device float *act [[buffer(4)]], constant ExpertArgs &a [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint half_rows = a.rows / 2, j = tg.x, k = tg.y;
    if (j >= half_rows || k >= a.k) return;
    uint e = uint(ids[k]);
    device const uchar *base = w + ulong(e) * a.expert_bytes;
    ulong rb = row_bytes(a.type, a.cols);
    float g = expert_row16(base + ulong(j) * rb, x, a.type, a.cols, lane);
    float u = expert_row16(base + ulong(j + half_rows) * rb, x, a.type, a.cols, lane);
    if (a.type == INK2_NVFP4) { g *= factor[e]; u *= factor[e]; }
    if (lane == 0) {
        float sg = 1.0f / (1.0f + exp(-g));
        act[ulong(k) * half_rows + j] = tanh(g / a.gate_softcap) * a.gate_softcap * sg * (tanh(u / a.up_softcap) * a.up_softcap);
    }
}

kernel void ink2_expert_down16(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],
                               device const int *ids [[buffer(2)]], device const float *act [[buffer(3)]],
                               device const float *weights [[buffer(4)]], device float *out [[buffer(5)]],
                               constant ExpertArgs &a [[buffer(6)]],
                               uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (r >= a.rows) return;
    ulong rb = row_bytes(a.type, a.cols);
    float total = 0;
    for (uint k = 0; k < a.k; k++) {
        uint e = uint(ids[k]);
        float y = expert_row16(w + ulong(e) * a.expert_bytes + ulong(r) * rb, act + ulong(k) * a.cols, a.type, a.cols, lane);
        if (a.type == INK2_NVFP4) y *= factor[e];
        total += weights[k] * y;
    }
    if (lane == 0) out[r] = total;
}

/* gate and up rows of one expert in one pass (each x sub-block loaded once for both), 4 rows of an
 * expert per threadgroup; down with 4 output rows per threadgroup. NVFP4 sub-blocks / MXFP8 groups as
 * in expert_row16. */
static inline float nvfp4_sub(device const uchar *row, uint j, float4 x0, float4 x1, float4 x2, float4 x3) {
    device const uchar *blk = row + ulong(j / 4) * 36;
    uint s = j % 4;
    uint2 q = *(device const uint2 *)(blk + 4 + 8 * s);
    float part = E2M1[q.x & 15] * x0.x + E2M1[(q.x >> 8) & 15] * x0.y + E2M1[(q.x >> 16) & 15] * x0.z + E2M1[(q.x >> 24) & 15] * x0.w
               + E2M1[q.y & 15] * x1.x + E2M1[(q.y >> 8) & 15] * x1.y + E2M1[(q.y >> 16) & 15] * x1.z + E2M1[(q.y >> 24) & 15] * x1.w
               + E2M1[(q.x >> 4) & 15] * x2.x + E2M1[(q.x >> 12) & 15] * x2.y + E2M1[(q.x >> 20) & 15] * x2.z + E2M1[(q.x >> 28) & 15] * x2.w
               + E2M1[(q.y >> 4) & 15] * x3.x + E2M1[(q.y >> 12) & 15] * x3.y + E2M1[(q.y >> 20) & 15] * x3.z + E2M1[(q.y >> 28) & 15] * x3.w;
    return part * e4m3(blk[s]);
}

kernel void ink2_expert_gate_up_pair(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],
                                     device const int *ids [[buffer(2)]], device const float *x [[buffer(3)]],
                                     device float *act [[buffer(4)]], constant ExpertArgs &a [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, half_rows = a.rows / 2, j = tg.x * 4 + tid / 32, k = tg.y;
    if (j >= half_rows || k >= a.k) return;
    uint e = uint(ids[k]);
    device const uchar *base = w + ulong(e) * a.expert_bytes;
    ulong rb = row_bytes(a.type, a.cols);
    device const uchar *gr = base + ulong(j) * rb, *ur = base + ulong(j + half_rows) * rb;
    float g = 0, u = 0;
    if (a.type == INK2_NVFP4) {
        for (uint s = lane; s < a.cols / 16; s += 32) {
            device const float *xs = x + 16 * s;
            float4 x0 = *(device const float4 *)(xs), x1 = *(device const float4 *)(xs + 4);
            float4 x2 = *(device const float4 *)(xs + 8), x3 = *(device const float4 *)(xs + 12);
            g += nvfp4_sub(gr, s, x0, x1, x2, x3);
            u += nvfp4_sub(ur, s, x0, x1, x2, x3);
        }
        g = simd_sum(g) * factor[e];
        u = simd_sum(u) * factor[e];
    } else {
        g = expert_row16(gr, x, a.type, a.cols, lane);
        u = expert_row16(ur, x, a.type, a.cols, lane);
    }
    if (lane == 0) {
        float sg = 1.0f / (1.0f + exp(-g));
        act[ulong(k) * half_rows + j] = tanh(g / a.gate_softcap) * a.gate_softcap * sg * (tanh(u / a.up_softcap) * a.up_softcap);
    }
}

/* The k experts of an output row laid end to end, so the 32 lanes share k * units sub-blocks evenly
 * (NVFP4, 8 experts of 72 sub-blocks: 18 turns per lane, against 8 x 3 one expert at a time) with one
 * simd_sum. Short-prompt decode 35.2 -> 35.9 tok/s (GPU -0.54 ms, 7 pairs of 7, 2026-11-30). The sum
 * order differs from ink2_expert_down16, which PICOFORGE_INK2_EXPERT_ROW=1 selects. */
kernel void ink2_expert_down4(device const uchar *w [[buffer(0)]], device const float *factor [[buffer(1)]],
                              device const int *ids [[buffer(2)]], device const float *act [[buffer(3)]],
                              device const float *weights [[buffer(4)]], device float *out [[buffer(5)]],
                              constant ExpertArgs &a [[buffer(6)]],
                              uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, r = tg * 4 + tid / 32;
    if (r >= a.rows) return;
    ulong rb = row_bytes(a.type, a.cols);
    bool nv = a.type == INK2_NVFP4;
    uint units = nv ? a.cols / 16 : a.cols / 8;      /* per expert: NVFP4 sub-blocks or MXFP8 groups */
    float total = 0;
    for (uint n = lane; n < a.k * units; n += 32) {
        uint k = n / units, j = n % units, e = uint(ids[k]);
        device const uchar *row = w + ulong(e) * a.expert_bytes + ulong(r) * rb;
        device const float *xs = act + ulong(k) * a.cols + ulong(j) * (nv ? 16 : 8);
        if (nv) {
            float4 x0 = *(device const float4 *)(xs), x1 = *(device const float4 *)(xs + 4);
            float4 x2 = *(device const float4 *)(xs + 8), x3 = *(device const float4 *)(xs + 12);
            total += nvfp4_sub(row, j, x0, x1, x2, x3) * (weights[k] * factor[e]);
        } else {
            device const uchar *blk = row + ulong(j / 4) * 33, *v = blk + 1 + 8 * (j % 4);
            float part = 0;
            for (uint i = 0; i < 8; i++) part += e4m3(v[i]) * xs[i];
            total += part * exp2(float(blk[0]) - 127.0f) * weights[k];
        }
    }
    total = simd_sum(total);
    if (lane == 0) out[r] = total;
}

/* ------------------------------------------------------------------ DSpark, the drafter */

/* The kernels of ink2_dspark_gpu.m (tools/ink2/dspark.py is the reference). A draft only changes the
 * speed, so their sums may take any order.
 * mix: out[t] = sum of alpha[v] * visits[v][t], the target's four states under one fuse row. */
struct SparkMixArgs { uint n, stride; float alpha[4]; };     /* stride: floats from one visit to the next */
kernel void ink2_spark_mix(device const float *visits [[buffer(0)]], device float *out [[buffer(1)]],
                           constant SparkMixArgs &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    ulong at = ulong(g.y) * a.n + g.x;
    float v = 0;
    for (uint j = 0; j < 4; j++) v += a.alpha[j] * visits[ulong(j) * a.stride + at];
    out[at] = v;
}

/* Queries or keys [T, heads, d]: each head rms-normed with weight w, then rotated: value i pairs with
 * value i + d/2, turn[t, i] is (cos, sin). Row t goes to row (first + t) % cap of out.
 * Grid: (heads, T) threadgroups of d threads, rounded up to 32. */
struct SparkHeadArgs { uint heads, d, first, cap; float eps; };
kernel void ink2_spark_heads(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                             device const float2 *turn [[buffer(2)]], device float *out [[buffer(3)]],
                             constant SparkHeadArgs &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]]) {
    threadgroup float tmp[32], y[128];
    uint nt = nt2.x, half_d = a.d / 2;
    device const float *xr = x + (ulong(tg.y) * a.heads + tg.x) * a.d;
    float ss = 0;
    if (tid < a.d) ss = xr[tid] * xr[tid];
    float inv = 1.0f / sqrt(tg_sum(ss, tmp, tid, nt) / float(a.d) + a.eps);
    if (tid < a.d) y[tid] = xr[tid] * inv * bf16(w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= half_d) return;
    float2 cs = turn[ulong(tg.y) * half_d + tid];
    device float *o = out + (ulong((a.first + tg.y) % a.cap) * a.heads + tg.x) * a.d;
    o[tid] = y[tid] * cs.x - y[tid + half_d] * cs.y;
    o[tid + half_d] = y[tid] * cs.y + y[tid + half_d] * cs.x;
}

/* T rows of n floats to the rows (first + t) % cap of out */
struct SparkRowsArgs { uint n, first, cap; };
kernel void ink2_spark_rows(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
                            constant SparkRowsArgs &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    out[ulong((a.first + g.y) % a.cap) * a.n + g.x] = x[ulong(g.y) * a.n + g.x];
}

/* rows copies of a BF16 vector */
kernel void ink2_spark_fill(device const ushort *v [[buffer(0)]], device float *out [[buffer(1)]],
                            constant VecArgs &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    out[ulong(g.y) * a.n + g.x] = bf16(v[g.x]);
}

/* Attention of the block's rows (up to 8) over the keys lo .. hi - 1 of a ring, without a mask. A
 * threadgroup takes one head and SPARK_KEYS keys. Each of its simdgroups walks a quarter of them: a
 * key's dot products use the 32 lanes (4 dims each) and every row keeps its own running softmax.
 * The merged (max, sum, out[d]) of each row goes to part[head, split, row]. */
#define SPARK_KEYS 1024u
#define SPARK_ROWS 8u
struct SparkAttnArgs { uint heads, kv_heads, d, rows, lo, hi, cap, splits; };
kernel void ink2_spark_attend(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                              device const float *vc [[buffer(2)]], device float *part [[buffer(3)]],
                              constant SparkAttnArgs &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[4 * SPARK_ROWS], sl[4 * SPARK_ROWS];
    threadgroup float4 so[4 * SPARK_ROWS * 32];
    uint lane = tid % 32, sg = tid / 32, h = tg.x, dim = lane * 4;
    uint kv = a.kv_heads * a.d, grp = h / (a.heads / a.kv_heads);
    uint k0 = a.lo + tg.y * SPARK_KEYS, k1 = min(a.hi, k0 + SPARK_KEYS);
    bool have = dim < a.d;
    float4 qv[SPARK_ROWS], o[SPARK_ROWS];
    float m[SPARK_ROWS], l[SPARK_ROWS], inv = 1.0f / sqrt(float(a.d));
    for (uint r = 0; r < a.rows; r++) {
        qv[r] = have ? *(device const float4 *)(q + (ulong(r) * a.heads + h) * a.d + dim) * inv : float4(0.0f);
        o[r] = float4(0.0f); m[r] = -INFINITY; l[r] = 0.0f;
    }
    for (uint p = k0 + sg; p < k1; p += 4) {
        ulong row = ulong(p % a.cap) * kv + ulong(grp) * a.d + dim;
        float4 kk = have ? *(device const float4 *)(kc + row) : float4(0.0f);
        float4 vv = have ? *(device const float4 *)(vc + row) : float4(0.0f);
        for (uint r = 0; r < a.rows; r++) {
            float s = simd_sum(dot(qv[r], kk)), mn = max(m[r], s), sc = exp(m[r] - mn), e = exp(s - mn);
            o[r] = o[r] * sc + e * vv;
            l[r] = l[r] * sc + e;
            m[r] = mn;
        }
    }
    for (uint r = 0; r < a.rows; r++) {
        if (lane == 0) { sm[sg * SPARK_ROWS + r] = m[r]; sl[sg * SPARK_ROWS + r] = l[r]; }
        so[(sg * SPARK_ROWS + r) * 32 + lane] = o[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    for (uint r = 0; r < a.rows; r++) {
        float mm = -INFINITY, ll = 0.0f;
        float4 oo = float4(0.0f);
        for (uint g = 0; g < 4; g++) mm = max(mm, sm[g * SPARK_ROWS + r]);
        for (uint g = 0; g < 4; g++) {
            float gm = sm[g * SPARK_ROWS + r], w = gm == -INFINITY ? 0.0f : exp(gm - mm);
            ll += sl[g * SPARK_ROWS + r] * w;
            oo += so[(g * SPARK_ROWS + r) * 32 + lane] * w;
        }
        device float *dst = part + ((ulong(h) * a.splits + tg.y) * a.rows + r) * (a.d + 2);
        if (lane == 0) { dst[0] = mm; dst[1] = ll; }
        for (uint j = 0; have && j < 4; j++) dst[2 + dim + j] = oo[j];
    }
}

/* out[row, head] = the splits joined. Grid: (heads, rows) threadgroups of 32. */
kernel void ink2_spark_merge(device const float *part [[buffer(0)]], device float *out [[buffer(1)]],
                             constant SparkAttnArgs &a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
    ulong step = ulong(a.rows) * (a.d + 2);
    device const float *first = part + (ulong(tg.x) * a.splits * a.rows + tg.y) * (a.d + 2);
    float mx = -INFINITY, total = 0.0f;
    for (uint s = 0; s < a.splits; s++) mx = max(mx, first[s * step]);
    for (uint s = 0; s < a.splits; s++) total += first[s * step + 1] * exp(first[s * step] - mx);
    for (uint d = lane; d < a.d; d += 32) {
        float o = 0.0f;
        for (uint s = 0; s < a.splits; s++) o += first[s * step + 2 + d] * exp(first[s * step] - mx);
        out[(ulong(tg.y) * a.heads + tg.x) * a.d + d] = o / total;
    }
}

/* g = silu(g) * u */
kernel void ink2_spark_gated(device float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                             constant VecArgs &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) g[i] = g[i] / (1.0f + exp(-g[i])) * u[i];
}

/* The Markov head's input for draft j: its state, the embedding of token j (the anchor or the last
 * draft), row j of the block's final states, and the last context token's mix. */
struct SparkStepArgs { uint rank, hidden, j; };
kernel void ink2_spark_concat(device const float *state [[buffer(0)]], device const ushort *embed [[buffer(1)]],
                              device const int *tokens [[buffer(2)]], device const float *rows [[buffer(3)]],
                              device const float *mixed [[buffer(4)]], device float *out [[buffer(5)]],
                              constant SparkStepArgs &a [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint R = a.rank, H = a.hidden;
    if (i < R) out[i] = state[i];
    else if (i < 2 * R) out[i] = bf16(embed[ulong(tokens[a.j]) * R + i - R]);
    else if (i < 2 * R + H) out[i] = rows[ulong(a.j) * H + i - 2 * R];
    else if (i < 2 * R + 2 * H) out[i] = mixed[i - 2 * R - H];
}

/* z = its projection (gate, new state, output): the next state, and the latent of the bias */
kernel void ink2_spark_state(device const float *z [[buffer(0)]], device const ushort *bias [[buffer(1)]],
                             device float *state [[buffer(2)]], device float *latent [[buffer(3)]],
                             constant SparkStepArgs &a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint R = a.rank;
    if (i >= R) return;
    float gate = 1.0f / (1.0f + exp(-(z[i] + bf16(bias[i]))));
    state[i] = gate * state[i] + (1.0f - gate) * tanh(z[R + i] + bf16(bias[R + i]));
    latent[i] = tanh(z[2 * R + i] + bf16(bias[2 * R + i]));
}

/* out[v, r] = x[r, v] as half */
struct SparkTurnArgs { uint rank, n; };
kernel void ink2_spark_transpose(device const float *x [[buffer(0)]], device half *out [[buffer(1)]],
                                 constant SparkTurnArgs &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    out[ulong(g.y) * a.rank + g.x] = half(x[ulong(g.x) * a.n + g.y]);
}

/* The logits of draft j, base + low . latent + bias, under the softcap. Each threadgroup takes 1024
 * tokens and writes (best logit, its token, sum of exp): the logits are at most `cap` (30), so the
 * sum stays finite. ink2_spark_choose joins them: tokens[j + 1] and its probability. */
struct SparkPickArgs { uint n, rank, j; float cap; };
kernel void ink2_spark_pick(device const float *base [[buffer(0)]], device const half4 *low [[buffer(1)]],
                            device const float *bias [[buffer(2)]], device const float4 *latent [[buffer(3)]],
                            device float4 *best [[buffer(4)]], constant SparkPickArgs &a [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tv[128], ts[128];
    threadgroup uint ti[128];
    float bv = -INFINITY, sum = 0.0f;
    uint bi = 0;
    for (uint v = tg * 1024 + tid; v < min(a.n, (tg + 1) * 1024); v += 128) {
        float x = base[ulong(a.j) * a.n + v] + bias[v];
        for (uint r = 0; r < a.rank / 4; r++) x += dot(float4(low[ulong(v) * (a.rank / 4) + r]), latent[r]);
        x = tanh(x / a.cap) * a.cap;
        sum += exp(x);
        if (x > bv) { bv = x; bi = v; }
    }
    tv[tid] = bv; ti[tid] = bi; ts[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    for (uint i = 1; i < 128; i++) {
        sum += ts[i];
        if (tv[i] > bv || (tv[i] == bv && ti[i] < bi)) { bv = tv[i]; bi = ti[i]; }
    }
    best[tg] = float4(bv, as_type<float>(bi), sum, 0.0f);
}
kernel void ink2_spark_choose(device const float4 *best [[buffer(0)]], device int *tokens [[buffer(1)]],
                              device float *probs [[buffer(2)]], constant SparkPickArgs &a [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i) return;
    float4 b = best[0];
    float sum = b.z;
    for (uint t = 1; t < (a.n + 1023) / 1024; t++) {
        sum += best[t].z;
        if (best[t].x > b.x) b = best[t];
    }
    tokens[a.j + 1] = int(as_type<uint>(b.y));
    probs[a.j] = exp(b.x) / sum;
}
