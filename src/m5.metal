/* Mistral 5 Nano (nemochonk) decode kernels, one token per command. Every kernel is the GPU form
 * of one operation of src/m5_cpu.c and is checked against it (principle 2); sums may be reordered
 * (simdgroup reductions), the tolerance is measured on the logits.
 *
 * Formats: Q8_0 (34-byte blocks: fp16 d, 32 int8), MXFP4 (17-byte blocks: E8M0 exponent, 16 bytes
 * of E2M1 codes, column j in the low nibble of byte j and 16 + j in the high one), F32. */
#include <metal_stdlib>
using namespace metal;

constant float M5_E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

static inline float m5_half(device const uchar *p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}

static inline float m5_e8m0(uint e) {           /* 2^(e-127); e = 0 is subnormal (flushed), 255 NaN */
    return e == 0 ? 0.0f : e == 255 ? NAN : as_type<float>(e << 23);
}

static inline float m5_sq_relu(float x, float limit) {
    if (limit > 0.0f) x = limit * precise::tanh(x / limit);
    return x > 0.0f ? x * x : 0.0f;
}

static inline float m5_silu(float x) { return x / (1.0f + precise::exp(-x)); }
static inline float m5_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

/* ------------------------------------------------------------------ dense products
 * A decode step runs M5_T token rows (1-4: one token, or a token and its drafts to verify). Every
 * row of every kernel does the arithmetic of the one-token step, in the same order: a verified row's
 * logits are bit for bit those of plain decoding, so speculation emits the same tokens (principle 2). */

struct MvArgs { uint rows, cols, act, accumulate; float clamp; uint ldx, ldy, pad; };
constant uint M5_T [[function_constant(0)]];     /* token rows */
constant uint M5_R = 2;                          /* weight rows per simdgroup */

/* One Q8_0 block (scale d, 32 codes) dotted with an input block in registers. */
static inline float q8_dot(thread const char4 *q, float d, thread const float4 *xv) {
    float s = 0.0f;
    for (uint i = 0; i < 8; i++) s += dot(float4(q[i]), xv[i]);
    return s * d;
}

/* y[t][r] (+)= act(W[r] . x[t]), W in Q8_0. A simdgroup takes M5_R rows; lane l takes blocks l, l+32,
 * ... of each: the weight blocks are read once, and each token's input block once into registers for
 * all of them. One token's dense reads (tests/m5_kbench.m, M5_KB_ROWS; bench/m5/mtp_20261218) for
 * 1/2/3/4 tokens: 13.3/14.1/15.7/17.9 ms; re-reading the input per weight row 13.6/14.5/17.0/29.2 ms;
 * 4 weight rows per simdgroup 13.9/17.1/19.6/22.5 ms. */
kernel void m5_mv_q8(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant MvArgs &a [[buffer(3)]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint r0 = (tg * sgs + sg) * M5_R;
    if (r0 >= a.rows) return;
    const uint nb = a.cols / 32, nr = min(M5_R, a.rows - r0);
    float s[4][4];
    for (uint r = 0; r < 4; r++) for (uint t = 0; t < 4; t++) s[r][t] = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        char4 q[4][8];
        float d[4];
        for (uint r = 0; r < M5_R; r++) {
            if (r >= nr) break;
            device const uchar *blk = w + (ulong(r0 + r) * nb + b) * 34;
            for (uint i = 0; i < 8; i++) q[r][i] = char4(((device const packed_char4 *)(blk + 2))[i]);
            d[r] = m5_half(blk);
        }
        for (uint t = 0; t < M5_T; t++) {
            float4 xv[8];
            device const float4 *xb = (device const float4 *)(x + t * a.ldx + b * 32);
            for (uint i = 0; i < 8; i++) xv[i] = xb[i];
            for (uint r = 0; r < M5_R; r++) if (r < nr) s[r][t] += q8_dot(q[r], d[r], xv);
        }
    }
    for (uint r = 0; r < M5_R; r++)
        for (uint t = 0; t < M5_T; t++) {
            float v = simd_sum(s[r][t]);
            if (lane == 0 && r < nr) {
                if (a.act == 1) v = m5_sq_relu(v, a.clamp);
                device float *yt = y + t * a.ldy + r0 + r;
                *yt = a.accumulate ? *yt + v : v;
            }
        }
}

/* y[t][r] = W[r] . x[t], W in F32 (router, decay, beta, indexer weights). */
kernel void m5_mv_f32(device const float *w [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant MvArgs &a [[buffer(3)]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint r = tg * sgs + sg;
    if (r >= a.rows) return;
    device const float4 *row = (device const float4 *)(w + ulong(r) * a.cols);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < a.cols / 4; i += 32) {
        const float4 wv = row[i];
        for (uint t = 0; t < M5_T; t++) s[t] += dot(wv, ((device const float4 *)(x + t * a.ldx))[i]);
    }
    for (uint t = 0; t < M5_T; t++) {
        const float v = simd_sum(s[t]);
        if (lane == 0) y[t * a.ldy + r] = v;
    }
}

/* ------------------------------------------------------------------ embedding, residual streams */

/* ld_in, ld_out: floats between token rows of the input and the output. */
struct VecArgs { uint n, streams; float eps; uint pad; uint ld_in, ld_out, pad2, pad3; };

kernel void m5_embed(device const uchar *table [[buffer(0)]], device const int *token [[buffer(1)]],
                     device float *streams [[buffer(2)]], constant VecArgs &a [[buffer(3)]],
                     uint2 p [[thread_position_in_grid]]) {
    const uint i = p.x, t = p.y;
    if (i >= a.n) return;
    device const uchar *b = table + (ulong(token[t]) * (a.n / 32) + i / 32) * 34;
    const float v = m5_half(b) * float(as_type<char>(b[2 + i % 32]));
    for (uint s = 0; s < a.streams; s++) streams[(t * a.streams + s) * a.n + i] = v;
}

/* out = rms(sum_s read[s] stream[s]) * norm, for up to two (read, norm, out) triples at once:
 * one threadgroup of 1024 threads per token row. */
static inline float tg_sum(float v, threadgroup float *tmp, uint t, uint n_sg) {
    v = simd_sum(v);
    if (t % 32 == 0) tmp[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < n_sg; i++) s += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

kernel void m5_read(device const float *streams [[buffer(0)]], device const float *read [[buffer(1)]],
                    device const float *norm [[buffer(2)]], device float *out_ [[buffer(3)]],
                    device const float *read2 [[buffer(4)]], device const float *norm2 [[buffer(5)]],
                    device float *out2_ [[buffer(6)]], constant VecArgs &a [[buffer(7)]],
                    uint tok [[threadgroup_position_in_grid]],
                    uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *st = streams + tok * a.ld_in;
    device float *out = out_ + tok * a.ld_out, *out2 = out2_ + tok * a.ld_out;
    const bool second = a.pad != 0;
    float ss = 0.0f, ss2 = 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        float v = 0.0f, v2 = 0.0f;
        for (uint s = 0; s < a.streams; s++) {
            const float x = st[s * a.n + i];
            v += x * read[s];
            if (second) v2 += x * read2[s];
        }
        out[i] = v;
        ss += v * v;
        if (second) { out2[i] = v2; ss2 += v2 * v2; }
    }
    ss = tg_sum(ss, tmp, t, nt / 32);
    ss2 = second ? tg_sum(ss2, tmp, t, nt / 32) : 0.0f;
    const float inv = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
    const float inv2 = second ? 1.0f / precise::sqrt(ss2 / float(a.n) + a.eps) : 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        out[i] = out[i] * inv * norm[i];
        if (second) out2[i] = out2[i] * inv2 * norm2[i];
    }
}

/* stream[s] = stream[s] * retain[s] + update * write[s] */
kernel void m5_write(device float *streams [[buffer(0)]], device const float *retain [[buffer(1)]],
                     device const float *write [[buffer(2)]], device const float *update [[buffer(3)]],
                     constant VecArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    const uint i = p.x;
    if (i >= a.n) return;
    device float *st = streams + p.y * a.ld_in;
    const float u = update[p.y * a.ld_out + i];
    for (uint s = 0; s < a.streams; s++) st[s * a.n + i] = st[s * a.n + i] * retain[s] + u * write[s];
}

/* ------------------------------------------------------------------ Gated DeltaProduct
 * The recurrent state of a block lives in `slots` copies (conv window, then state matrices): `live`
 * is the current one; a step of T rows also leaves the state after row t < T-1 in slot
 * (live + 1 + t) % slots, so dropping rejected drafts only changes which slot is live. */

struct GdpArgs { uint heads, dk, dv, steps, taps, channels; float eps; uint pad;    /* pad: tokens */
                 uint live, slots, slot_floats, conv_floats; };

static inline device float *gdp_slot(device float *base, constant GdpArgs &a, uint t) {
    return base + ulong((a.live + 1 + t) % a.slots) * a.slot_floats;
}

/* Causal depthwise convolution of the projected q, k, v (tap taps-1 = this token), SiLU, and the
 * shift of the window ([taps-1, channels]), for the rows in order. */
kernel void m5_gdp_conv(device const float *cur [[buffer(0)]], device float *base [[buffer(1)]],
                        device const float *w [[buffer(2)]], device float *mixed [[buffer(3)]],
                        constant GdpArgs &a [[buffer(4)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= a.channels) return;
    device float *window = base + ulong(a.live) * a.slot_floats;
    for (uint t = 0; t < a.pad; t++) {
        device const float *c = cur + t * a.channels;
        float acc = 0.0f;
        for (uint j = 0; j + 1 < a.taps; j++) acc += window[j * a.channels + ch] * w[ch * a.taps + j];
        acc += c[ch] * w[ch * a.taps + a.taps - 1];
        mixed[t * a.channels + ch] = m5_silu(acc);
        for (uint j = 0; j + 2 < a.taps; j++) window[j * a.channels + ch] = window[(j + 1) * a.channels + ch];
        window[(a.taps - 2) * a.channels + ch] = c[ch];
        if (t + 1 < a.pad) {
            device float *snap = gdp_slot(base, a, t);
            for (uint j = 0; j + 1 < a.taps; j++) snap[j * a.channels + ch] = window[j * a.channels + ch];
        }
    }
}

/* L2 normalisation of q (heads vectors, also scaled by dk^-0.5) and k (steps*heads vectors):
 * one simdgroup per vector of dk values; y of the grid: the token row. */
kernel void m5_gdp_qk_norm(device float *mixed [[buffer(0)]], constant GdpArgs &a [[buffer(1)]],
                           uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n_q = a.heads, v = p.x;
    if (v >= n_q + a.steps * a.heads) return;
    device float *x = mixed + p.y * a.channels + v * a.dk;
    float ss = 0.0f;
    for (uint i = lane; i < a.dk; i += 32) ss += x[i] * x[i];
    ss = simd_sum(ss);
    float f = 1.0f / precise::sqrt(ss + 1e-6f);
    if (v < n_q) f /= precise::sqrt(float(a.dk));
    for (uint i = lane; i < a.dk; i += 32) x[i] *= f;
}

/* The state through the rows in order: simdgroup (head h, value row j) holds row j of S_h ([dv, dk])
 * in registers, dk/32 columns per lane. Per row: S *= g; for each step r: S += k_r ((v_r - S k_r) beta_r);
 * y = S q. */
kernel void m5_gdp_scan(device const float *mixed [[buffer(0)]], device float *base [[buffer(1)]],
                        device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
                        device const float *a_log [[buffer(4)]], device const float *dt_bias [[buffer(5)]],
                        device float *y [[buffer(6)]], constant GdpArgs &a [[buffer(7)]],
                        uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint h = pos.y, j = pos.x * sgs + sg;
    if (j >= a.dv) return;
    const uint per = a.dk / 32;                     /* <= 8 */
    const ulong row = a.conv_floats + (ulong(h) * a.dv + j) * a.dk + lane * per;
    device float *S = base + ulong(a.live) * a.slot_floats + row;
    float s[8];
    for (uint i = 0; i < per; i++) s[i] = S[i];
    for (uint t = 0; t < a.pad; t++) {
        const float x = decay[t * a.heads + h] + dt_bias[h];
        const float sp = x > 20.0f ? x : precise::log(1.0f + precise::exp(x));
        const float g = precise::exp(-precise::exp(a_log[h]) * sp);
        for (uint i = 0; i < per; i++) s[i] *= g;
        device const float *m = mixed + t * a.channels;
        device const float *q = m + h * a.dk;
        device const float *k = m + a.heads * a.dk;
        device const float *v = m + a.heads * a.dk + a.steps * a.heads * a.dk;
        device const float *bt = beta + t * a.steps * a.heads;
        for (uint r = 0; r < a.steps; r++) {
            device const float *kr = k + (r * a.heads + h) * a.dk + lane * per;
            float mem = 0.0f;
            for (uint i = 0; i < per; i++) mem += s[i] * kr[i];
            mem = simd_sum(mem);
            const float delta = (v[(r * a.heads + h) * a.dv + j] - mem) * m5_sigmoid(bt[r * a.heads + h]);
            for (uint i = 0; i < per; i++) s[i] += kr[i] * delta;
        }
        float o = 0.0f;
        for (uint i = 0; i < per; i++) o += s[i] * q[lane * per + i];
        o = simd_sum(o);
        if (lane == 0) y[t * a.heads * a.dv + h * a.dv + j] = o;
        if (t + 1 < a.pad) {
            device float *snap = gdp_slot(base, a, t) + row;
            for (uint i = 0; i < per; i++) snap[i] = s[i];
        }
    }
    for (uint i = 0; i < per; i++) S[i] = s[i];
}

/* y = rms_head(y * silu(gate)) * o_norm: one simdgroup per head of dv values, per token row. */
kernel void m5_gdp_out(device float *y [[buffer(0)]], device const float *gate [[buffer(1)]],
                       device const float *o_norm [[buffer(2)]], constant GdpArgs &a [[buffer(3)]],
                       uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = p.x;
    if (h >= a.heads) return;
    device float *x = y + p.y * a.heads * a.dv + h * a.dv;
    device const float *gt = gate + p.y * a.heads * a.dv + h * a.dv;
    float ss = 0.0f;
    for (uint i = lane; i < a.dv; i += 32) {
        const float v = x[i] * m5_silu(gt[i]);
        x[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv = 1.0f / precise::sqrt(ss / float(a.dv) + a.eps);
    for (uint i = lane; i < a.dv; i += 32) x[i] = x[i] * inv * o_norm[h * a.dv + i];
}

/* ------------------------------------------------------------------ attention */

struct AttArgs { uint heads, dim, n, pos; float scale, eps; uint idim, pad; };

/* LayerNorm of n values with weight and bias (the indexer's key): one threadgroup per token row. */
kernel void m5_layer_norm(device const float *x_ [[buffer(0)]], device const float *w [[buffer(1)]],
                          device const float *b [[buffer(2)]], device float *out_ [[buffer(3)]],
                          constant VecArgs &a [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *x = x_ + tok * a.ld_in;
    device float *out = out_ + tok * a.ld_out;
    float s = 0.0f;
    for (uint i = t; i < a.n; i += nt) s += x[i];
    const float mu = tg_sum(s, tmp, t, nt / 32) / float(a.n);
    float v = 0.0f;
    for (uint i = t; i < a.n; i += nt) v += (x[i] - mu) * (x[i] - mu);
    const float inv = 1.0f / precise::sqrt(tg_sum(v, tmp, t, nt / 32) / float(a.n) + a.eps);
    for (uint i = t; i < a.n; i += nt) out[i] = (x[i] - mu) * inv * w[i] + b[i];
}

/* Decode attention of one head over positions 0..n+t-1 for token row t, with one shared K/V head
 * (MQA), no position encoding: one threadgroup per (head, row); each simdgroup scores a strided set
 * of positions with an online softmax, then the simdgroups merge. */
kernel void m5_attend(device const float *q_ [[buffer(0)]], device const float *kc [[buffer(1)]],
                      device const float *vc [[buffer(2)]], device float *out_ [[buffer(3)]],
                      device const uint *sel [[buffer(4)]], constant AttArgs &a [[buffer(5)]],
                      uint2 p [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float m_s[16], l_s[16];
    threadgroup float acc_s[16 * 256];           /* at most 16 simdgroups of a 256-wide head */
    const uint h = p.x, n = a.n + p.y;
    device const float *q = q_ + p.y * a.heads * a.dim;
    device float *out = out_ + p.y * a.heads * a.dim;
    const uint per = a.dim / 32;                    /* 8 for dim 256 */
    float qv[8], acc[8];
    for (uint i = 0; i < per; i++) { qv[i] = q[h * a.dim + lane * per + i]; acc[i] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (uint j = sg; j < n; j += sgs) {
        device const float *k = kc + ulong(j) * a.dim + lane * per;
        float d = 0.0f;
        for (uint i = 0; i < per; i++) d += qv[i] * k[i];
        d = simd_sum(d) * a.scale;
        const float mn = max(m, d), c = precise::exp(m - mn), e = precise::exp(d - mn);
        device const float *v = vc + ulong(j) * a.dim + lane * per;
        for (uint i = 0; i < per; i++) acc[i] = acc[i] * c + e * v[i];
        l = l * c + e;
        m = mn;
    }
    if (lane == 0) { m_s[sg] = m; l_s[sg] = l; }
    for (uint i = 0; i < per; i++) acc_s[sg * a.dim + lane * per + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float M = -INFINITY;
    for (uint s = 0; s < sgs; s++) M = max(M, m_s[s]);
    float L = 0.0f;
    for (uint s = 0; s < sgs; s++) L += l_s[s] * (m_s[s] == -INFINITY ? 0.0f : precise::exp(m_s[s] - M));
    for (uint i = 0; i < per; i++) {
        float o = 0.0f;
        for (uint s = 0; s < sgs; s++)
            o += acc_s[s * a.dim + lane * per + i] * (m_s[s] == -INFINITY ? 0.0f : precise::exp(m_s[s] - M));
        out[h * a.dim + lane * per + i] = o / L;
    }
}

/* ------------------------------------------------------------------ mixture of experts */

struct RouteArgs { uint experts, used, normalize, bias_on_logits; float scale; uint pad[3]; };

/* Top-k experts by sigmoid(logit) + bias (lowest index on ties), weights sigmoid / sum * scale.
 * One threadgroup of `experts` threads (<= 1024) per token row. */
kernel void m5_route(device const float *logits_ [[buffer(0)]], device const float *bias [[buffer(1)]],
                     device int *ids_ [[buffer(2)]], device float *weights_ [[buffer(3)]],
                     constant RouteArgs &a [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                     uint t [[thread_position_in_threadgroup]]) {
    threadgroup float val[1024];
    threadgroup uint best_i[32];
    threadgroup float best_v[32];
    threadgroup float chosen_w[16];
    threadgroup int chosen[16];
    device const float *logits = logits_ + tok * a.experts;
    device int *ids = ids_ + tok * a.used;
    device float *weights = weights_ + tok * a.used;
    const float p = t < a.experts ? m5_sigmoid(logits[t]) : 0.0f;
    float v = t < a.experts ? (a.bias_on_logits ? logits[t] : p) + bias[t] : -INFINITY;
    val[t] = v;
    for (uint k = 0; k < a.used; k++) {
        /* argmax over val, lowest index on ties */
        float bv = val[t];
        uint bi = t;
        for (uint off = 16; off > 0; off /= 2) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (t % 32 == 0) { best_v[t / 32] = bv; best_i[t / 32] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float gv = best_v[0];
            uint gi = best_i[0];
            for (uint s = 1; s < (a.experts + 31) / 32; s++)
                if (best_v[s] > gv || (best_v[s] == gv && best_i[s] < gi)) { gv = best_v[s]; gi = best_i[s]; }
            chosen[k] = int(gi);
            val[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == uint(chosen[k])) chosen_w[k] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        float total = 0.0f;
        for (uint k = 0; k < a.used; k++) total += chosen_w[k];
        for (uint k = 0; k < a.used; k++) {
            ids[k] = chosen[k];
            weights[k] = (a.normalize ? chosen_w[k] / (total + 1e-20f) : chosen_w[k]) * a.scale;
        }
    }
}

struct ExpArgs { uint rows, cols, used, slot_base; float clamp; uint act, pad[2]; };

/* acc = rms(sum_j y[j]) * norm over n latent values: one threadgroup per token row. */
kernel void m5_expert_sum(device const float *y_ [[buffer(0)]], device const float *norm [[buffer(1)]],
                          device float *out_ [[buffer(2)]], constant VecArgs &a [[buffer(3)]],
                          uint tok [[threadgroup_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *y = y_ + tok * a.streams * a.n;
    device float *out = out_ + tok * a.n;
    float ss = 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        float v = 0.0f;
        for (uint j = 0; j < a.streams; j++) v += y[j * a.n + i];       /* streams = used experts */
        out[i] = v;
        ss += v * v;
    }
    ss = tg_sum(ss, tmp, t, nt / 32);
    const float inv = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
    for (uint i = t; i < a.n; i += nt) out[i] = out[i] * inv * norm[i];
}

/* ------------------------------------------------------------------ output */

/* Greedy pick: the index of the largest logit (lowest index on ties). One threadgroup of 1024 per
 * token row; ld_in: floats between rows. */
kernel void m5_argmax(device const float *x_ [[buffer(0)]], device int *out [[buffer(1)]],
                      constant VecArgs &a [[buffer(2)]], uint tok [[threadgroup_position_in_grid]],
                      uint t [[thread_position_in_threadgroup]]) {
    threadgroup float bv_s[32];
    threadgroup uint bi_s[32];
    device const float *x = x_ + tok * a.ld_in;
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = t; i < a.n; i += 1024)
        if (x[i] > bv) { bv = x[i]; bi = i; }
    for (uint off = 16; off > 0; off /= 2) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (t % 32 == 0) { bv_s[t / 32] = bv; bi_s[t / 32] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (uint s = 1; s < 32; s++)
            if (bv_s[s] > bv_s[0] || (bv_s[s] == bv_s[0] && bi_s[s] < bi_s[0])) { bv_s[0] = bv_s[s]; bi_s[0] = bi_s[s]; }
        out[tok] = int(bi_s[0]);
    }
}

/* ================================================================== prefill: T tokens per command
 * The same operations over a block of T tokens (rows of the activations). Dense products become
 * GEMMs on 8x8 simdgroup matrices in FP32 (the decode's numbers, summed in another order). */

#include <metal_simdgroup_matrix>

struct MmArgs { uint rows, cols, tokens, act; uint accumulate; float clamp; uint ldx, ldy; };

/* Y[t, r] (+)= act(X[t, :] . W[r, :]) for t < tokens, W Q8_0. A threadgroup of 4 simdgroups
 * computes 32 rows x 32 tokens; simdgroup s takes rows 8s..8s+7 against the 32 tokens. Each K step
 * stages one Q8_0 block per row (dequantized) and the 32 tokens' inputs in threadgroup memory. */
kernel void m5_mm_q8(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant MmArgs &a [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ws[32 * 32];               /* [row][k] */
    threadgroup float xs[32 * 32];               /* [k][token] */
    threadgroup float out[4][64];
    const uint r0 = tg.x * 32, t0 = tg.y * 32, nb = a.cols / 32;
    simdgroup_float8x8 acc[4];
    for (uint i = 0; i < 4; i++) acc[i] = simdgroup_float8x8(0.0f);
    for (uint b = 0; b < nb; b++) {
        /* 128 threads: each dequantizes 8 weights of one row and copies 8 inputs of one token */
        {
            const uint row = t / 4, part = t % 4;
            const uint gr = r0 + row;
            if (gr < a.rows) {
                device const uchar *blk = w + (ulong(gr) * nb + b) * 34;
                const float d = m5_half(blk);
                for (uint i = 0; i < 8; i++) ws[row * 32 + part * 8 + i] = d * float(as_type<char>(blk[2 + part * 8 + i]));
            } else {
                for (uint i = 0; i < 8; i++) ws[row * 32 + part * 8 + i] = 0.0f;
            }
            const uint tok = t / 4, gt = t0 + tok;
            for (uint i = 0; i < 8; i++)
                xs[(part * 8 + i) * 32 + tok] = gt < a.tokens ? x[ulong(gt) * a.ldx + b * 32 + part * 8 + i] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 A;
            simdgroup_load(A, ws + sg * 8 * 32 + kk * 8, 32);
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 B;
                simdgroup_load(B, xs + kk * 8 * 32 + j * 8, 32);
                simdgroup_multiply_accumulate(acc[j], A, B, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* acc[j] = rows 8sg.. x tokens 8j..; write transposed: y[token][row] */
    const uint lane = t % 32;
    for (uint j = 0; j < 4; j++) {
        simdgroup_store(acc[j], &out[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            const uint rr = e / 8, tt = e % 8;
            const uint gr = r0 + sg * 8 + rr, gt = t0 + j * 8 + tt;
            if (gr < a.rows && gt < a.tokens) {
                float v = out[sg][e];
                if (a.act == 1) v = m5_sq_relu(v, a.clamp);
                device float *dst = y + ulong(gt) * a.ldy + gr;
                *dst = a.accumulate ? *dst + v : v;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* F32 weights (router, decay, beta, indexer weights) for T tokens: one simdgroup per (row, token). */
kernel void m5_mm_f32(device const float *w [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant MmArgs &a [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint r = tg.x * sgs + sg, tok = tg.y;
    if (r >= a.rows || tok >= a.tokens) return;
    device const float4 *row = (device const float4 *)(w + ulong(r) * a.cols);
    device const float4 *xv = (device const float4 *)(x + ulong(tok) * a.ldx);
    float s = 0.0f;
    for (uint i = lane; i < a.cols / 4; i += 32) s += dot(row[i], xv[i]);
    s = simd_sum(s);
    if (lane == 0) y[ulong(tok) * a.ldy + r] = s;
}

/* Embedding of T tokens into their streams ([T][streams][n]). */
kernel void m5_embed_t(device const uchar *table [[buffer(0)]], device const int *tokens [[buffer(1)]],
                       device float *streams [[buffer(2)]], constant VecArgs &a [[buffer(3)]],
                       uint2 p [[thread_position_in_grid]]) {
    const uint i = p.x, t = p.y;
    if (i >= a.n) return;
    device const uchar *b = table + (ulong(tokens[t]) * (a.n / 32) + i / 32) * 34;
    const float v = m5_half(b) * float(as_type<char>(b[2 + i % 32]));
    for (uint s = 0; s < a.streams; s++) streams[(ulong(t) * a.streams + s) * a.n + i] = v;
}

/* m5_read for T tokens: threadgroup t handles token t (streams [T][S][n], outputs [T][n]). */
kernel void m5_read_t(device const float *streams [[buffer(0)]], device const float *read [[buffer(1)]],
                      device const float *norm [[buffer(2)]], device float *out [[buffer(3)]],
                      device const float *read2 [[buffer(4)]], device const float *norm2 [[buffer(5)]],
                      device float *out2 [[buffer(6)]], constant VecArgs &a [[buffer(7)]],
                      uint tok [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    const bool second = a.pad != 0;
    device const float *st = streams + ulong(tok) * a.streams * a.n;
    device float *o = out + ulong(tok) * a.n, *o2 = out2 + ulong(tok) * a.n;
    float ss = 0.0f, ss2 = 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        float v = 0.0f, v2 = 0.0f;
        for (uint s = 0; s < a.streams; s++) {
            const float x = st[s * a.n + i];
            v += x * read[s];
            if (second) v2 += x * read2[s];
        }
        o[i] = v;
        ss += v * v;
        if (second) { o2[i] = v2; ss2 += v2 * v2; }
    }
    ss = tg_sum(ss, tmp, t, nt / 32);
    ss2 = second ? tg_sum(ss2, tmp, t, nt / 32) : 0.0f;
    const float inv = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
    const float inv2 = second ? 1.0f / precise::sqrt(ss2 / float(a.n) + a.eps) : 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        o[i] = o[i] * inv * norm[i];
        if (second) o2[i] = o2[i] * inv2 * norm2[i];
    }
}

kernel void m5_write_t(device float *streams [[buffer(0)]], device const float *retain [[buffer(1)]],
                       device const float *write [[buffer(2)]], device const float *update [[buffer(3)]],
                       constant VecArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    const uint i = p.x, t = p.y;
    if (i >= a.n) return;
    const float u = update[ulong(t) * a.n + i];
    device float *st = streams + ulong(t) * a.streams * a.n;
    for (uint s = 0; s < a.streams; s++) st[s * a.n + i] = st[s * a.n + i] * retain[s] + u * write[s];
}

/* GDP convolution over T tokens in order: each thread one channel, walking its window. */
kernel void m5_gdp_conv_t(device const float *cur [[buffer(0)]], device float *window [[buffer(1)]],
                          device const float *w [[buffer(2)]], device float *mixed [[buffer(3)]],
                          constant GdpArgs &a [[buffer(4)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= a.channels) return;
    const uint T = a.pad;
    float win[8];
    for (uint j = 0; j + 1 < a.taps; j++) win[j] = window[j * a.channels + ch];
    for (uint t = 0; t < T; t++) {
        const float c = cur[ulong(t) * a.channels + ch];
        float acc = 0.0f;
        for (uint j = 0; j + 1 < a.taps; j++) acc += win[j] * w[ch * a.taps + j];
        acc += c * w[ch * a.taps + a.taps - 1];
        mixed[ulong(t) * a.channels + ch] = m5_silu(acc);
        for (uint j = 0; j + 2 < a.taps; j++) win[j] = win[j + 1];
        win[a.taps - 2] = c;
    }
    for (uint j = 0; j + 1 < a.taps; j++) window[j * a.channels + ch] = win[j];
}

kernel void m5_gdp_qk_norm_t(device float *mixed [[buffer(0)]], constant GdpArgs &a [[buffer(1)]],
                             uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint v = p.x, t = p.y;
    if (v >= a.heads + a.steps * a.heads) return;
    device float *x = mixed + ulong(t) * a.channels + v * a.dk;
    float ss = 0.0f;
    for (uint i = lane; i < a.dk; i += 32) ss += x[i] * x[i];
    ss = simd_sum(ss);
    float f = 1.0f / precise::sqrt(ss + 1e-6f);
    if (v < a.heads) f /= precise::sqrt(float(a.dk));
    for (uint i = lane; i < a.dk; i += 32) x[i] *= f;
}

/* The scan over T tokens in order (decay [T][heads], beta [T][steps*heads], y [T][heads*dv]). */
kernel void m5_gdp_scan_t(device const float *mixed [[buffer(0)]], device float *state [[buffer(1)]],
                          device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
                          device const float *a_log [[buffer(4)]], device const float *dt_bias [[buffer(5)]],
                          device float *y [[buffer(6)]], constant GdpArgs &a [[buffer(7)]],
                          uint2 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint h = pos.y, j = pos.x * sgs + sg, T = a.pad;
    if (j >= a.dv) return;
    const uint per = a.dk / 32;
    device float *S = state + (ulong(h) * a.dv + j) * a.dk;
    float s[8];
    for (uint i = 0; i < per; i++) s[i] = S[lane * per + i];
    const float A = precise::exp(a_log[h]);
    for (uint t = 0; t < T; t++) {
        const float x = decay[t * a.heads + h] + dt_bias[h];
        const float sp = x > 20.0f ? x : precise::log(1.0f + precise::exp(x));
        const float g = precise::exp(-A * sp);
        for (uint i = 0; i < per; i++) s[i] *= g;
        device const float *m = mixed + ulong(t) * a.channels;
        device const float *q = m + h * a.dk;
        device const float *k = m + a.heads * a.dk;
        device const float *v = m + a.heads * a.dk + a.steps * a.heads * a.dk;
        for (uint r = 0; r < a.steps; r++) {
            device const float *kr = k + (r * a.heads + h) * a.dk + lane * per;
            float mem = 0.0f;
            for (uint i = 0; i < per; i++) mem += s[i] * kr[i];
            mem = simd_sum(mem);
            const float delta = (v[(r * a.heads + h) * a.dv + j] - mem) * m5_sigmoid(beta[t * a.steps * a.heads + r * a.heads + h]);
            for (uint i = 0; i < per; i++) s[i] += kr[i] * delta;
        }
        float o = 0.0f;
        for (uint i = 0; i < per; i++) o += s[i] * q[lane * per + i];
        o = simd_sum(o);
        if (lane == 0) y[ulong(t) * a.heads * a.dv + h * a.dv + j] = o;
    }
    for (uint i = 0; i < per; i++) S[lane * per + i] = s[i];
}

kernel void m5_gdp_out_t(device float *y [[buffer(0)]], device const float *gate [[buffer(1)]],
                         device const float *o_norm [[buffer(2)]], constant GdpArgs &a [[buffer(3)]],
                         uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = p.x, t = p.y;
    if (h >= a.heads) return;
    const ulong base = ulong(t) * a.heads * a.dv + h * a.dv;
    device float *x = y + base;
    float ss = 0.0f;
    for (uint i = lane; i < a.dv; i += 32) {
        const float v = x[i] * m5_silu(gate[base + i]);
        x[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv = 1.0f / precise::sqrt(ss / float(a.dv) + a.eps);
    for (uint i = lane; i < a.dv; i += 32) x[i] = x[i] * inv * o_norm[h * a.dv + i];
}

/* LayerNorm of T rows of n values (rows at stride n). */
kernel void m5_layer_norm_t(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                            device const float *b [[buffer(2)]], device float *out [[buffer(3)]],
                            constant VecArgs &a [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                            uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *xr = x + ulong(tok) * a.n;
    device float *o = out + ulong(tok) * a.n;
    float s = 0.0f;
    for (uint i = t; i < a.n; i += nt) s += xr[i];
    const float mu = tg_sum(s, tmp, t, nt / 32) / float(a.n);
    float v = 0.0f;
    for (uint i = t; i < a.n; i += nt) v += (xr[i] - mu) * (xr[i] - mu);
    const float inv = 1.0f / precise::sqrt(tg_sum(v, tmp, t, nt / 32) / float(a.n) + a.eps);
    for (uint i = t; i < a.n; i += nt) o[i] = (xr[i] - mu) * inv * w[i] + b[i];
}

/* Causal attention of T new tokens (positions pos..pos+T-1) over the cache: threadgroup (head,
 * token) like m5_attend with n = pos + token + 1. q [T][heads*dim], out [T][heads*dim]. */
kernel void m5_attend_t(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                        device const float *vc [[buffer(2)]], device float *out [[buffer(3)]],
                        constant AttArgs &a [[buffer(4)]],
                        uint2 p [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float m_s[16], l_s[16];
    threadgroup float acc_s[16 * 256];
    const uint h = p.x, tok = p.y, n = a.pos + tok + 1, per = a.dim / 32;
    device const float *qh = q + (ulong(tok) * a.heads + h) * a.dim;
    float qv[8], acc[8];
    for (uint i = 0; i < per; i++) { qv[i] = qh[lane * per + i]; acc[i] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (uint j = sg; j < n; j += sgs) {
        device const float *k = kc + ulong(j) * a.dim + lane * per;
        float d = 0.0f;
        for (uint i = 0; i < per; i++) d += qv[i] * k[i];
        d = simd_sum(d) * a.scale;
        const float mn = max(m, d), c = precise::exp(m - mn), e = precise::exp(d - mn);
        device const float *v = vc + ulong(j) * a.dim + lane * per;
        for (uint i = 0; i < per; i++) acc[i] = acc[i] * c + e * v[i];
        l = l * c + e;
        m = mn;
    }
    if (lane == 0) { m_s[sg] = m; l_s[sg] = l; }
    for (uint i = 0; i < per; i++) acc_s[sg * a.dim + lane * per + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float M = -INFINITY;
    for (uint s = 0; s < sgs; s++) M = max(M, m_s[s]);
    float L = 0.0f;
    for (uint s = 0; s < sgs; s++) L += l_s[s] * (m_s[s] == -INFINITY ? 0.0f : precise::exp(m_s[s] - M));
    for (uint i = 0; i < per; i++) {
        float o = 0.0f;
        for (uint s = 0; s < sgs; s++)
            o += acc_s[s * a.dim + lane * per + i] * (m_s[s] == -INFINITY ? 0.0f : precise::exp(m_s[s] - M));
        out[(ulong(tok) * a.heads + h) * a.dim + lane * per + i] = o / L;
    }
}

/* Routing of T tokens: threadgroup t routes token t (logits [T][experts], ids/weights [T][used]). */
kernel void m5_route_t(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                       device int *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                       constant RouteArgs &a [[buffer(4)]], uint tok [[threadgroup_position_in_grid]],
                       uint t [[thread_position_in_threadgroup]]) {
    threadgroup float val[1024];
    threadgroup uint best_i[32];
    threadgroup float best_v[32];
    threadgroup float chosen_w[16];
    threadgroup int chosen[16];
    device const float *lg = logits + ulong(tok) * a.experts;
    const float p = t < a.experts ? m5_sigmoid(lg[t]) : 0.0f;
    val[t] = t < a.experts ? (a.bias_on_logits ? lg[t] : p) + bias[t] : -INFINITY;
    for (uint k = 0; k < a.used; k++) {
        float bv = val[t];
        uint bi = t;
        for (uint off = 16; off > 0; off /= 2) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (t % 32 == 0) { best_v[t / 32] = bv; best_i[t / 32] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float gv = best_v[0];
            uint gi = best_i[0];
            for (uint s = 1; s < (a.experts + 31) / 32; s++)
                if (best_v[s] > gv || (best_v[s] == gv && best_i[s] < gi)) { gv = best_v[s]; gi = best_i[s]; }
            chosen[k] = int(gi);
            val[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == uint(chosen[k])) chosen_w[k] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        float total = 0.0f;
        for (uint k = 0; k < a.used; k++) total += chosen_w[k];
        for (uint k = 0; k < a.used; k++) {
            ids[tok * a.used + k] = chosen[k];
            weights[tok * a.used + k] = (a.normalize ? chosen_w[k] / (total + 1e-20f) : chosen_w[k]) * a.scale;
        }
    }
}

kernel void m5_expert_sum_t(device const float *y [[buffer(0)]], device const float *norm [[buffer(1)]],
                            device float *out [[buffer(2)]], constant VecArgs &a [[buffer(3)]],
                            uint tok [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *yt = y + ulong(tok) * a.streams * a.n;
    device float *o = out + ulong(tok) * a.n;
    float ss = 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        float v = 0.0f;
        for (uint j = 0; j < a.streams; j++) v += yt[j * a.n + i];
        o[i] = v;
        ss += v * v;
    }
    ss = tg_sum(ss, tmp, t, nt / 32);
    const float inv = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
    for (uint i = t; i < a.n; i += nt) o[i] = o[i] * inv * norm[i];
}

/* ================================================================== sparse attention: the indexer
 * Past dsa.top_k positions, each token attends only to the top_k positions with the highest
 * indexer score sum_h relu(q_h . k_s) * w_h (ties: the lowest position), as src/m5_cpu.c. */

struct IdxArgs { uint heads, dim, tokens, pos; float wscale; uint topk, ld, pad; };

/* scores[t][s] for s <= pos + t (one thread per position and token). qi [T][heads*dim], w [T][heads]. */
kernel void m5_idx_scores_t(device const float *qi [[buffer(0)]], device const float *w [[buffer(1)]],
                            device const float *ik [[buffer(2)]], device float *scores [[buffer(3)]],
                            constant IdxArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    const uint s = p.x, t = p.y;
    if (t >= a.tokens || s > a.pos + t) return;
    device const float *k = ik + ulong(s) * a.dim;
    float score = 0.0f;
    for (uint h = 0; h < a.heads; h++) {
        device const float *q = qi + (ulong(t) * a.heads + h) * a.dim;
        float d = 0.0f;
        for (uint i = 0; i < a.dim; i++) d += q[i] * k[i];
        score += max(d, 0.0f) * (w[t * a.heads + h] * a.wscale);
    }
    scores[ulong(t) * a.ld + s] = score;
}

static inline uint m5_order(float f) {           /* larger float -> larger key; -0 == +0 */
    if (f == 0.0f) f = 0.0f;
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* The top_k of scores[t][0..pos+t] into sel[t] (threadgroup t, 1024 threads): a 4-pass radix
 * select finds the k-th largest key, then the positions above it and, in position order, enough
 * of the ones equal to it are written. */
kernel void m5_topk_t(device const float *scores [[buffer(0)]], device uint *sel [[buffer(1)]],
                      constant IdxArgs &a [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                      uint i [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_[4];                  /* prefix, mask, remaining, bin */
    threadgroup uint sums[32];
    const uint n = a.pos + t + 1;
    device const float *sc = scores + ulong(t) * a.ld;
    device uint *out = sel + ulong(t) * a.topk;
    if (i == 0) { shared_[0] = 0; shared_[1] = 0; shared_[2] = a.topk; }
    for (int pass = 3; pass >= 0; pass--) {
        const uint shift = uint(pass) * 8;
        for (uint b = i; b < 256; b += 1024) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = shared_[0], mask = shared_[1];
        for (uint s = i; s < n; s += 1024) {
            const uint key = m5_order(sc[s]);
            if ((key & mask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i == 0) {
            uint left = shared_[2], b = 256;
            while (b > 0) {
                const uint c = atomic_load_explicit(&hist[b - 1], memory_order_relaxed);
                if (c >= left) break;
                left -= c;
                b--;
            }
            shared_[0] = prefix | ((b - 1) << shift);
            shared_[1] = mask | (255u << shift);
            shared_[2] = left;                     /* how many of the keys == bin still to take */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = shared_[0], need_eq = shared_[2];
    /* compaction in position order: running counts of "above" and of "equal" taken so far */
    uint above_base = 0, eq_base = 0;
    const uint above_total = a.topk - need_eq;
    for (uint chunk = 0; chunk < n; chunk += 1024) {
        const uint s = chunk + i;
        const uint key = s < n ? m5_order(sc[s]) : 0u;
        const uint is_above = s < n && key > thr, is_eq = s < n && key == thr;
        /* exclusive prefix sums of the two flags over the 1024 threads */
        const uint pa = simd_prefix_exclusive_sum(is_above), pe = simd_prefix_exclusive_sum(is_eq);
        const uint ta = simd_sum(is_above), te = simd_sum(is_eq);
        if (lane == 0) sums[sg] = ta | (te << 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint oa = 0, oe = 0, ca = 0, ce = 0;
        for (uint k = 0; k < 32; k++) {
            const uint v = sums[k];
            if (k < sg) { oa += v & 0xffffu; oe += v >> 16; }
            ca += v & 0xffffu; ce += v >> 16;
        }
        if (is_above) out[above_base + oa + pa] = s;
        const uint eq_rank = eq_base + oe + pe;
        if (is_eq && eq_rank < need_eq) out[above_total + eq_rank] = s;
        above_base += ca;
        eq_base += ce;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Attention of T tokens over their selected positions (sel [T][topk]). */
kernel void m5_attend_sel_t(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                            device const float *vc [[buffer(2)]], device float *out [[buffer(3)]],
                            device const uint *sel [[buffer(4)]], constant AttArgs &a [[buffer(5)]],
                            uint2 p [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float m_s[16], l_s[16];
    threadgroup float acc_s[16 * 256];
    const uint h = p.x, tok = p.y, per = a.dim / 32;
    device const uint *st = sel + ulong(tok) * a.n;      /* a.n = top_k */
    device const float *qh = q + (ulong(tok) * a.heads + h) * a.dim;
    float qv[8], acc[8];
    for (uint i = 0; i < per; i++) { qv[i] = qh[lane * per + i]; acc[i] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (uint j = sg; j < a.n; j += sgs) {
        const uint pos = st[j];
        device const float *k = kc + ulong(pos) * a.dim + lane * per;
        float d = 0.0f;
        for (uint i = 0; i < per; i++) d += qv[i] * k[i];
        d = simd_sum(d) * a.scale;
        const float mn = max(m, d), c = precise::exp(m - mn), e = precise::exp(d - mn);
        device const float *v = vc + ulong(pos) * a.dim + lane * per;
        for (uint i = 0; i < per; i++) acc[i] = acc[i] * c + e * v[i];
        l = l * c + e;
        m = mn;
    }
    if (lane == 0) { m_s[sg] = m; l_s[sg] = l; }
    for (uint i = 0; i < per; i++) acc_s[sg * a.dim + lane * per + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float M = -INFINITY;
    for (uint s = 0; s < sgs; s++) M = max(M, m_s[s]);
    float L = 0.0f;
    for (uint s = 0; s < sgs; s++) L += l_s[s] * (m_s[s] == -INFINITY ? 0.0f : precise::exp(m_s[s] - M));
    for (uint i = 0; i < per; i++) {
        float o = 0.0f;
        for (uint s = 0; s < sgs; s++)
            o += acc_s[s * a.dim + lane * per + i] * (m_s[s] == -INFINITY ? 0.0f : precise::exp(m_s[s] - M));
        out[(ulong(tok) * a.heads + h) * a.dim + lane * per + i] = o / L;
    }
}

struct GroupArgs { uint rows, cols, groups, used; float clamp; uint act, pad[2]; };

/* Grouped expert GEMM on simdgroup matrices (prefill): a threadgroup of 4 simdgroups computes 32
 * rows of one expert for up to 32 of its pairs (tile y: tiles[3y] = pool slot, first pair in `pairs`,
 * count <= 32). Each K step decodes one MXFP4 block of each of the 32 rows into threadgroup memory
 * and gathers the 32 pairs' inputs: up (act 1) reads the pair's token row of x and applies the
 * clamped squared ReLU; down (act 0) reads the pair's row and scales by its routing weight.
 * tests/m5_kbench.m (M5_KB_PREFILL, bench/m5/prefill_20261218): 0.97 ms per token in commands of 1024
 * tokens; the kernels it replaced (one weight row per simdgroup run over the expert's pairs) 6.6. */
kernel void m5_expert_mm(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], device const uint *tiles [[buffer(3)]],
                         device const uint *pairs [[buffer(4)]], device const float *weights [[buffer(5)]],
                         constant GroupArgs &a [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ws[32 * 32];               /* [row][k] */
    threadgroup float xs[32 * 32];               /* [k][pair] */
    threadgroup float out[4][64];
    threadgroup uint pr[32];
    const uint r0 = tg.x * 32, slot = tiles[tg.y * 3], first = tiles[tg.y * 3 + 1], count = tiles[tg.y * 3 + 2];
    const uint nb = a.cols / 32;
    if (t < 32) pr[t] = t < count ? pairs[first + t] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[4];
    for (uint i = 0; i < 4; i++) acc[i] = simdgroup_float8x8(0.0f);
    const uint row = t / 4, part = t % 4;        /* weights: row, 8 columns; inputs: pair `row`, 8 columns */
    device const uchar *wrow = w + (ulong(slot) * a.rows + r0 + row) * nb * 17;
    const bool have_row = r0 + row < a.rows, have_pair = row < count;
    device const float *xrow = x + ulong(a.act ? pr[row] / a.used : pr[row]) * a.cols;
    for (uint b = 0; b < nb; b++) {
        if (have_row) {
            device const uchar *blk = wrow + b * 17;
            const float scale = m5_e8m0(blk[0]);
            const uint shift = part < 2 ? 0u : 4u, base = (part % 2) * 8;   /* column j: low nibble of byte j, 16+j high */
            for (uint i = 0; i < 8; i++) ws[row * 32 + part * 8 + i] = M5_E2M1[(blk[1 + base + i] >> shift) & 15u] * scale;
        } else {
            for (uint i = 0; i < 8; i++) ws[row * 32 + part * 8 + i] = 0.0f;
        }
        for (uint i = 0; i < 8; i++) xs[(part * 8 + i) * 32 + row] = have_pair ? xrow[b * 32 + part * 8 + i] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 A;
            simdgroup_load(A, ws + sg * 8 * 32 + kk * 8, 32);
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 B;
                simdgroup_load(B, xs + kk * 8 * 32 + j * 8, 32);
                simdgroup_multiply_accumulate(acc[j], A, B, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint lane = t % 32;
    for (uint j = 0; j < 4; j++) {
        simdgroup_store(acc[j], &out[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            const uint rr = e / 8, pp = j * 8 + e % 8, gr = r0 + sg * 8 + rr;
            if (gr < a.rows && pp < count) {
                const uint pair = pr[pp];
                const float v = out[sg][e];
                y[ulong(pair) * a.rows + gr] = a.act ? m5_sq_relu(v, a.clamp) : v * weights[pair];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ================================================================== decode experts
 * Measured on one token's reads (10 experts x 28 blocks, tests/m5_kbench.m): one row per simdgroup
 * with a table decode 169 GB/s; an integer-arithmetic decode 105-131 GB/s (more ALU than the table);
 * up with 8 lanes per row 198 GB/s; down with 4 rows sharing each input block 240 GB/s (8 rows: same).
 * The input of an expert row is 7x its weight bytes, so sharing it is what counts. */
static inline float mx4_block_dot(device const uchar *blk, device const float *x) {
    const float scale = m5_e8m0(blk[0]);
    device const packed_uchar4 *c4 = (device const packed_uchar4 *)(blk + 1);
    device const float4 *lo = (device const float4 *)x, *hi = (device const float4 *)(x + 16);
    float s = 0.0f;
    for (uint i = 0; i < 4; i++) {
        const uchar4 c = uchar4(c4[i]);
        const float4 a = float4(M5_E2M1[c.x & 15u], M5_E2M1[c.y & 15u], M5_E2M1[c.z & 15u], M5_E2M1[c.w & 15u]);
        const float4 b = float4(M5_E2M1[c.x >> 4], M5_E2M1[c.y >> 4], M5_E2M1[c.z >> 4], M5_E2M1[c.w >> 4]);
        s += dot(a, lo[i]) + dot(b, hi[i]);
    }
    return s * scale;
}

/* Up projection (latent -> hidden): a simdgroup takes 4 rows, 8 lanes per row, each lane every 8th
 * block of its row; ids/slots as in the grouped prefill kernels (slot_base 0xffffffff: expert ids). */
kernel void m5_expert_up(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *h [[buffer(2)]], device const int *ids [[buffer(3)]],
                          device const uint *slots [[buffer(4)]], constant ExpArgs &a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint r = (tg.x * sgs + sg) * 4 + lane / 8, sub = lane % 8, j = tg.y;
    const uint nb = a.cols / 32;
    const uint e = a.slot_base == 0xffffffffu ? uint(ids[j]) : slots[a.slot_base + j];
    device const float *xt = x + (j / a.used) * a.cols;      /* pair j = token j / used */
    float s = 0.0f;
    if (r < a.rows) {
        device const uchar *row = w + (ulong(e) * a.rows + r) * nb * 17;
        for (uint b = sub; b < nb; b += 8) s += mx4_block_dot(row + b * 17, xt + b * 32);
    }
    s += simd_shuffle_xor(s, 4);
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    if (sub == 0 && r < a.rows) h[j * a.rows + r] = a.act ? m5_sq_relu(s, a.clamp) : s;
}


/* Down: 4 rows per simdgroup share each input block loaded into registers. */
static inline float mx4_dot_regs(device const uchar *blk, thread const float4 *xr) {
    const float scale = m5_e8m0(blk[0]);
    device const packed_uchar4 *c4 = (device const packed_uchar4 *)(blk + 1);
    float s = 0.0f;
    for (uint i = 0; i < 4; i++) {
        const uchar4 c = uchar4(c4[i]);
        s += dot(float4(M5_E2M1[c.x & 15u], M5_E2M1[c.y & 15u], M5_E2M1[c.z & 15u], M5_E2M1[c.w & 15u]), xr[i]);
        s += dot(float4(M5_E2M1[c.x >> 4], M5_E2M1[c.y >> 4], M5_E2M1[c.z >> 4], M5_E2M1[c.w >> 4]), xr[4 + i]);
    }
    return s * scale;
}


kernel void m5_expert_down(device const uchar *w [[buffer(0)]], device const float *h [[buffer(1)]],
                            device float *y [[buffer(2)]], device const int *ids [[buffer(3)]],
                            device const uint *slots [[buffer(4)]], device const float *weights [[buffer(5)]],
                            constant ExpArgs &a [[buffer(6)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint r0 = (tg.x * sgs + sg) * 4, j = tg.y, nb = a.cols / 32;
    const uint e = a.slot_base == 0xffffffffu ? uint(ids[j]) : slots[a.slot_base + j];
    device const float *x = h + j * a.cols;
    device const uchar *base = w + (ulong(e) * a.rows + r0) * nb * 17;
    float s[4] = {0, 0, 0, 0};
    for (uint b = lane; b < nb; b += 32) {
        float4 xr[8];
        device const float4 *xb = (device const float4 *)(x + b * 32);
        for (uint i = 0; i < 4; i++) { xr[i] = xb[i]; xr[4 + i] = xb[4 + i]; }
        for (uint r = 0; r < 4; r++) if (r0 + r < a.rows) s[r] += mx4_dot_regs(base + (ulong(r) * nb + b) * 17, xr);
    }
    for (uint r = 0; r < 4; r++) {
        const float v = simd_sum(s[r]);
        if (lane == r && r0 + r < a.rows) y[j * a.rows + r0 + r] = v * weights[j];
    }
}


/* ================================================================== prefill on the Neural Accelerators
 * Metal 4 TensorOps (matmul2d) with FP32 operands: the tensor units take x straight from device
 * memory and the decoded weight tile from threadgroup memory, and sum in the simdgroup GEMM's order
 * (Qwen's prefill: bit-identical logits, src/qwen4_matvec.metal gemm_naxd; tile layout from DwarfStar
 * fc80bd6, metal/qwen4.metal kernel_qwen4_moe_mm_mid_nax_t). K is a multiple of 32, the matmul's k. */

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

/* Y[t, r] (+)= act(X[t, :] . W[r, :]) for t < tokens, W Q8_0: a threadgroup of 4 simdgroups takes 64
 * rows x 64 tokens. */
kernel void m5_mm_nax_q8(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], constant MmArgs &a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float ws[64 * 32];
    const uint n0 = tg.x * 64, m0 = tg.y * 64;
    if (n0 >= a.rows || m0 >= a.tokens) return;
    const uint nt = min(64u, a.rows - n0), mt = min(64u, a.tokens - m0), nb = a.cols / 32;
    auto tx = tensor<device float, dextents<int32_t, 2>, tensor_inline>(x + ulong(m0) * a.ldx,
        dextents<int32_t, 2>(int(a.cols), int(mt)), array<int32_t, 2>({1, int(a.ldx)}));
    auto ty = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y + ulong(m0) * a.ldy + n0,
        dextents<int32_t, 2>(int(nt), int(mt)), array<int32_t, 2>({1, int(a.ldy)}));
    auto tw = tensor(ws, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint r = t / 2, h = (t % 2) * 16;      /* one Q8_0 block per weight row, two threads per block */
    for (uint b = 0; b < nb; b++) {
        device const uchar *q = w + (ulong(n0 + r) * nb + b) * 34;
        const float d = r < nt ? m5_half(q) : 0.0f;
        for (uint i = 0; i < 16; i++) ws[r * 32 + h + i] = r < nt ? d * float(as_type<char>(q[2 + h + i])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(b * 32), 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.act == 1)
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = m5_sq_relu(acc[i], a.clamp);
    if (a.accumulate) {
        auto prev = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
        prev.load(ty.slice(0, 0));
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] += prev[i];
    }
    acc.store(ty.slice(0, 0));
}

/* Measurement: 128 weight rows per threadgroup. */
kernel void m5_mm_naxn128_q8(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], constant MmArgs &a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float ws[128 * 32];
    const uint n0 = tg.x * 128, m0 = tg.y * 64;
    if (n0 >= a.rows || m0 >= a.tokens) return;
    const uint nt = min(128u, a.rows - n0), mt = min(64u, a.tokens - m0), nb = a.cols / 32;
    auto tx = tensor<device float, dextents<int32_t, 2>, tensor_inline>(x + ulong(m0) * a.ldx,
        dextents<int32_t, 2>(int(a.cols), int(mt)), array<int32_t, 2>({1, int(a.ldx)}));
    auto ty = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y + ulong(m0) * a.ldy + n0,
        dextents<int32_t, 2>(int(nt), int(mt)), array<int32_t, 2>({1, int(a.ldy)}));
    auto tw = tensor(ws, dextents<int32_t, 2>(32, 128));
    matmul2d<matmul2d_descriptor(64, 128, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint r = t, h = 0;                    /* one Q8_0 block per weight row and thread */
    for (uint b = 0; b < nb; b++) {
        device const uchar *q = w + (ulong(n0 + r) * nb + b) * 34;
        const float d = r < nt ? m5_half(q) : 0.0f;
        for (uint i = 0; i < 32; i++) ws[r * 32 + h + i] = r < nt ? d * float(as_type<char>(q[2 + h + i])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(b * 32), 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.act == 1)
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = m5_sq_relu(acc[i], a.clamp);
    if (a.accumulate) {
        auto prev = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
        prev.load(ty.slice(0, 0));
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] += prev[i];
    }
    acc.store(ty.slice(0, 0));
}

/* Measurement: 128 tokens per threadgroup. */
kernel void m5_mm_nax128_q8(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], constant MmArgs &a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float ws[64 * 32];
    const uint n0 = tg.x * 64, m0 = tg.y * 128;
    if (n0 >= a.rows || m0 >= a.tokens) return;
    const uint nt = min(64u, a.rows - n0), mt = min(128u, a.tokens - m0), nb = a.cols / 32;
    auto tx = tensor<device float, dextents<int32_t, 2>, tensor_inline>(x + ulong(m0) * a.ldx,
        dextents<int32_t, 2>(int(a.cols), int(mt)), array<int32_t, 2>({1, int(a.ldx)}));
    auto ty = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y + ulong(m0) * a.ldy + n0,
        dextents<int32_t, 2>(int(nt), int(mt)), array<int32_t, 2>({1, int(a.ldy)}));
    auto tw = tensor(ws, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(128, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint r = t / 2, h = (t % 2) * 16;      /* one Q8_0 block per weight row, two threads per block */
    for (uint b = 0; b < nb; b++) {
        device const uchar *q = w + (ulong(n0 + r) * nb + b) * 34;
        const float d = r < nt ? m5_half(q) : 0.0f;
        for (uint i = 0; i < 16; i++) ws[r * 32 + h + i] = r < nt ? d * float(as_type<char>(q[2 + h + i])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(b * 32), 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.act == 1)
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = m5_sq_relu(acc[i], a.clamp);
    if (a.accumulate) {
        auto prev = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
        prev.load(ty.slice(0, 0));
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] += prev[i];
    }
    acc.store(ty.slice(0, 0));
}

/* The routed experts of a prefill command on the tensor units. The host sorts the command's pairs by
 * expert; m5_expert_gather copies each pair's input row in that order, so a tile (tiles[3y] = pool
 * slot, first sorted pair, count <= 32) reads and writes contiguous rows: 64 weight rows of the
 * expert x its pairs. Up (act 1) applies the clamped squared ReLU; m5_expert_sum_sorted then sums
 * each token's outputs with their routing weights. */
kernel void m5_expert_gather(device const float *x [[buffer(0)]], device float *xs [[buffer(1)]],
                             device const uint *pairs [[buffer(2)]], constant GroupArgs &a [[buffer(3)]],
                             uint2 p [[thread_position_in_grid]]) {
    if (p.x >= a.cols) return;
    xs[ulong(p.y) * a.cols + p.x] = x[ulong(pairs[p.y] / a.used) * a.cols + p.x];
}

kernel void m5_expert_nax(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]], device const uint *tiles [[buffer(3)]],
                          constant GroupArgs &a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float ws[64 * 32];
    const uint n0 = tg.x * 64, slot = tiles[tg.y * 3], first = tiles[tg.y * 3 + 1], count = tiles[tg.y * 3 + 2];
    const uint nb = a.cols / 32;
    auto tx = tensor<device float, dextents<int32_t, 2>, tensor_inline>(x + ulong(first) * a.cols,
        dextents<int32_t, 2>(int(a.cols), int(count)), array<int32_t, 2>({1, int(a.cols)}));
    auto ty = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y + ulong(first) * a.rows + n0,
        dextents<int32_t, 2>(64, int(count)), array<int32_t, 2>({1, int(a.rows)}));
    auto tw = tensor(ws, dextents<int32_t, 2>(32, 64));
    matmul2d<matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint row = t / 2, half_ = t % 2;       /* one MXFP4 block per weight row, two threads per block */
    device const uchar *wrow = w + (ulong(slot) * a.rows + n0 + row) * nb * 17;
    for (uint b = 0; b < nb; b++) {
        device const uchar *blk = wrow + b * 17;
        const float scale = m5_e8m0(blk[0]);
        for (uint i = 0; i < 8; i++) {           /* bytes 8*half_ .. +7: columns j (low nibble) and 16 + j (high) */
            const uint j = half_ * 8 + i, c = blk[1 + j];
            ws[row * 32 + j] = M5_E2M1[c & 15u] * scale;
            ws[row * 32 + 16 + j] = M5_E2M1[c >> 4] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(int(b * 32), 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.act)
        for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = m5_sq_relu(acc[i], a.clamp);
    acc.store(ty.slice(0, 0));
}

/* acc[t] = rms(sum_j weight[t*U+j] * ys[pos[t*U+j]]) * norm: the down outputs in sorted order (pos: a
 * pair's sorted position), one threadgroup per token. */
kernel void m5_expert_sum_sorted(device const float *ys [[buffer(0)]], device const float *norm [[buffer(1)]],
                                 device float *out_ [[buffer(2)]], device const uint *pos [[buffer(3)]],
                                 device const float *weights [[buffer(4)]], constant VecArgs &a [[buffer(5)]],
                                 uint tok [[threadgroup_position_in_grid]],
                                 uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device float *out = out_ + ulong(tok) * a.n;
    float ss = 0.0f;
    for (uint i = t; i < a.n; i += nt) {
        float v = 0.0f;
        for (uint j = 0; j < a.streams; j++) {   /* streams = used experts */
            const uint pair = tok * a.streams + j;
            v += ys[ulong(pos[pair]) * a.n + i] * weights[pair];
        }
        out[i] = v;
        ss += v * v;
    }
    ss = tg_sum(ss, tmp, t, nt / 32);
    const float inv = 1.0f / precise::sqrt(ss / float(a.n) + a.eps);
    for (uint i = t; i < a.n; i += nt) out[i] = out[i] * inv * norm[i];
}

/* Measurement only (tests/m5_kbench.m): m5_mm_nax_q8 with both operands staged as half (x rounded
 * to half: a different numeric mode, not a reordering). */
kernel void m5_mm_naxh_q8(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]], constant MmArgs &a [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 32], xs[64 * 32];
    const uint n0 = tg.x * 64, m0 = tg.y * 64;
    if (n0 >= a.rows || m0 >= a.tokens) return;
    const uint nt = min(64u, a.rows - n0), mt = min(64u, a.tokens - m0), nb = a.cols / 32;
    auto tx = tensor(xs, dextents<int32_t, 2>(32, 64));
    auto tw = tensor(ws, dextents<int32_t, 2>(32, 64));
    auto ty = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y + ulong(m0) * a.ldy + n0,
        dextents<int32_t, 2>(int(nt), int(mt)), array<int32_t, 2>({1, int(a.ldy)}));
    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint r = t / 2, h = (t % 2) * 16;
    for (uint b = 0; b < nb; b++) {
        device const uchar *q = w + (ulong(n0 + r) * nb + b) * 34;
        const float d = r < nt ? m5_half(q) : 0.0f;
        for (uint i = 0; i < 16; i++) ws[r * 32 + h + i] = half(r < nt ? d * float(as_type<char>(q[2 + h + i])) : 0.0f);
        for (uint i = 0; i < 16; i++) xs[r * 32 + h + i] = half(r < mt ? x[ulong(m0 + r) * a.ldx + b * 32 + h + i] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tx.slice(0, 0);
        auto sw = tw.slice(0, 0);
        mm.run(sx, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(ty.slice(0, 0));
}
