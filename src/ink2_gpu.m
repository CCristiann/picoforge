/* ink2_gpu.m — one Inkling 2 decoding step on Metal, encoded as one command buffer.
 *
 * The host walks the same loop schedule as ink2_cpu.c and encodes, in order, one kernel per
 * operation of src/ink2.metal (a serial compute encoder: each dispatch sees the previous one's
 * writes). Everything the host decides is data-independent: the number of attention-residual
 * blocks at each step, where a pass restarts, which cache slot an application uses. Weights are
 * the GGUF's own bytes (gpu_weights views); activations live in one shared buffer carved into
 * named regions, the caches in two more (keys/values, short-conv histories). */
#import <Metal/Metal.h>
#include "ink2_gpu.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BLOCKS 64            /* ink2.metal INK2_MAX_STATES */

typedef struct { id<MTLBuffer> b; NSUInteger off; } Buf;
typedef struct { uint32_t type, rows, cols, k; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertArgs;

/* activation regions, in floats from the start of `act` */
typedef struct {
    size_t h, new_h, q_in, k_in, v_in, a, resid, m_in, x, moe_out, tmp, cat, z, f, g, res3, msgs;
    size_t blocks, pre_h, pre_blocks, prev_h, prev_blocks, stack;
    size_t q, k, v, rel, profile, sink, att, gate, dyn, router, weights, act, scores, logits, trace;
    size_t total;
} Regions;

struct Ink2Gpu {
    const Ink2Model *m;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
    GpuWeightStore *store;
    id<MTLBuffer> act, kv, conv, ids;
    Regions r;
    size_t *k_off, *v_off, *conv_off[4];         /* per slot, in floats */
    uint32_t n_ctx, pos;
};

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static uint32_t max_u(uint32_t a, uint32_t b) { return a > b ? a : b; }

static void carve(const Ink2Config *c, uint32_t n_ctx, size_t steps, Regions *r) {
    uint32_t H = c->hidden, A = max_u(c->heads * c->head_dim, c->heads_swa * c->head_dim_swa);
    uint32_t heads = max_u(c->heads, c->heads_swa), kv = max_u(c->kv_heads * c->head_dim, c->kv_heads_swa * c->head_dim_swa);
    size_t at = 0;
#define TAKE(f, n) do { r->f = at; at += ((size_t)(n) + 63) / 64 * 64; } while (0)
    TAKE(h, H); TAKE(new_h, H); TAKE(q_in, H); TAKE(k_in, H); TAKE(v_in, H); TAKE(a, H); TAKE(resid, H);
    TAKE(m_in, H); TAKE(x, H); TAKE(moe_out, H); TAKE(tmp, H); TAKE(cat, 2 * H); TAKE(z, c->loop_rank);
    TAKE(f, H); TAKE(g, H); TAKE(res3, 3 * H); TAKE(msgs, 4 * H);
    TAKE(blocks, MAX_BLOCKS * H); TAKE(pre_h, H); TAKE(pre_blocks, MAX_BLOCKS * H); TAKE(prev_h, H);
    TAKE(prev_blocks, MAX_BLOCKS * H); TAKE(stack, (MAX_BLOCKS + 2) * H);
    TAKE(q, A); TAKE(k, kv); TAKE(v, kv); TAKE(rel, heads * c->rel_dim);
    TAKE(profile, (size_t)heads * max_u(c->rel_extent, c->window)); TAKE(sink, heads); TAKE(att, A); TAKE(gate, A);
    TAKE(dyn, max_u(c->kv_heads, c->kv_heads_swa) * c->conv_taps); TAKE(router, c->experts); TAKE(weights, c->top_k);
    TAKE(act, (size_t)c->top_k * c->ffn); TAKE(scores, (size_t)heads * n_ctx); TAKE(logits, c->vocab_unpadded);
    TAKE(trace, steps * H);
#undef TAKE
    r->total = at;
}

/* ------------------------------------------------------------------ encoding helpers */

typedef struct { Ink2Gpu *g; id<MTLComputeCommandEncoder> enc; } Enc;

static Buf A(Ink2Gpu *g, size_t region) { return (Buf){g->act, region * sizeof(float)}; }
static Buf Aplus(Ink2Gpu *g, size_t region, size_t floats) { return (Buf){g->act, (region + floats) * sizeof(float)}; }

static Buf W(Ink2Gpu *g, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const GgufBinding *b = gpu_weights_find(g->store, name);
    if (!b) { fprintf(stderr, "ink2 gpu: no weight %s\n", name); abort(); }
    return (Buf){(__bridge id<MTLBuffer>)gpu_weights_buffer(g->store, b), b->offset};
}

static void go(Enc *e, const char *kernel, MTLSize grid, NSUInteger tg, int nbuf, const Buf *bufs, const void *args, size_t len) {
    id<MTLComputePipelineState> p = e->g->pipes[@(kernel)];
    [e->enc setComputePipelineState:p];
    for (int i = 0; i < nbuf; i++) [e->enc setBuffer:bufs[i].b offset:bufs[i].off atIndex:(NSUInteger)i];
    if (args) [e->enc setBytes:args length:len atIndex:(NSUInteger)nbuf];
    [e->enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

/* element-wise kernels: one thread per element */
static void elems(Enc *e, const char *kernel, uint32_t n, int nbuf, const Buf *bufs, float value) {
    struct { uint32_t n; float value; } a = {n, value};
    go(e, kernel, MTLSizeMake((n + 255) / 256, 1, 1), 256, nbuf, bufs, &a, sizeof a);
}
static void copy(Enc *e, Buf src, Buf dst, uint32_t n) { elems(e, "ink2_copy", n, 2, (Buf[]){src, dst}, 0); }

static void matvec(Enc *e, Buf w, const Ink2Mat *shape, Buf x, Buf y) {
    struct { uint32_t rows, cols, type; } a = {shape->rows, shape->cols, shape->type};
    go(e, "ink2_matvec", MTLSizeMake(shape->rows, 1, 1), 32, 3, (Buf[]){w, x, y}, &a, sizeof a);
}

/* y = rms(x) (* w), rows of n; w.b nil = unweighted */
static void rms(Enc *e, Buf x, Buf w, Buf y, uint32_t rows, uint32_t n, float eps) {
    struct { uint32_t n, wtype; float eps; } a = {n, w.b ? 30u : 0u, eps};
    go(e, "ink2_rms", MTLSizeMake(rows, 1, 1), 256, 3, (Buf[]){x, w.b ? w : x, y}, &a, sizeof a);
}

static void head_clip(Enc *e, Buf x, Buf scale, uint32_t rows, uint32_t d, float threshold, float tau) {
    struct { uint32_t d, has_scale; float threshold, tau; } a = {d, scale.b ? 1u : 0u, threshold, tau};
    go(e, "ink2_head_clip", MTLSizeMake(rows, 1, 1), d < 256 ? ((d + 31) / 32 * 32) : 256, 2, (Buf[]){x, scale.b ? scale : x}, &a, sizeof a);
}

/* states: ns contiguous rows of H at `stack`; queries: nq rows */
static void depth(Enc *e, Buf queries, uint32_t nq, Buf states, uint32_t ns, Buf out) {
    struct { uint32_t n, ns; } a = {e->g->m->c.hidden, ns};
    if (ns > MAX_BLOCKS) { fprintf(stderr, "ink2 gpu: %u depth states\n", ns); abort(); }
    go(e, "ink2_depth", MTLSizeMake(nq, 1, 1), 256, 3, (Buf[]){queries, states, out}, &a, sizeof a);
}

/* stack = blocks[0..nb) followed by the given extra vectors */
static Buf stack(Enc *e, uint32_t nb, int extra, const size_t *regions) {
    Ink2Gpu *g = e->g;
    uint32_t H = g->m->c.hidden;
    if (nb) copy(e, A(g, g->r.blocks), A(g, g->r.stack), nb * H);
    for (int i = 0; i < extra; i++) copy(e, A(g, regions[i]), Aplus(g, g->r.stack, (size_t)(nb + (uint32_t)i) * H), H);
    return A(g, g->r.stack);
}

static void message_gate(Enc *e, uint32_t i, const char *which, int k, size_t h, size_t msg) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Ink2Layer *y = &g->m->layer[i];
    uint32_t H = c->hidden;
    rms(e, A(g, h), (Buf){nil, 0}, A(g, g->r.cat), 1, H, c->eps);
    rms(e, A(g, msg), (Buf){nil, 0}, Aplus(g, g->r.cat, H), 1, H, c->eps);
    matvec(e, W(g, "blk.%u.loop_%s_ctrl_down.weight", i, which), &y->ctrl_down[k], A(g, g->r.cat), A(g, g->r.z));
    matvec(e, W(g, "blk.%u.loop_%s_ctrl_forget.weight", i, which), &y->ctrl_forget[k], A(g, g->r.z), A(g, g->r.f));
    matvec(e, W(g, "blk.%u.loop_%s_ctrl_gain.weight", i, which), &y->ctrl_gain[k], A(g, g->r.z), A(g, g->r.g));
    elems(e, "ink2_gate_mix", H, 4, (Buf[]){A(g, h), A(g, msg), A(g, g->r.f), A(g, g->r.g)}, 0);
}

/* ------------------------------------------------------------------ one layer */

static void attention(Enc *e, uint32_t i, uint32_t slot) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Ink2Layer *y = &g->m->layer[i];
    int full = c->full[i];
    uint32_t heads = full ? c->heads : c->heads_swa, kvh = full ? c->kv_heads : c->kv_heads_swa;
    uint32_t hd = full ? c->head_dim : c->head_dim_swa, kv = kvh * hd, t = g->pos, taps = c->conv_taps;
    uint32_t extent = full ? c->rel_extent : c->window;
    uint32_t cap = full ? g->n_ctx : (c->window < g->n_ctx ? c->window : g->n_ctx);
    float r = (float)(t + 1) / (float)c->log_floor;
    float tau = full ? 1.0f + c->log_alpha * logf(r > 1.0f ? r : 1.0f) : 1.0f;
    Buf hidden = A(g, g->r.q_in);
    matvec(e, W(g, "blk.%u.attn_q.weight", i), &y->q, hidden, A(g, g->r.q));
    head_clip(e, A(g, g->r.q), W(g, "blk.%u.attn_q_clip.weight", i), heads, hd, c->qk_clip, tau);
    Buf kc = {g->kv, (g->k_off[slot] + (size_t)(t % cap) * kv) * sizeof(float)};
    Buf vc = {g->kv, (g->v_off[slot] + (size_t)(t % cap) * kv) * sizeof(float)};
    struct { uint32_t C, taps, head_dim; } ca = {kv, taps, hd};
    const char *conv_kernel = full ? "ink2_dynamic_conv" : "ink2_short_conv";
    for (int side = 0; side < 2; side++) {                       /* keys, then values */
        const char *n = side ? "v" : "k";
        Buf in = A(g, side ? g->r.v_in : g->r.k_in), lin = A(g, side ? g->r.v : g->r.k), cache = side ? vc : kc;
        Buf hist = {g->conv, g->conv_off[side][slot] * sizeof(float)};
        matvec(e, W(g, "blk.%u.attn_%s.weight", i, n), side ? &y->v : &y->k, in, lin);
        if (full) {
            matvec(e, W(g, "blk.%u.attn_%s_conv_proj.weight", i, n), side ? &y->v_conv_proj : &y->k_conv_proj, in, A(g, g->r.dyn));
            go(e, conv_kernel, MTLSizeMake((kv + 255) / 256, 1, 1), 256, 5,
               (Buf[]){W(g, "blk.%u.attn_%s_conv_static.weight", i, n), A(g, g->r.dyn), hist, lin, cache}, &ca, sizeof ca);
        } else {
            go(e, conv_kernel, MTLSizeMake((kv + 255) / 256, 1, 1), 256, 4,
               (Buf[]){W(g, "blk.%u.attn_%s_conv.weight", i, n), hist, lin, cache}, &ca, sizeof ca);
        }
    }
    head_clip(e, kc, (Buf){nil, 0}, kvh, hd, c->qk_clip, 1.0f);
    rms(e, vc, (Buf){nil, 0}, vc, kvh, hd, c->eps);
    matvec(e, W(g, "blk.%u.attn_rel.weight", i), &y->rel, hidden, A(g, g->r.rel));
    head_clip(e, A(g, g->r.rel), W(g, "blk.%u.attn_rel_clip.weight", i), heads, c->rel_dim, c->rel_clip, tau);
    uint32_t reach = t + 1 < extent ? t + 1 : extent;
    struct { uint32_t heads, rel_dim, extent, reach; } ra = {heads, c->rel_dim, extent, reach};
    [e->enc setComputePipelineState:g->pipes[@"ink2_rel_profile"]];
    Buf rb[3] = {A(g, g->r.rel), W(g, "blk.%u.attn_rel_bias.weight", i), A(g, g->r.profile)};
    for (int k = 0; k < 3; k++) [e->enc setBuffer:rb[k].b offset:rb[k].off atIndex:(NSUInteger)k];
    [e->enc setBytes:&ra length:sizeof ra atIndex:3];
    [e->enc dispatchThreads:MTLSizeMake(reach, heads, 1) threadsPerThreadgroup:MTLSizeMake(reach < 64 ? reach : 64, 1, 1)];
    matvec(e, W(g, "blk.%u.attn_sink_proj.weight", i), &y->sink, hidden, A(g, g->r.sink));
    struct { uint32_t heads, kv_heads, head_dim, t, lo, cap, extent, n_ctx; } aa = {
        heads, kvh, hd, t, full ? 0 : (t + 1 > c->window ? t + 1 - c->window : 0), cap, extent, g->n_ctx};
    go(e, "ink2_attend", MTLSizeMake(heads, 1, 1), 128, 7,
       (Buf[]){A(g, g->r.q), (Buf){g->kv, g->k_off[slot] * sizeof(float)}, (Buf){g->kv, g->v_off[slot] * sizeof(float)},
               A(g, g->r.profile), A(g, g->r.sink), A(g, g->r.scores), A(g, g->r.att)}, &aa, sizeof aa);
    matvec(e, W(g, "blk.%u.attn_gate.weight", i), &y->gate, hidden, A(g, g->r.gate));
    elems(e, "ink2_mul_sigmoid", heads * hd, 2, (Buf[]){A(g, g->r.att), A(g, g->r.gate)}, 0);
    matvec(e, W(g, "blk.%u.attn_output.weight", i), &y->o, A(g, g->r.att), A(g, g->r.tmp));
}

static void moe(Enc *e, uint32_t i) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Ink2Layer *y = &g->m->layer[i];
    matvec(e, W(g, "blk.%u.ffn_gate_inp.weight", i), &y->router, A(g, g->r.x), A(g, g->r.router));
    struct { uint32_t experts, k; float scale; } ra = {c->experts, c->top_k, c->route_scale};
    go(e, "ink2_router", MTLSizeMake(1, 1, 1), 1, 4,
       (Buf[]){A(g, g->r.router), W(g, "blk.%u.exp_probs_b.bias", i), (Buf){g->ids, 0}, A(g, g->r.weights)}, &ra, sizeof ra);
    int nv = y->gate_up.type == INK2_NVFP4;
    uint32_t H = c->hidden, F = c->ffn;
    ExpertArgs ga = {
        y->gate_up.type, 2 * F, H, c->top_k, (uint64_t)2 * F * (nv ? H / 64 * 36 : H / 32 * 33), c->gate_softcap, c->up_softcap};
    Buf gw = W(g, "blk.%u.ffn_gate_up_exps.weight", i), gf = nv ? W(g, "blk.%u.ffn_gate_up_exps.scale", i) : gw;
    go(e, "ink2_expert_gate_up", MTLSizeMake(F, c->top_k, 1), 32, 5,
       (Buf[]){gw, gf, (Buf){g->ids, 0}, A(g, g->r.x), A(g, g->r.act)}, &ga, sizeof ga);
    ExpertArgs da = {y->down.type, H, F, c->top_k, (uint64_t)H * (nv ? F / 64 * 36 : F / 32 * 33), c->gate_softcap, c->up_softcap};
    Buf dw = W(g, "blk.%u.ffn_down_exps.weight", i), df = nv ? W(g, "blk.%u.ffn_down_exps.scale", i) : dw;
    go(e, "ink2_expert_down", MTLSizeMake(H, 1, 1), 32, 6,
       (Buf[]){dw, df, (Buf){g->ids, 0}, A(g, g->r.act), A(g, g->r.weights), A(g, g->r.moe_out)}, &da, sizeof da);
}

static void layer(Enc *e, uint32_t i, uint32_t slot, uint32_t nb, int with_msgs) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Regions *r = &g->r;
    uint32_t H = c->hidden;
    struct { uint32_t C, taps, head_dim; } ca = {H, c->conv_taps, 0};
    if (i == 0) {
        copy(e, A(g, r->h), A(g, r->q_in), H); copy(e, A(g, r->h), A(g, r->k_in), H); copy(e, A(g, r->h), A(g, r->v_in), H);
    } else {
        Buf st = stack(e, nb, 1, (size_t[]){r->h});
        if (c->full[i]) {
            depth(e, W(g, "blk.%u.attn_res_query.weight", i), 3, st, nb + 1, A(g, r->res3));
            copy(e, A(g, r->res3), A(g, r->q_in), H);
            copy(e, Aplus(g, r->res3, H), A(g, r->k_in), H);
            copy(e, Aplus(g, r->res3, 2 * H), A(g, r->v_in), H);
        } else {
            depth(e, W(g, "blk.%u.attn_res_query.weight", i), 1, st, nb + 1, A(g, r->q_in));
            copy(e, A(g, r->q_in), A(g, r->k_in), H); copy(e, A(g, r->q_in), A(g, r->v_in), H);
        }
    }
    if (with_msgs) {
        message_gate(e, i, "q", INK2_CTRL_Q, r->q_in, r->msgs);
        message_gate(e, i, "k", INK2_CTRL_K, r->k_in, r->msgs + H);
        message_gate(e, i, "v", INK2_CTRL_V, r->v_in, r->msgs + 2 * H);
    }
    if (c->full[i]) {
        rms(e, A(g, r->q_in), W(g, "blk.%u.attn_q_inp_norm.weight", i), A(g, r->q_in), 1, H, c->eps);
        rms(e, A(g, r->k_in), W(g, "blk.%u.attn_k_inp_norm.weight", i), A(g, r->k_in), 1, H, c->eps);
        rms(e, A(g, r->v_in), W(g, "blk.%u.attn_v_inp_norm.weight", i), A(g, r->v_in), 1, H, c->eps);
    } else {
        Buf n = W(g, "blk.%u.attn_norm.weight", i);
        rms(e, A(g, r->q_in), n, A(g, r->q_in), 1, H, c->eps);
        rms(e, A(g, r->k_in), n, A(g, r->k_in), 1, H, c->eps);
        rms(e, A(g, r->v_in), n, A(g, r->v_in), 1, H, c->eps);
    }
    attention(e, i, slot);
    go(e, "ink2_short_conv", MTLSizeMake((H + 255) / 256, 1, 1), 256, 4,
       (Buf[]){W(g, "blk.%u.attn_post_conv.weight", i), (Buf){g->conv, g->conv_off[2][slot] * sizeof(float)},
               A(g, r->tmp), A(g, r->a)}, &ca, sizeof ca);
    Buf st;
    uint32_t ns;
    if (i % c->block == 0) {               /* the layer input becomes a residual source; the sum restarts */
        copy(e, A(g, r->a), A(g, r->resid), H);
        st = stack(e, nb, 2, (size_t[]){r->h, r->resid});
        ns = nb + 2;
    } else {
        elems(e, "ink2_add", H, 3, (Buf[]){A(g, r->h), A(g, r->a), A(g, r->resid)}, 0);
        st = stack(e, nb, 1, (size_t[]){r->resid});
        ns = nb + 1;
    }
    depth(e, W(g, "blk.%u.ffn_res_query.weight", i), 1, st, ns, A(g, r->m_in));
    if (with_msgs) message_gate(e, i, "ffn", INK2_CTRL_FFN, r->m_in, r->msgs + 3 * H);
    rms(e, A(g, r->m_in), W(g, "blk.%u.ffn_norm.weight", i), A(g, r->x), 1, H, c->eps);
    moe(e, i);
    go(e, "ink2_short_conv", MTLSizeMake((H + 255) / 256, 1, 1), 256, 4,
       (Buf[]){W(g, "blk.%u.ffn_post_conv.weight", i), (Buf){g->conv, g->conv_off[3][slot] * sizeof(float)},
               A(g, r->moe_out), A(g, r->tmp)}, &ca, sizeof ca);
    elems(e, "ink2_add", H, 3, (Buf[]){A(g, r->resid), A(g, r->tmp), A(g, r->new_h)}, 0);
}

/* ------------------------------------------------------------------ token */

int ink2_gpu_token(Ink2Gpu *g, int32_t token, float *logits, float *trace) {
    @autoreleasepool {
        const Ink2Model *m = g->m;
        const Ink2Config *c = &m->c;
        const Regions *r = &g->r;
        if (g->pos >= g->n_ctx || token < 0 || (uint32_t)token >= c->vocab) return -1;
        uint32_t H = c->hidden, nb = 0, pre_nb = 0, prev_nb = 0;
        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        Enc e = {g, [cb computeCommandEncoder]};
        struct { uint32_t n; int32_t token; } ea = {H, token};
        go(&e, "ink2_embed", MTLSizeMake((H + 255) / 256, 1, 1), 256, 2, (Buf[]){W(g, "token_embd.weight"), A(g, r->tmp)}, &ea, sizeof ea);
        rms(&e, A(g, r->tmp), W(g, "token_embd_norm.weight"), A(g, r->h), 1, H, c->eps);
        for (size_t k = 0; k < m->n_steps; k++) {
            const LoopStep *step = &m->steps[k];
            if (step->first_of_pass) {
                prev_nb = nb > pre_nb + 1 ? nb - pre_nb - 1 : 0;
                if (prev_nb) copy(&e, Aplus(g, r->blocks, (size_t)(pre_nb + 1) * H), A(g, r->prev_blocks), prev_nb * H);
                copy(&e, A(g, r->h), A(g, r->prev_h), H);
                copy(&e, A(g, r->pre_h), A(g, r->h), H);
                if (pre_nb) copy(&e, A(g, r->pre_blocks), A(g, r->blocks), pre_nb * H);
                nb = pre_nb;
            }
            if (step->layer == c->loop_start && step->pass == 0) {
                copy(&e, A(g, r->h), A(g, r->pre_h), H);
                if (nb) copy(&e, A(g, r->blocks), A(g, r->pre_blocks), nb * H);
                pre_nb = nb;
            }
            if (step->pass > 0) {
                if (prev_nb) copy(&e, A(g, r->prev_blocks), A(g, r->stack), prev_nb * H);
                copy(&e, A(g, r->prev_h), Aplus(g, r->stack, (size_t)prev_nb * H), H);
                Buf q = W(g, "loop_msg_query.weight");
                q.off += (NSUInteger)(step->layer - c->loop_start) * 4 * H * sizeof(float);
                depth(&e, q, 4, A(g, r->stack), prev_nb + 1, A(g, r->msgs));
            }
            layer(&e, step->layer, step->slot, nb, step->pass > 0);
            if (step->layer % c->block == 0) { copy(&e, A(g, r->h), Aplus(g, r->blocks, (size_t)nb * H), H); nb++; }
            copy(&e, A(g, r->new_h), A(g, r->h), H);
            if (trace) copy(&e, A(g, r->h), Aplus(g, r->trace, k * H), H);
        }
        Buf st = stack(&e, nb, 1, (size_t[]){r->h});
        depth(&e, W(g, "output_res_query.weight"), 1, st, nb + 1, A(g, r->tmp));
        rms(&e, A(g, r->tmp), W(g, "output_norm.weight"), A(g, r->x), 1, H, c->eps);
        matvec(&e, W(g, "output.weight"), &m->output, A(g, r->x), A(g, r->logits));
        elems(&e, "ink2_softcap", c->vocab_unpadded, 1, (Buf[]){A(g, r->logits)}, c->logit_softcap);
        [e.enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "ink2 gpu: %s\n", cb.error.localizedDescription.UTF8String); return -1; }
        const float *base = g->act.contents;
        memcpy(logits, base + r->logits, c->vocab_unpadded * sizeof(float));
        if (trace) memcpy(trace, base + r->trace, m->n_steps * H * sizeof(float));
        g->pos++;
    }
    return 0;
}

/* ------------------------------------------------------------------ setup */

static const char *const KERNELS[] = {
    "ink2_matvec", "ink2_expert_gate_up", "ink2_expert_down", "ink2_rms", "ink2_head_clip", "ink2_copy", "ink2_add",
    "ink2_mul_sigmoid", "ink2_softcap", "ink2_gate_mix", "ink2_embed", "ink2_depth", "ink2_short_conv",
    "ink2_dynamic_conv", "ink2_rel_profile", "ink2_attend", "ink2_router"};

int ink2_gpu_open(Ink2Gpu **out, const Ink2Model *m, const char *metallib, uint32_t n_ctx, char *err, size_t cap) {
    @autoreleasepool {
        *out = NULL;
        Ink2Gpu *g = calloc(1, sizeof *g);
        if (!g) return fail(err, cap, "ink2 gpu: out of memory");
        g->m = m;
        g->n_ctx = n_ctx;
        g->dev = MTLCreateSystemDefaultDevice();
        g->queue = [g->dev newCommandQueue];
        NSError *e = nil;
        id<MTLLibrary> lib = [g->dev newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&e];
        if (!lib) { free(g); return fail(err, cap, "ink2 gpu: %s", e.localizedDescription.UTF8String); }
        g->pipes = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < sizeof KERNELS / sizeof *KERNELS; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:@(KERNELS[i])];
            id<MTLComputePipelineState> p = f ? [g->dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!p) { free(g); return fail(err, cap, "ink2 gpu: kernel %s missing from %s", KERNELS[i], metallib); }
            g->pipes[@(KERNELS[i])] = p;
        }
        g->store = gpu_weights_open((__bridge void *)g->dev, &m->g, 0);
        const Ink2Config *c = &m->c;
        carve(c, n_ctx, m->n_steps, &g->r);
        g->act = [g->dev newBufferWithLength:g->r.total * sizeof(float) options:MTLResourceStorageModeShared];
        /* caches: per slot, keys and values (a window ring in sliding layers) and four conv histories */
        g->k_off = calloc(m->n_steps, sizeof *g->k_off);
        g->v_off = calloc(m->n_steps, sizeof *g->v_off);
        for (int j = 0; j < 4; j++) g->conv_off[j] = calloc(m->n_steps, sizeof *g->conv_off[j]);
        size_t kv_total = 0, conv_total = 0;
        for (size_t s = 0; s < m->n_steps; s++) {
            uint32_t i = m->steps[s].layer, slot = m->steps[s].slot;
            int full = c->full[i];
            size_t kv = (size_t)(full ? c->kv_heads * c->head_dim : c->kv_heads_swa * c->head_dim_swa);
            size_t rows = full ? n_ctx : (c->window < n_ctx ? c->window : n_ctx);
            g->k_off[slot] = kv_total; kv_total += rows * kv;
            g->v_off[slot] = kv_total; kv_total += rows * kv;
            for (int j = 0; j < 4; j++) {
                g->conv_off[j][slot] = conv_total;
                conv_total += (c->conv_taps - 1) * (j < 2 ? kv : c->hidden);
            }
        }
        g->kv = [g->dev newBufferWithLength:kv_total * sizeof(float) options:MTLResourceStorageModePrivate];
        g->conv = [g->dev newBufferWithLength:conv_total * sizeof(float) options:MTLResourceStorageModeShared];
        memset(g->conv.contents, 0, conv_total * sizeof(float));      /* conv histories start at zero */
        g->ids = [g->dev newBufferWithLength:64 * sizeof(int) options:MTLResourceStorageModeShared];
        if (!g->act || !g->kv || !g->conv || !g->ids || !g->store) { ink2_gpu_close(g); return fail(err, cap, "ink2 gpu: buffers"); }
        *out = g;
    }
    return 0;
}

void ink2_gpu_reset(Ink2Gpu *g) {
    g->pos = 0;
    memset(g->conv.contents, 0, g->conv.length);
}

uint32_t ink2_gpu_position(const Ink2Gpu *g) { return g->pos; }

void ink2_gpu_close(Ink2Gpu *g) {
    if (!g) return;
    if (g->store) gpu_weights_close(g->store);
    free(g->k_off); free(g->v_off);
    for (int j = 0; j < 4; j++) free(g->conv_off[j]);
    g->act = nil; g->kv = nil; g->conv = nil; g->ids = nil; g->pipes = nil; g->queue = nil; g->dev = nil;
    free(g);
}
