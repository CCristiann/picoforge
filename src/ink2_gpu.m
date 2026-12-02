/* ink2_gpu.m — Inkling 2 on Metal: a block of T tokens per command buffer (decode is T = 1).
 *
 * The host walks the same loop schedule as ink2_cpu.c and encodes, in order, one kernel per
 * operation of src/ink2.metal (a serial compute encoder: each dispatch sees the previous one's
 * writes). Each operation picks its kernel by T: matvec and the decode experts for T = 1; GEMMs on
 * the Neural Accelerators and the grouped experts for a prefill block (L5). Everything the host
 * decides is data-independent: the number of attention-residual blocks at each step, where a pass
 * restarts, which cache slot an application uses. Activations are [T_max, dim] regions of one
 * buffer; attention residuals read their states in place through a table of offsets. Sliding
 * layers keep a ring of window + T_max positions, so a block never overwrites a key an earlier
 * token of the same block still needs. */
#include "ink2_gpu_internal.h"
#include <math.h>

#define MAX_STATES 64            /* ink2.metal INK2_MAX_STATES */

typedef struct { uint32_t type, rows, cols, k; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertArgs;
typedef struct { uint32_t type, n, k, experts, tile_rows; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertGemmArgs;

/* A matrix of the 8-bit model (Ink2Model.rounded) is packed as its codes, 8.25 bits a weight; the
 * others as ink2_pack.h, 12.25. */
static bool in_f8(const Ink2Model *m, const Ink2Mat *w) {
    const char *d = w->data, *lo = (const char *)m->rounded;
    return lo && d >= lo && d < lo + m->rounded_bytes;
}
static size_t head_bytes(const Ink2Mat *w) { return (size_t)w->rows * (w->cols / 32); }
static size_t data_bytes(const Ink2Model *m, const Ink2Mat *w) {
    return in_f8(m, w) ? (size_t)w->rows * w->cols : ink2_pack_data_bytes(w);
}

static size_t packed_bytes(const Ink2Model *m) {
    const Ink2Mat *mats[INK2_DENSE_MAX];
    size_t total = 0;
    for (size_t i = 0, n = ink2_model_dense(m, mats); i < n; i++)
        if (ink2_pack_fits(mats[i])) total += pad16(head_bytes(mats[i])) + pad16(data_bytes(m, mats[i]));
    return total;
}

/* Fills g->packed; on no memory decode keeps using the BF16 weights. */
static void pack_weights(Ink2Gpu *g, size_t bytes) {
    const Ink2Mat *mats[INK2_DENSE_MAX];
    size_t n = ink2_model_dense(g->m, mats), at = 0, count = 0;
    g->pack = calloc(n, sizeof *g->pack);
    g->pack_at = calloc(sizeof *g->m / sizeof(void *), sizeof *g->pack_at);
    id<MTLBuffer> packed = [g->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!g->pack || !g->pack_at || !packed) return;
    for (size_t i = 0; i < n; i++) {
        if (!ink2_pack_fits(mats[i])) continue;
        Packed p = {at, at + pad16(head_bytes(mats[i])), in_f8(g->m, mats[i])};
        at = p.data + pad16(data_bytes(g->m, mats[i]));
        uint8_t *base = packed.contents;
        /* the weights are already rounded: rounding them again changes nothing and gives their codes */
        if (p.f8) ink2_f8_round(mats[i]->data, head_bytes(mats[i]), base + p.head, base + p.data, NULL);
        else ink2_pack(mats[i], base + p.head, (uint32_t *)(void *)(base + p.data));
        g->pack[count++] = p;
        g->pack_at[mat_slot(g, mats[i])] = (uint16_t)count;
    }
    g->packed = packed;
}

static uint64_t uptime_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

#define DSPLIT 256u              /* ink2.metal: keys per threadgroup of the decode attention */
#define DGROUP 4u                /* ink2.metal: most heads of a key group that ink2_attend_split_g takes */
#define MSPLIT 1024u             /* ink2.metal: most splits that ink2_attend_merge_w holds */

/* floats of the decode attention's split results, for one token */
static size_t part_floats(const Ink2Config *c, uint32_t n_ctx) {
    size_t n = (size_t)max_u(c->heads, c->heads_swa) * ((n_ctx + DSPLIT - 1) / DSPLIT) * (max_u(c->head_dim, c->head_dim_swa) + 2);
    return (n + 63) / 64 * 64;
}

static void carve(const Ink2Config *c, uint32_t t, uint32_t blocks, size_t steps, uint32_t n_ctx, Regions *r) {
    uint32_t H = c->hidden, A = max_u(c->heads * c->head_dim, c->heads_swa * c->head_dim_swa);
    uint32_t heads = max_u(c->heads, c->heads_swa), kv = max_u(c->kv_heads * c->head_dim, c->kv_heads_swa * c->head_dim_swa);
    size_t at = 0, TH = (size_t)t * H;
#define TAKE(f, n) do { r->f = at; at += ((size_t)(n) + 63) / 64 * 64; } while (0)
    TAKE(h, TH); TAKE(qkv, 3 * TH); TAKE(resid, TH); TAKE(m_in, TH); TAKE(x, TH);
    TAKE(moe_out, TH); TAKE(tmp, TH); TAKE(cat, 2 * TH); TAKE(z, (size_t)t * c->loop_rank); TAKE(f, TH); TAKE(g, TH);
    TAKE(msgs, 4 * TH); TAKE(blocks, blocks * TH); TAKE(pre_h, TH); TAKE(pre_blocks, blocks * TH); TAKE(prev_h, TH);
    TAKE(prev_blocks, blocks * TH);
    TAKE(q, (size_t)t * A); TAKE(k, (size_t)t * kv); TAKE(v, (size_t)t * kv); TAKE(rel, (size_t)t * heads * c->rel_dim);
    TAKE(sink, (size_t)t * heads); TAKE(att, (size_t)t * A); TAKE(gate, (size_t)t * A);
    TAKE(dyn, (size_t)t * max_u(c->kv_heads, c->kv_heads_swa) * c->conv_taps);
    TAKE(dyn2, (size_t)t * max_u(c->kv_heads, c->kv_heads_swa) * c->conv_taps); TAKE(router, (size_t)t * c->experts);
    TAKE(weights, (size_t)t * c->top_k); TAKE(act, (size_t)t * c->top_k * c->ffn); TAKE(ypair, (size_t)t * c->top_k * H);
    TAKE(logits, (size_t)INK2_ROWS * c->vocab_unpadded); TAKE(trace, steps * H);
    TAKE(part, INK2_ROWS * part_floats(c, n_ctx));
#undef TAKE
    r->total = at;
}

/* ------------------------------------------------------------------ encoding helpers */

static void head_clip(Enc *e, Buf x, Buf scale, uint32_t heads, uint32_t d, float threshold, int log_scale) {
    const Ink2Config *c = &e->g->m->c;
    struct { uint32_t d, heads, has_scale, log_scale, pos0, log_floor; float threshold, log_alpha; } a = {
        d, heads, scale.b ? 1u : 0u, (uint32_t)log_scale, e->g->pos, c->log_floor, threshold, c->log_alpha};
    go(e, "ink2_head_clip_t", MTLSizeMake((size_t)e->t * heads, 1, 1), d < 256 ? (d + 31) / 32 * 32 : 256, 2,
       (Buf[]){x, scale.b ? scale : x}, &a, sizeof a);
}

/* attention over depth: the states are [T, H] regions of `act` (offsets in floats) */
static void depth(Enc *e, Buf queries, uint32_t nq, const size_t *states, uint32_t ns, Buf out, uint32_t rows) {
    struct { uint32_t n, ns, q_stride; uint32_t off[MAX_STATES]; } a = {e->g->m->c.hidden, ns, (uint32_t)TH(e->g), {0}};
    if (ns > MAX_STATES) { fprintf(stderr, "ink2 gpu: %u depth states\n", ns); abort(); }
    for (uint32_t s = 0; s < ns; s++) a.off[s] = (uint32_t)states[s];
    go(e, decoding(e) ? "ink2_depth1" : "ink2_depth_t", MTLSizeMake(nq, rows, 1), decoding(e) ? DECODE_THREADS : 256, 3, (Buf[]){queries, (Buf){e->g->act, 0}, out}, &a, sizeof a);
}

/* block regions blocks[0..nb) followed by the extra regions */
static uint32_t states(const Ink2Gpu *g, size_t base, uint32_t nb, int extra, const size_t *more, size_t *out) {
    for (uint32_t b = 0; b < nb; b++) out[b] = base + b * TH(g);
    for (int i = 0; i < extra; i++) out[nb + (uint32_t)i] = more[i];
    return nb + (uint32_t)extra;
}

/* rows of a conv's log: its history, then the inputs of the tokens decoded together */
static uint32_t log_rows(const Ink2Config *c) { return c->conv_taps - 1 + INK2_ROWS; }

/* the conv of `x` (T rows of C, stride x_stride) into `out`; ring: the cache rows of the block */
static void conv(Enc *e, Buf w, Buf dyn, Buf hist, Buf x, Buf out, Buf base, uint32_t C, uint32_t x_stride, int ring, uint32_t cap, int dynamic, uint32_t head_dim) {
    const Ink2Config *c = &e->g->m->c;
    struct { uint32_t C, taps, head_dim, t, x_stride, out_stride, ring, pos0, cap, dynamic, dyn_stride, add; } a = {
        C, c->conv_taps, head_dim ? head_dim : 1, e->t, x_stride, C, (uint32_t)ring, e->g->pos, cap ? cap : 1, (uint32_t)dynamic,
        max_u(c->kv_heads, c->kv_heads_swa) * c->conv_taps, base.b != nil};
    Buf log = {e->g->log, hist.off / (c->conv_taps - 1) * log_rows(c)};     /* every history has taps - 1 rows */
    go(e, e->exact ? "ink2_conv_log" : "ink2_conv_t", MTLSizeMake((C + 255) / 256, (e->t + 63) / 64, 1), 256, e->exact ? 7 : 6,
       (Buf[]){w, dynamic ? dyn : w, hist, x, out, base.b ? base : x, log}, &a, sizeof a);
}

/* The loop's message gates of `count` inputs: h = (1 - tanh f) h + tanh(g) m, with f and g from the
 * normed h and message. Their stages run together: gate j works in its own t rows of the scratch
 * regions, so more than one gate needs few tokens (decode): count * t rows of T_max. */
typedef struct { const char *which; int k; size_t h, msg; } Gate;
static void message_gates(Enc *e, uint32_t i, int count, const Gate *gates) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Ink2Layer *y = &g->m->layer[i];
    const Regions *r = &g->r;
    uint32_t H = c->hidden;
#define ROW(region, width) Aplus(g, r->region, (size_t)j * e->t * (width))
    parallel_begin(e);
    for (int j = 0; j < count; j++) {
        rms(e, A(g, gates[j].h), (Buf){nil, 0}, ROW(cat, 2 * H), e->t, H, H, 2 * H, c->eps);
        rms(e, A(g, gates[j].msg), (Buf){nil, 0}, at(ROW(cat, 2 * H), H), e->t, H, H, 2 * H, c->eps);
    }
    parallel_end(e);
    parallel_begin(e);
    for (int j = 0; j < count; j++)
        lin(e, W(g, "blk.%u.loop_%s_ctrl_down.weight", i, gates[j].which), &y->ctrl_down[gates[j].k], ROW(cat, 2 * H), ROW(z, c->loop_rank));
    parallel_end(e);
    parallel_begin(e);
    for (int j = 0; j < count; j++) {
        lin(e, W(g, "blk.%u.loop_%s_ctrl_forget.weight", i, gates[j].which), &y->ctrl_forget[gates[j].k], ROW(z, c->loop_rank), ROW(f, H));
        lin(e, W(g, "blk.%u.loop_%s_ctrl_gain.weight", i, gates[j].which), &y->ctrl_gain[gates[j].k], ROW(z, c->loop_rank), ROW(g, H));
    }
    parallel_end(e);
    parallel_begin(e);
    for (int j = 0; j < count; j++)
        elems(e, "ink2_gate_mix", (size_t)e->t * H, 4, (Buf[]){A(g, gates[j].h), A(g, gates[j].msg), ROW(f, H), ROW(g, H)}, 0);
    parallel_end(e);
#undef ROW
}

/* ------------------------------------------------------------------ one layer */

static uint32_t ring_cap(const Ink2Gpu *g, int full) {
    const Ink2Config *c = &g->m->c;
    uint32_t sliding = c->window + g->t_max;
    return full ? g->n_ctx : (sliding < g->n_ctx ? sliding : g->n_ctx);
}

static void attention(Enc *e, uint32_t i, uint32_t slot, size_t k_region, size_t v_region) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Ink2Layer *y = &g->m->layer[i];
    const Regions *r = &g->r;
    int full = c->full[i];
    uint32_t heads = full ? c->heads : c->heads_swa, kvh = full ? c->kv_heads : c->kv_heads_swa;
    uint32_t hd = full ? c->head_dim : c->head_dim_swa, kv = kvh * hd, cap = ring_cap(g, full);
    Buf hidden = A(g, r->qkv), k_in = A(g, k_region), v_in = A(g, v_region), none = {nil, 0};
    Buf kc = {g->kv, g->k_off[slot] * sizeof(float)}, vc = {g->kv, g->v_off[slot] * sizeof(float)};
    Buf hk = {g->conv, g->conv_off[0][slot] * sizeof(float)}, hv = {g->conv, g->conv_off[1][slot] * sizeof(float)};
    /* every projection reads the layer's inputs only */
    parallel_begin(e);
    lin(e, W(g, "blk.%u.attn_q.weight", i), &y->q, hidden, A(g, r->q));
    lin(e, W(g, "blk.%u.attn_k.weight", i), &y->k, k_in, A(g, r->k));
    lin(e, W(g, "blk.%u.attn_v.weight", i), &y->v, v_in, A(g, r->v));
    if (full) {
        lin(e, W(g, "blk.%u.attn_k_conv_proj.weight", i), &y->k_conv_proj, k_in, A(g, r->dyn));
        lin(e, W(g, "blk.%u.attn_v_conv_proj.weight", i), &y->v_conv_proj, v_in, A(g, r->dyn2));
    }
    lin(e, W(g, "blk.%u.attn_rel.weight", i), &y->rel, hidden, A(g, r->rel));
    lin(e, W(g, "blk.%u.attn_sink_proj.weight", i), &y->sink, hidden, A(g, r->sink));
    lin(e, W(g, "blk.%u.attn_gate.weight", i), &y->gate, hidden, A(g, r->gate));
    parallel_end(e);
    /* per-head clips and the convs into the cache, independent of each other */
    parallel_begin(e);
    head_clip(e, A(g, r->q), W(g, "blk.%u.attn_q_clip.weight", i), heads, hd, c->qk_clip, full);
    head_clip(e, A(g, r->rel), W(g, "blk.%u.attn_rel_clip.weight", i), heads, c->rel_dim, c->rel_clip, full);
    if (full) {
        conv(e, W(g, "blk.%u.attn_k_conv_static.weight", i), A(g, r->dyn), hk, A(g, r->k), kc, none, kv, kv, 1, cap, 1, hd);
        conv(e, W(g, "blk.%u.attn_v_conv_static.weight", i), A(g, r->dyn2), hv, A(g, r->v), vc, none, kv, kv, 1, cap, 1, hd);
    } else {
        conv(e, W(g, "blk.%u.attn_k_conv.weight", i), (Buf){nil, 0}, hk, A(g, r->k), kc, none, kv, kv, 1, cap, 0, hd);
        conv(e, W(g, "blk.%u.attn_v_conv.weight", i), (Buf){nil, 0}, hv, A(g, r->v), vc, none, kv, kv, 1, cap, 0, hd);
    }
    parallel_end(e);
    parallel_begin(e);
    for (int side = 0; side < 2; side++) {
        struct { uint32_t kv_heads, head_dim, pos0, cap, mode; float threshold, eps; } pa = {kvh, hd, g->pos, cap, (uint32_t)side, c->qk_clip, c->eps};
        go(e, "ink2_kv_post", MTLSizeMake(kvh, e->t, 1), hd < 256 ? hd : 256, 1, (Buf[]){side ? vc : kc}, &pa, sizeof pa);
    }
    parallel_end(e);
    Buf ab[7] = {A(g, r->q), kc, vc, A(g, r->rel), W(g, "blk.%u.attn_rel_bias.weight", i), A(g, r->sink), A(g, r->att)};
    uint32_t extent = full ? c->rel_extent : c->window;
    int gated = 0;
    if (!decoding(e) && hd <= 128 && c->rel_dim <= 16) {
        /* a block: Q K^T and P V on the Neural Accelerators, 32 tokens of one head per threadgroup */
        struct { uint32_t heads, kv_heads, head_dim, pos0, window, full, cap, extent, rel_dim, t, t_first, stride; } aa = {
            heads, kvh, hd, g->pos, c->window, (uint32_t)full, cap, extent, c->rel_dim, e->t, 0, 0};
        /* pass 1 keeps the scores for pass 2 in the experts' regions (act and ypair, free here): as
         * many tokens at a time as fit, but at least 128 (fewer are too few threadgroups): then only
         * the first keys' scores are kept, the others formed twice. Keeping under 40% of them costs
         * more than it saves (60K keys): then all the tokens go together, keeping what fits.
         * PICOFORGE_INK2_SCORES_MIN, a multiple of 32, replaces 128 */
        uint32_t keys = g->pos + e->t, step = (e->t + 31) / 32 * 32;      /* whole tiles */
        if (!full && keys > c->window + 31) keys = c->window + 31;      /* a 32-token tile's keys */
        aa.stride = (keys + 63) / 64 * 64;
        size_t room = r->logits - r->act, fit = room / ((size_t)heads * aa.stride) / 32 * 32;
        if (fit < step) {
            uint32_t few = max_u((uint32_t)fit, min_u(step, g->scores_min ? g->scores_min : 128));
            if (5 * (room / ((size_t)heads * few)) >= 2 * (size_t)keys) step = few;
            aa.stride = min_u(aa.stride, (uint32_t)(room / ((size_t)heads * step) / 64 * 64));
        }
        Buf mb[8] = {ab[0], ab[1], ab[2], ab[3], ab[4], ab[5], ab[6], A(g, r->act)};
        for (; aa.t_first < e->t; aa.t_first += step) {
            bind(e, "ink2_attend_mm", 8, mb, &aa, sizeof aa);
            [e->enc dispatchThreadgroups:MTLSizeMake(heads, (min_u(step, e->t - aa.t_first) + 31) / 32, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            fence(e);
        }
    } else if (decoding(e) && hd <= 128 && hd % 4 == 0 && c->rel_dim <= 16) {
        /* decode: the keys split across threadgroups of 256, then merged with the sink and gated. Token t
         * reads the keys up to its own position only, and has its own rows and `part`. */
        size_t part = part_floats(c, g->n_ctx);
        struct { uint32_t heads, kv_heads, head_dim, pos, window, full, cap, extent, rel_dim, splits; } da[INK2_ROWS];
        parallel_begin(e);
        for (uint32_t t = 0; t < e->t; t++) {
            uint32_t pos = g->pos + t, lo = full ? 0 : (pos + 1 > c->window ? pos + 1 - c->window : 0);
            uint32_t splits = (pos + 1 - lo + DSPLIT - 1) / DSPLIT;
            da[t].heads = heads; da[t].kv_heads = kvh; da[t].head_dim = hd; da[t].pos = pos; da[t].window = c->window;
            da[t].full = (uint32_t)full; da[t].cap = cap; da[t].extent = extent; da[t].rel_dim = c->rel_dim; da[t].splits = splits;
            /* heads that share keys go together (the same bits, each row read once), up to DGROUP of them */
            bool shared = !g->no_shared_keys && heads / kvh > 1 && heads / kvh <= DGROUP;
            bind(e, shared ? "ink2_attend_split_g" : "ink2_attend_split", 6,
                 (Buf[]){at(ab[0], (size_t)t * heads * hd), kc, vc, at(ab[3], (size_t)t * heads * c->rel_dim), ab[4],
                         Aplus(g, r->part, t * part)}, &da[t], sizeof da[t]);
            [e->enc dispatchThreadgroups:MTLSizeMake(shared ? kvh : heads, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        parallel_end(e);
        parallel_begin(e);
        for (uint32_t t = 0; t < e->t; t++) {
            /* 128 threads per head and the splits in threadgroup memory (the same bits), up to MSPLIT */
            bool wide = !g->no_wide_merge && da[t].splits <= MSPLIT;
            go(e, wide ? "ink2_attend_merge_w" : "ink2_attend_merge", MTLSizeMake(heads, 1, 1), wide ? 128 : 32, 4,
               (Buf[]){Aplus(g, r->part, t * part), at(ab[5], (size_t)t * heads), at(ab[6], (size_t)t * heads * hd),
                       Aplus(g, r->gate, (size_t)t * heads * hd)}, &da[t], sizeof da[t]);
        }
        parallel_end(e);
        gated = 1;
    } else {
        struct { uint32_t heads, kv_heads, head_dim, pos0, window, full, cap, extent, rel_dim; } aa = {
            heads, kvh, hd, g->pos, c->window, (uint32_t)full, cap, extent, c->rel_dim};
        bind(e, "ink2_attend_t", 7, ab, &aa, sizeof aa);
        [e->enc dispatchThreadgroups:MTLSizeMake(heads, e->t, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
        fence(e);
    }
    if (!gated) elems(e, "ink2_mul_sigmoid", (size_t)e->t * heads * hd, 2, (Buf[]){A(g, r->att), A(g, r->gate)}, 0);
    lin(e, W(g, "blk.%u.attn_output.weight", i), &y->o, A(g, r->att), A(g, r->tmp));
}

static void moe(Enc *e, uint32_t i) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Ink2Layer *y = &g->m->layer[i];
    const Regions *r = &g->r;
    uint32_t H = c->hidden, F = c->ffn, K = c->top_k, E = c->experts;
    int nv = y->gate_up.type == INK2_NVFP4;
    uint64_t gbytes = (uint64_t)2 * F * (nv ? H / 64 * 36 : H / 32 * 33), dbytes = (uint64_t)H * (nv ? F / 64 * 36 : F / 32 * 33);
    Buf gw = W(g, "blk.%u.ffn_gate_up_exps.weight", i), gf = nv ? W(g, "blk.%u.ffn_gate_up_exps.scale", i) : gw;
    Buf dw = W(g, "blk.%u.ffn_down_exps.weight", i), df = nv ? W(g, "blk.%u.ffn_down_exps.scale", i) : dw;
    Buf bias = W(g, "blk.%u.exp_probs_b.bias", i), ids = {g->ids, 0};
    lin(e, W(g, "blk.%u.ffn_gate_inp.weight", i), &y->router, A(g, r->x), A(g, r->router));
    struct { uint32_t t, experts, k; float scale; } ra = {e->t, E, K, c->route_scale};
    go(e, "ink2_router_par", MTLSizeMake(e->t, 1, 1), 128, 4, (Buf[]){A(g, r->router), bias, ids, A(g, r->weights)}, &ra, sizeof ra);
    if (decoding(e)) {                                         /* each token's k experts */
        ExpertArgs ga = {y->gate_up.type, 2 * F, H, K, gbytes, c->gate_softcap, c->up_softcap};
        ExpertArgs da = {y->down.type, H, F, K, dbytes, c->gate_softcap, c->up_softcap};
        parallel_begin(e);
        for (size_t t = 0; t < e->t; t++) {
            Buf bufs[5] = {gw, gf, at(ids, t * K), Aplus(g, r->x, t * H), Aplus(g, r->act, t * K * F)};
            go(e, "ink2_expert_gate_up_pair", MTLSizeMake((F + 3) / 4, K, 1), 128, 5, bufs, &ga, sizeof ga);
        }
        parallel_end(e);
        parallel_begin(e);
        for (size_t t = 0; t < e->t; t++) {
            Buf bufs[6] = {dw, df, at(ids, t * K), Aplus(g, r->act, t * K * F), Aplus(g, r->weights, t * K), Aplus(g, r->moe_out, t * H)};
            go(e, "ink2_expert_down4", MTLSizeMake((H + 3) / 4, 1, 1), 128, 6, bufs, &da, sizeof da);
        }
        parallel_end(e);
        return;
    }
    /* prefill: pairs grouped by expert, their inputs gathered in group order (through ypair), grouped
     * GEMMs, then each token's k experts in slot order */
    uint32_t pairs = e->t * K, fixed = g->expert_tile;         /* 64, 32, 16 or 8: one tile size (tests) */
    struct { uint32_t pairs, experts, tile_rows; } gra = {pairs, E, fixed};
    Buf grp = {g->group, 0}, ord = {g->order, 0}, whr = {g->where, 0}, ypair = A(g, r->ypair);
    go(e, "ink2_group", MTLSizeMake(1, 1, 1), 128, 4, (Buf[]){ids, grp, ord, whr}, &gra, sizeof gra);
    struct { uint32_t t, n, k; } ca = {e->t, H, K};
    bind(e, "ink2_gather", 3, (Buf[]){A(g, r->x), ord, ypair}, &ca, sizeof ca);
    [e->enc dispatchThreads:MTLSizeMake(H / 4, pairs, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    fence(e);
    /* one dispatch per tile size, for as many tiles as it can have (the kernels read the real count):
     * an expert has up to t rows, so `least` tokens are needed, and one tile of each size below 64 */
    static const struct { uint32_t rows, least; const char *gate_up, *down; } size[4] = {
        {64, 49, "ink2_gate_up_direct64", "ink2_down_direct64"}, {32, 17, "ink2_gate_up_direct32", "ink2_down_direct32"},
        {16, 9, "ink2_gate_up_direct16", "ink2_down_direct16"}, {8, 1, "ink2_gate_up_direct8", "ink2_down_direct8"}};
    ExpertGemmArgs gga = {y->gate_up.type, 2 * F, H, E, fixed, gbytes, c->gate_softcap, c->up_softcap};
    ExpertGemmArgs dga = {y->down.type, H, F, E, fixed, dbytes, c->gate_softcap, c->up_softcap};
    for (int down = 0; down < 2; down++) {
        parallel_begin(e);
        for (int s = 0; s < 4; s++) {
            uint32_t m = size[s].rows, tiles = fixed ? pairs / m + E : s ? min_u(E, pairs) : pairs / m + min_u(E, pairs / 49);
            if (fixed ? m != fixed : e->t < size[s].least) continue;
            if (down) go(e, size[s].down, MTLSizeMake((H + 63) / 64, tiles, 1), 128, 5,
                         (Buf[]){dw, df, grp, A(g, r->act), ypair}, &dga, sizeof dga);
            else go(e, size[s].gate_up, MTLSizeMake((F + 63) / 64, tiles, 1), 128, 5,
                    (Buf[]){gw, gf, grp, ypair, A(g, r->act)}, &gga, sizeof gga);
        }
        parallel_end(e);
    }
    bind(e, "ink2_expert_combine", 4, (Buf[]){A(g, r->ypair), whr, A(g, r->weights), A(g, r->moe_out)}, &ca, sizeof ca);
    [e->enc dispatchThreads:MTLSizeMake(H, e->t, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    fence(e);
}

static void layer(Enc *e, uint32_t i, uint32_t slot, uint32_t nb, int with_msgs) {
    Ink2Gpu *g = e->g;
    const Ink2Config *c = &g->m->c;
    const Regions *r = &g->r;
    uint32_t H = c->hidden;
    size_t n = (size_t)e->t * H, st[MAX_STATES];
    size_t q_in = r->qkv, k_in = r->qkv + TH(g), v_in = r->qkv + 2 * TH(g);
    /* a sliding layer without loop messages feeds the same normed input to q, k and v */
    int same = !c->full[i] && !with_msgs;
    if (same) k_in = v_in = q_in;
    if (i == 0) {
        parallel_begin(e);
        copy(e, A(g, r->h), A(g, q_in), n);
        if (!same) { copy(e, A(g, r->h), A(g, k_in), n); copy(e, A(g, r->h), A(g, v_in), n); }
        parallel_end(e);
    } else {
        uint32_t ns = states(g, r->blocks, nb, 1, (size_t[]){r->h}, st);
        if (c->full[i]) depth(e, W(g, "blk.%u.attn_res_query.weight", i), 3, st, ns, A(g, r->qkv), e->t);   /* q, k, v regions */
        else {
            depth(e, W(g, "blk.%u.attn_res_query.weight", i), 1, st, ns, A(g, q_in), e->t);
            if (!same) {
                parallel_begin(e);
                copy(e, A(g, q_in), A(g, k_in), n); copy(e, A(g, q_in), A(g, v_in), n);
                parallel_end(e);
            }
        }
    }
    if (with_msgs) {
        const Gate qkv[3] = {{"q", INK2_CTRL_Q, q_in, r->msgs}, {"k", INK2_CTRL_K, k_in, r->msgs + TH(g)},
                             {"v", INK2_CTRL_V, v_in, r->msgs + 2 * TH(g)}};
        if (decoding(e) && g->t_max >= 3 * e->t) message_gates(e, i, 3, qkv);
        else for (int j = 0; j < 3; j++) message_gates(e, i, 1, &qkv[j]);
    }
    const char *norms[3] = {"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"};
    size_t ins[3] = {q_in, k_in, v_in};
    parallel_begin(e);
    for (int k = 0; k < (same ? 1 : 3); k++)
        rms(e, A(g, ins[k]), W(g, "blk.%u.%s.weight", i, c->full[i] ? norms[k] : "attn_norm"), A(g, ins[k]), e->t, H, H, H, c->eps);
    parallel_end(e);
    attention(e, i, slot, k_in, v_in);
    /* the residual sum: the layer input plus the attention, or, when the input becomes a residual
     * source (a new block), the attention alone */
    int restart = i % c->block == 0;
    parallel_begin(e);
    conv(e, W(g, "blk.%u.attn_post_conv.weight", i), (Buf){nil, 0}, (Buf){g->conv, g->conv_off[2][slot] * sizeof(float)},
         A(g, r->tmp), A(g, r->resid), restart ? (Buf){nil, 0} : A(g, r->h), H, H, 0, 0, 0, 0);
    if (restart) copy(e, A(g, r->h), Aplus(g, r->blocks, nb * TH(g)), n);
    parallel_end(e);
    uint32_t ns = restart ? states(g, r->blocks, nb, 2, (size_t[]){r->h, r->resid}, st)
                          : states(g, r->blocks, nb, 1, (size_t[]){r->resid}, st);
    depth(e, W(g, "blk.%u.ffn_res_query.weight", i), 1, st, ns, A(g, r->m_in), e->t);
    if (with_msgs) message_gates(e, i, 1, &(Gate){"ffn", INK2_CTRL_FFN, r->m_in, r->msgs + 3 * TH(g)});
    rms(e, A(g, r->m_in), W(g, "blk.%u.ffn_norm.weight", i), A(g, r->x), e->t, H, H, H, c->eps);
    moe(e, i);
    conv(e, W(g, "blk.%u.ffn_post_conv.weight", i), (Buf){nil, 0}, (Buf){g->conv, g->conv_off[3][slot] * sizeof(float)},
         A(g, r->moe_out), A(g, r->h), A(g, r->resid), H, H, 0, 0, 0, 0);   /* the layer's output, in place of its input */
}

/* ------------------------------------------------------------------ a block of tokens */

/* One block's command buffer at position g->pos: the tokens are read from `tokens` when it runs. */
static id<MTLCommandBuffer> encode_block(Ink2Gpu *g, uint32_t T, bool trace, bool exact) {
    const Ink2Model *m = g->m;
    const Ink2Config *c = &m->c;
    const Regions *r = &g->r;
    uint32_t H = c->hidden, nb = 0, pre_nb = 0, prev_nb = 0;
    size_t n = (size_t)T * H, last = (size_t)(T - 1) * H, st[MAX_STATES];
    Enc e = enc_open(g, T, exact);
    struct { uint32_t n; float value; } ea = {H, 0};
    bind(&e, "ink2_embed_t", 3, (Buf[]){W(g, "token_embd.weight"), (Buf){g->tokens, 0}, A(g, r->tmp)}, &ea, sizeof ea);
    [e.enc dispatchThreads:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    fence(&e);
    rms(&e, A(g, r->tmp), W(g, "token_embd_norm.weight"), A(g, r->h), T, H, H, H, c->eps);
    for (size_t k = 0; k < m->n_steps; k++) {
        const LoopStep *step = &m->steps[k];
        if (step->first_of_pass) {          /* keep the finished pass for the messages, restart from pre-loop */
            prev_nb = nb > pre_nb + 1 ? nb - pre_nb - 1 : 0;
            for (uint32_t b = 0; b < prev_nb; b++) copy(&e, Aplus(g, r->blocks, (pre_nb + 1 + b) * TH(g)), Aplus(g, r->prev_blocks, b * TH(g)), n);
            copy(&e, A(g, r->h), A(g, r->prev_h), n);
            copy(&e, A(g, r->pre_h), A(g, r->h), n);
            for (uint32_t b = 0; b < pre_nb; b++) copy(&e, Aplus(g, r->pre_blocks, b * TH(g)), Aplus(g, r->blocks, b * TH(g)), n);
            nb = pre_nb;
        }
        if (step->layer == c->loop_start && step->pass == 0) {
            copy(&e, A(g, r->h), A(g, r->pre_h), n);
            for (uint32_t b = 0; b < nb; b++) copy(&e, Aplus(g, r->blocks, b * TH(g)), Aplus(g, r->pre_blocks, b * TH(g)), n);
            pre_nb = nb;
        }
        if (step->pass > 0) {
            uint32_t ns = states(g, r->prev_blocks, prev_nb, 1, (size_t[]){r->prev_h}, st);
            Buf q = W(g, "loop_msg_query.weight");
            q.off += (NSUInteger)(step->layer - c->loop_start) * 4 * H * sizeof(float);
            depth(&e, q, 4, st, ns, A(g, r->msgs), T);
        }
        layer(&e, step->layer, step->slot, nb, step->pass > 0);
        if (step->layer % c->block == 0) nb++;      /* layer() saved its input there */
        if (trace) copy(&e, Aplus(g, r->h, last), Aplus(g, r->trace, k * H), H);
        for (uint32_t j = 0; g->visits && j < INK2_GPU_VISITS; j++)
            if (g->visit[j] == k + 1 && k + 1 < m->n_steps) copy(&e, A(g, r->h), (Buf){g->visits, j * TH(g) * sizeof(float)}, n);
    }
    for (uint32_t j = 0; g->visits && j < INK2_GPU_VISITS; j++)      /* the final state of every token */
        if (g->visit[j] == m->n_steps) {
            Buf out = {g->visits, j * TH(g) * sizeof(float)};
            uint32_t all = states(g, r->blocks, nb, 1, (size_t[]){r->h}, st);
            depth(&e, W(g, "output_res_query.weight"), 1, st, all, A(g, r->tmp), T);
            rms(&e, A(g, r->tmp), W(g, "output_norm.weight"), out, T, H, H, H, c->eps);
        }
    /* the output head, for the block's last token (exact: for every token) */
    uint32_t out = exact ? T : 1, ns = states(g, r->blocks, nb, 1, (size_t[]){r->h}, st);
    for (uint32_t s = 0; s < ns; s++) st[s] += (size_t)(T - out) * H;
    e.t = out;
    depth(&e, W(g, "output_res_query.weight"), 1, st, ns, A(g, r->tmp), out);
    rms(&e, A(g, r->tmp), W(g, "output_norm.weight"), A(g, r->x), out, H, H, H, c->eps);
    lin(&e, W(g, "output.weight"), &m->output, A(g, r->x), A(g, r->logits));
    elems(&e, "ink2_softcap", (size_t)out * c->vocab_unpadded, 1, (Buf[]){A(g, r->logits)}, c->logit_softcap);
    [e.enc endEncoding];
    return e.cb;
}

/* the GPU time of each stage of the block that just finished, largest first, then forget them */
void ink2_gpu_print_profile(Ink2Gpu *g, uint32_t T) {
    NSMutableDictionary<NSString *, NSNumber *> *ms = [NSMutableDictionary dictionary];
    double total = 0;
    for (NSString *k in g->stages) {
        double sum = 0;
        for (id<MTLCommandBuffer> cb in g->stages[k]) sum += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        ms[k] = @(sum);
        total += sum;
    }
    fprintf(stderr, "ink2 profile: T %u, %.1f ms\n", T, total);
    for (NSString *k in [ms keysSortedByValueUsingComparator:^(NSNumber *a, NSNumber *b) { return [b compare:a]; }])
        fprintf(stderr, "  %8.1f ms %5.1f%% %5lu x  %s\n", ms[k].doubleValue, 100 * ms[k].doubleValue / total,
                (unsigned long)g->stages[k].count, k.UTF8String);
    [g->stages removeAllObjects];
}

static int forward_block(Ink2Gpu *g, const int32_t *tokens, uint32_t T, float *logits, float *trace, bool exact) {
    @autoreleasepool {
        const Ink2Config *c = &g->m->c;
        CFAbsoluteTime began = CFAbsoluteTimeGetCurrent();
        atomic_store(&g->last_use, uptime_ns());
        g->visit_rows = 0;
        g->rows_count = 0;                          /* this block's state replaces the one rows could take back */
        id<MTLCommandBuffer> cb = g->next;
        bool reused = cb && T == 1 && !trace && !exact && g->next_pos == g->pos;     /* exact: it also logs the convs */
        g->next = nil;                              /* an unused pre-encoded buffer is dropped, never committed */
        memcpy(g->tokens.contents, tokens, T * sizeof *tokens);   /* the previous block has finished reading them */
        if (!reused) cb = encode_block(g, T, trace != NULL, exact);
        CFAbsoluteTime encoded = CFAbsoluteTimeGetCurrent();
        [cb commit];
        uint32_t pos0 = g->pos;
        g->pos += T;
        /* a caller that wanted logits samples a token and decodes it next: encode that token's
         * buffer now, hidden behind this one's GPU time (~0.9 ms of CPU per token) */
        if (logits && !trace && !exact && g->pos < g->n_ctx && !g->profile && !g->no_preencode) {
            g->next = encode_block(g, 1, false, false);
            g->next_pos = g->pos;
        }
        [cb waitUntilCompleted];
        if (g->profile) ink2_gpu_print_profile(g, T);
        if (g->timing)                            /* where a block's time goes: CPU encoding, GPU work */
            fprintf(stderr, "ink2 timing: T %u, encode %.2f ms%s, GPU %.2f ms, wall %.2f ms\n", T, (encoded - began) * 1e3,
                    reused ? " (pre-encoded)" : "", (cb.GPUEndTime - cb.GPUStartTime) * 1e3, (CFAbsoluteTimeGetCurrent() - began) * 1e3);
        if (cb.error) {
            fprintf(stderr, "ink2 gpu: %s\n", cb.error.localizedDescription.UTF8String);
            g->next = nil;
            g->pos = pos0;
            return -1;
        }
        const float *base = g->act.contents;
        g->visit_rows = T;
        if (logits) memcpy(logits, base + g->r.logits, (size_t)(exact ? T : 1) * c->vocab_unpadded * sizeof(float));
        if (trace) memcpy(trace, base + g->r.trace, g->m->n_steps * c->hidden * sizeof(float));
    }
    return 0;
}

int ink2_gpu_forward(Ink2Gpu *g, const int32_t *tokens, size_t count, float *logits, float *trace,
                     void (*progress)(void *, size_t done, size_t total), void *ctx) {
    for (size_t done = 0; done < count;) {
        uint32_t T = (uint32_t)(count - done < g->t_max ? count - done : g->t_max);
        if (g->pos + T > g->n_ctx) return -1;
        for (size_t i = 0; i < T; i++) if (tokens[done + i] < 0 || (uint32_t)tokens[done + i] >= g->m->c.vocab) return -1;
        bool last = done + T == count;
        if (forward_block(g, tokens + done, T, last ? logits : NULL, last ? trace : NULL, false)) return -1;
        done += T;
        if (progress) progress(ctx, done, count);
    }
    return 0;
}

int ink2_gpu_rows(Ink2Gpu *g, const int32_t *tokens, uint32_t count, float *logits, float *trace) {
    if (!count || count > INK2_ROWS || count > g->t_max || g->pos + count > g->n_ctx) return -1;
    for (uint32_t i = 0; i < count; i++) if (tokens[i] < 0 || (uint32_t)tokens[i] >= g->m->c.vocab) return -1;
    uint32_t from = g->pos;
    if (forward_block(g, tokens, count, logits, trace, true)) return -1;
    g->rows_from = from;
    g->rows_count = count;
    return 0;
}

/* Keys and values past the new position are overwritten when their tokens come. In a sliding ring
 * the rows have overwritten only keys out of the window of every position that can be kept: it
 * holds window + T_max positions, and count <= T_max. The convs keep just their last inputs, so
 * their histories come back from the log. The GPU is idle: every block is waited for. */
int ink2_gpu_keep(Ink2Gpu *g, uint32_t keep) {
    const Ink2Config *c = &g->m->c;
    if (!g->rows_count || keep > g->rows_count) return -1;
    float *hist = g->conv.contents;
    const float *log = g->log.contents;
    for (size_t s = 0; keep < g->rows_count && s < g->m->n_steps; s++) {
        uint32_t i = g->m->steps[s].layer, slot = g->m->steps[s].slot;
        uint32_t kv = c->full[i] ? c->kv_heads * c->head_dim : c->kv_heads_swa * c->head_dim_swa;
        for (int j = 0; j < 4; j++) {
            size_t C = j < 2 ? kv : c->hidden, at = g->conv_off[j][slot];
            memcpy(hist + at, log + at / (c->conv_taps - 1) * log_rows(c) + keep * C, (c->conv_taps - 1) * C * sizeof *hist);
        }
    }
    g->pos = g->rows_from + keep;
    g->visit_rows = g->visits ? keep : 0;
    g->rows_count = 0;
    return 0;
}

int ink2_gpu_keep_visits(Ink2Gpu *g, const uint32_t visits[INK2_GPU_VISITS]) {
    for (int j = 0; j < INK2_GPU_VISITS; j++) if (!visits[j] || visits[j] > g->m->n_steps) return -1;
    if (!g->visits) g->visits = [g->dev newBufferWithLength:INK2_GPU_VISITS * TH(g) * sizeof(float) options:MTLResourceStorageModeShared];
    if (!g->visits) return -1;
    memcpy(g->visit, visits, sizeof g->visit);
    g->visit_rows = 0;
    g->next = nil;                                  /* encoded without the copies */
    return 0;
}

int ink2_gpu_visits(const Ink2Gpu *g, uint32_t count, float *out) {
    size_t H = g->m->c.hidden;
    if (!g->visits || !count || count > g->visit_rows) return -1;
    const float *all = g->visits.contents;
    for (size_t t = 0; t < count; t++)
        for (size_t j = 0; j < INK2_GPU_VISITS; j++) memcpy(out + (t * INK2_GPU_VISITS + j) * H, all + j * TH(g) + t * H, H * sizeof *out);
    return 0;
}

int ink2_gpu_token(Ink2Gpu *g, int32_t token, float *logits, float *trace) {
    return ink2_gpu_forward(g, &token, 1, logits, trace, NULL, NULL);
}

/* ------------------------------------------------------------------ setup */

static const char *const KERNELS[] = {
    "ink2_copy", "ink2_add", "ink2_mul_sigmoid", "ink2_softcap", "ink2_gate_mix", "ink2_group", "ink2_expert_combine",
    "ink2_rms_t", "ink2_head_clip_t", "ink2_kv_post", "ink2_depth_t", "ink2_conv_t", "ink2_conv_log", "ink2_attend_t",
    "ink2_embed_t", "ink2_attend_mm", "ink2_gemm64", "ink2_attend_split", "ink2_attend_split_g", "ink2_attend_merge", "ink2_attend_merge_w", "ink2_matvec8",
    "ink2_router_par", "ink2_expert_gate_up_pair", "ink2_expert_down4", "ink2_depth1", "ink2_gemm16", "ink2_gemm64d",
    "ink2_gemm16d", "ink2_gather", "ink2_gate_up_direct64", "ink2_gate_up_direct32", "ink2_gate_up_direct16",
    "ink2_gate_up_direct8", "ink2_down_direct64", "ink2_down_direct32", "ink2_down_direct16", "ink2_down_direct8",
    "ink2_matvec12", "ink2_matvec12_2", "ink2_matvec12_3", "ink2_matvec12_4", "ink2_matvec12_5", "ink2_matvec12_6",
    "ink2_matvec12_7", "ink2_matvec12_8", "ink2_matvec_f8", "ink2_matvec_f8_2", "ink2_matvec_f8_3", "ink2_matvec_f8_4",
    "ink2_matvec_f8_5", "ink2_matvec_f8_6", "ink2_matvec_f8_7", "ink2_matvec_f8_8", "ink2_spark_mix", "ink2_spark_heads", "ink2_spark_rows", "ink2_spark_fill",
    "ink2_spark_attend", "ink2_spark_merge", "ink2_spark_gated", "ink2_spark_concat", "ink2_spark_state",
    "ink2_spark_transpose", "ink2_spark_pick", "ink2_spark_choose"};

/* About 2 s after the last command buffer the system no longer keeps the buffers ready for the GPU,
 * and the next one waits ~200 ms for them: most chat turns did. A residency set on the queue, or one
 * requestResidency, do not prevent it; a request every 0.5 s does (wait ~10 ms after 25 s idle). It
 * stops KEEP_S after the last block, so an unused chat gives the memory back. Not used when the
 * model and its buffers are over 85% of the GPU budget (as for the qwen4 engine). */
enum { KEEP_S = 180 };
static void start_keepalive(Ink2Gpu *g) {
    if (@available(macOS 15.0, *)) {
        NSError *e = nil;
        id<MTLResidencySet> set = [g->dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        if (!set) return;
        const GgufPlan *plan = gpu_weights_plan(g->store);
        for (size_t i = 0; i < plan->weight_count; i++) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)gpu_weights_buffer(g->store, &plan->weights[i]);
            if (![set containsAllocation:b]) [set addAllocation:b];
        }
        for (id<MTLBuffer> b in @[g->act, g->kv, g->conv]) [set addAllocation:b];
        if (g->packed) [set addAllocation:g->packed];
        if (g->rounded) [set addAllocation:g->rounded];
        [set commit];
        [g->queue addResidencySet:set];
        g->residency = set;
        atomic_store(&g->last_use, uptime_ns());
        g->keep_queue = dispatch_queue_create("picoforge.ink2.keepalive", DISPATCH_QUEUE_SERIAL);
        g->keep_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g->keep_queue);
        dispatch_source_set_timer(g->keep_timer, DISPATCH_TIME_NOW, NSEC_PER_SEC / 2, NSEC_PER_SEC / 10);
        dispatch_source_set_event_handler(g->keep_timer, ^{
            if (uptime_ns() - atomic_load(&g->last_use) < KEEP_S * (uint64_t)NSEC_PER_SEC) [set requestResidency];
        });
        dispatch_resume(g->keep_timer);
    }
}

static void stop_keepalive(Ink2Gpu *g) {
    if (!g->keep_timer) return;
    dispatch_source_cancel(g->keep_timer);
    dispatch_sync(g->keep_queue, ^{});           /* a request in flight finishes before g goes */
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> set = g->residency;
        [set endResidency];
        [g->queue removeResidencySet:set];
    }
    g->keep_timer = nil; g->keep_queue = nil; g->residency = nil;
}

_Static_assert(sizeof KERNELS / sizeof *KERNELS <= sizeof ((Ink2Gpu *)0)->pnames / sizeof (char *), "pnames is too small");

static uint32_t env_number(const char *name) {
    const char *v = getenv(name);
    return v ? (uint32_t)strtoul(v, NULL, 10) : 0;
}

int ink2_gpu_open(Ink2Gpu **out, const Ink2Model *m, const char *metallib, uint32_t n_ctx, char *err, size_t cap) {
    @autoreleasepool {
        *out = NULL;
        Ink2Gpu *g = calloc(1, sizeof *g);
        if (!g) return fail(err, cap, "ink2 gpu: out of memory");
        g->profile = getenv("PICOFORGE_INK2_PROFILE") != NULL;
        g->timing = getenv("PICOFORGE_INK2_TIMING") != NULL;
        g->no_preencode = getenv("PICOFORGE_INK2_NO_PREENCODE") != NULL;
        g->no_shared_keys = getenv("PICOFORGE_INK2_NO_SHARED_KEYS") != NULL;
        g->no_wide_merge = getenv("PICOFORGE_INK2_NARROW_MERGE") != NULL;
        g->dense_tile = env_number("PICOFORGE_INK2_DENSE_TILE");
        g->expert_tile = env_number("PICOFORGE_INK2_EXPERT_TILE");
        g->scores_min = env_number("PICOFORGE_INK2_SCORES_MIN");
        g->stages = [NSMutableDictionary dictionary];
        const Ink2Config *c = &m->c;
        g->m = m;
        g->n_ctx = n_ctx;
        /* prefill block size: 3668-token prompt, AC (2026-11-29): 256 -> 202 tok/s, 512 -> 246,
         * 1024 -> 285, 2048 -> 306 (more rows per expert tile); ~1 GB of activations and ~1 GB of
         * sliding rings at 2048. 4096 gives 3.5% more on 16K tokens (551 against 532 tok/s, the same
         * bits) and 8192 no more than that, for twice the memory and a stop twice as late: not the
         * default (bench/ink2/prefill_blocks_20261202) */
        const char *chunk = getenv("PICOFORGE_INK2_CHUNK");
        g->t_max = chunk ? (uint32_t)strtoul(chunk, NULL, 10) : 2048;
        if (g->t_max < 1) g->t_max = 1;
        if (g->t_max > n_ctx) g->t_max = n_ctx;
        g->max_blocks = c->layers / c->block + 2;
        if (g->max_blocks + 2 > MAX_STATES) { free(g); return fail(err, cap, "ink2 gpu: too many residual blocks"); }
        if (c->conv_taps < 2 || c->conv_taps > 9) { free(g); return fail(err, cap, "ink2 gpu: short convolutions of 2 to 9 taps only"); }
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
            g->pnames[g->npipes] = KERNELS[i];
            g->pstates[g->npipes++] = (__bridge void *)p;    /* retained by g->pipes */
        }
        g->store = gpu_weights_open((__bridge void *)g->dev, &m->g, 0);
        const GgufPlan *plan = gpu_weights_plan(g->store);
        size_t cap2 = 1;
        while (cap2 < 2 * plan->weight_count) cap2 <<= 1;
        g->wtab = calloc(cap2, sizeof *g->wtab);
        g->wmask = cap2 - 1;
        if (!g->wtab) { free(g); return fail(err, cap, "ink2 gpu: out of memory"); }
        for (size_t i = 0; i < plan->weight_count; i++) {
            size_t at = fnv(plan->weights[i].tensor.name) & g->wmask;
            while (g->wtab[at]) at = (at + 1) & g->wmask;
            g->wtab[at] = &plan->weights[i];
        }
        carve(c, g->t_max, g->max_blocks, m->n_steps, n_ctx, &g->r);
        /* caches per slot: keys and values (a ring of window + T_max in sliding layers), four conv histories */
        g->k_off = calloc(m->n_steps, sizeof *g->k_off);
        g->v_off = calloc(m->n_steps, sizeof *g->v_off);
        for (int j = 0; j < 4; j++) g->conv_off[j] = calloc(m->n_steps, sizeof *g->conv_off[j]);
        size_t kv_total = 0, conv_total = 0;
        for (size_t s = 0; s < m->n_steps; s++) {
            uint32_t i = m->steps[s].layer, slot = m->steps[s].slot;
            int full = c->full[i];
            size_t kv = (size_t)(full ? c->kv_heads * c->head_dim : c->kv_heads_swa * c->head_dim_swa);
            size_t rows = ring_cap(g, full);
            g->k_off[slot] = kv_total; kv_total += rows * kv;
            g->v_off[slot] = kv_total; kv_total += rows * kv;
            for (int j = 0; j < 4; j++) {
                g->conv_off[j][slot] = conv_total;
                conv_total += (c->conv_taps - 1) * (j < 2 ? kv : c->hidden);
            }
        }
        /* past the GPU budget the Mac swaps or freezes: refuse before allocating */
        double need = (double)m->g.file_size + (double)(g->r.total + kv_total + conv_total +
                       conv_total / (c->conv_taps - 1) * log_rows(c)) * sizeof(float);
        double budget = (double)g->dev.recommendedMaxWorkingSetSize;
        if (need > budget) {
            ink2_gpu_close(g);
            return fail(err, cap, "a context of %u tokens needs %.1f GiB with the model, the GPU budget is %.1f GiB",
                        n_ctx, need / 1073741824.0, budget / 1073741824.0);
        }
        uint32_t pairs = g->t_max * c->top_k;
        g->act = [g->dev newBufferWithLength:g->r.total * sizeof(float) options:MTLResourceStorageModeShared];
        g->kv = [g->dev newBufferWithLength:kv_total * sizeof(float) options:MTLResourceStorageModePrivate];
        g->conv = [g->dev newBufferWithLength:conv_total * sizeof(float) options:MTLResourceStorageModeShared];
        memset(g->conv.contents, 0, conv_total * sizeof(float));      /* conv histories start at zero */
        g->log = [g->dev newBufferWithLength:conv_total / (c->conv_taps - 1) * log_rows(c) * sizeof(float) options:MTLResourceStorageModeShared];
        g->ids = [g->dev newBufferWithLength:pairs * sizeof(int) options:MTLResourceStorageModeShared];
        g->tokens = [g->dev newBufferWithLength:g->t_max * sizeof(int) options:MTLResourceStorageModeShared];
        g->group = [g->dev newBufferWithLength:(size_t)5 * (c->experts + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g->order = [g->dev newBufferWithLength:pairs * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g->where = [g->dev newBufferWithLength:pairs * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!g->act || !g->kv || !g->conv || !g->log || !g->ids || !g->tokens || !g->group || !g->order || !g->where || !g->store) {
            ink2_gpu_close(g);
            return fail(err, cap, "ink2 gpu: buffers");
        }
        if (m->rounded) {                                 /* the 8-bit model's matrices, where the model keeps them */
            g->rounded = [g->dev newBufferWithBytesNoCopy:m->rounded length:m->rounded_bytes options:MTLResourceStorageModeShared deallocator:nil];
            if (!g->rounded) { ink2_gpu_close(g); return fail(err, cap, "ink2 gpu: the 8-bit weights"); }
            need += (double)m->rounded_bytes;
        }
        size_t pack = getenv("PICOFORGE_INK2_NO_PACK") ? 0 : packed_bytes(m);
        if (pack && need + (double)pack <= 0.85 * budget) {
            pack_weights(g, pack);
            need += (double)pack;
        }
        if (need <= 0.85 * budget && !getenv("PICOFORGE_INK2_NO_KEEPALIVE")) start_keepalive(g);
        *out = g;
    }
    return 0;
}

void ink2_gpu_reset(Ink2Gpu *g) {
    g->pos = 0;
    g->visit_rows = 0;
    g->rows_count = 0;
    g->next = nil;
    memset(g->conv.contents, 0, g->conv.length);
}

uint32_t ink2_gpu_position(const Ink2Gpu *g) { return g->pos; }
uint32_t ink2_gpu_capacity(const Ink2Gpu *g) { return g->n_ctx; }
uint32_t ink2_gpu_chunk(const Ink2Gpu *g) { return g->t_max; }

/* ------------------------------------------------------------------ saved states */

typedef struct { char magic[8]; uint32_t pos, slots; uint64_t conv_bytes; } StateHead;

/* The key and value rows a later token can read, slot by slot in position order (so the ring size
 * does not matter). The caches are private to the GPU: they pass through a shared buffer. */
static bool state_rows(Ink2Gpu *g, FILE *f, uint32_t pos, bool read) {
    const Ink2Config *c = &g->m->c;
    const size_t stage_bytes = 64u << 20;
    id<MTLBuffer> stage = [g->dev newBufferWithLength:stage_bytes options:MTLResourceStorageModeShared];
    if (!stage) return false;
    for (size_t s = 0; s < g->m->n_steps; s++) {
        int full = c->full[g->m->steps[s].layer];
        uint32_t slot = g->m->steps[s].slot, cap = ring_cap(g, full);
        size_t row = (size_t)(full ? c->kv_heads * c->head_dim : c->kv_heads_swa * c->head_dim_swa) * sizeof(float);
        uint32_t first = full || pos + 1 <= c->window ? 0 : pos + 1 - c->window, most = (uint32_t)(stage_bytes / row);
        for (int side = 0; side < 2; side++)
            for (uint32_t p = first, n; p < pos; p += n) {
                uint32_t at = p % cap;
                n = pos - p < cap - at ? pos - p : cap - at;    /* up to the end of the ring */
                if (n > most) n = most;
                size_t bytes = n * row, offset = (side ? g->v_off : g->k_off)[slot] * sizeof(float) + at * row;
                if (read && fread(stage.contents, 1, bytes, f) != bytes) return false;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:read ? stage : g->kv sourceOffset:read ? 0 : offset
                                toBuffer:read ? g->kv : stage destinationOffset:read ? offset : 0 size:bytes];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) return false;
                }
                if (!read && fwrite(stage.contents, 1, bytes, f) != bytes) return false;
            }
    }
    return true;
}

int ink2_gpu_state_write(Ink2Gpu *g, FILE *f) {
    StateHead h = {.magic = "INK2ST1", .pos = g->pos, .slots = (uint32_t)g->m->n_steps, .conv_bytes = g->conv.length};
    atomic_store(&g->last_use, uptime_ns());
    @autoreleasepool {
        return fwrite(&h, sizeof h, 1, f) == 1 && fwrite(g->conv.contents, 1, g->conv.length, f) == g->conv.length &&
               state_rows(g, f, g->pos, false) ? 0 : -1;
    }
}

int ink2_gpu_state_read(Ink2Gpu *g, FILE *f) {
    StateHead h;
    ink2_gpu_reset(g);
    atomic_store(&g->last_use, uptime_ns());
    @autoreleasepool {
        if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "INK2ST1", 8) && h.pos <= g->n_ctx &&
            h.slots == g->m->n_steps && h.conv_bytes == g->conv.length &&
            fread(g->conv.contents, 1, g->conv.length, f) == g->conv.length && state_rows(g, f, h.pos, true)) {
            g->pos = h.pos;
            return 0;
        }
    }
    ink2_gpu_reset(g);
    return -1;
}

void ink2_gpu_memory(const Ink2Gpu *g, uint64_t *in_use, uint64_t *budget) {
    *in_use = g->dev.currentAllocatedSize;
    *budget = g->dev.recommendedMaxWorkingSetSize;
}

void ink2_gpu_close(Ink2Gpu *g) {
    if (!g) return;
    stop_keepalive(g);
    if (g->store) gpu_weights_close(g->store);
    free(g->wtab);
    free(g->pack); free(g->pack_at);
    free(g->k_off); free(g->v_off);
    for (int j = 0; j < 4; j++) free(g->conv_off[j]);
    g->act = nil; g->kv = nil; g->conv = nil; g->log = nil; g->visits = nil; g->ids = nil; g->tokens = nil; g->group = nil; g->order = nil; g->where = nil;
    g->packed = nil; g->rounded = nil;
    g->stages = nil; g->pipes = nil; g->queue = nil; g->dev = nil; g->next = nil;
    free(g);
}
