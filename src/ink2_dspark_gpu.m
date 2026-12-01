/* ink2_dspark_gpu.m — DSpark on Metal (tools/ink2/dspark.py has the equations and their sources).
 *
 * Context: for each token of a block the target has run, a layer's mix of four target states gives
 * its key and value. A local layer keeps a ring of them, the global one all of them. The states of
 * a few tokens wait on the CPU and go in together, in the next draft's command buffer or when
 * SPARK_PENDING of them wait: one update costs almost the same for 1 token as for 64.
 * Draft: the block is the anchor and block - 1 masks, one pass of three layers. Its keys and values
 * go after the context, where the next context rows will overwrite them. Then the Markov head picks
 * the drafts one after the other on the GPU, inside the same command buffer: each one changes the
 * logits of the next. The block's matrices are packed as the target's (ink2_pack.h), and the decode
 * kernels read them once for its 8 rows. The unembedding U (0.9 GB) is read once for all of them. A draft's bias is
 * U (A latent + a) = (U A) latent + U a, and U A [vocab, rank] and U a are made once, at load. */
#include "ink2_gpu_internal.h"
#include "ink2_dspark_gpu.h"
#include <math.h>

enum { SPARK_KEYS = 1024, SPARK_TURNS = 2, SPARK_PENDING = 64 };   /* ink2.metal; turn tables: the context's, the block's */

/* a block's matrix; pack: its copy in s->packed, if it can be packed (a fixture's cannot) */
typedef struct { Buf w; uint32_t rows, cols; bool packed; Packed pack; } SparkMat;

typedef struct {
    Buf dflare_norm, in_norm, post_norm, q_norm, k_norm, k_norm_ctx;
    Buf k_ctx, v_ctx;
    SparkMat q, k, v, o, gate, up, down;
    size_t kc, vc;                               /* in the kv buffer, in floats */
    uint32_t cap;
} SparkLayer;

struct Ink2DsparkGpu {
    Ink2Gpu *g;
    const Ink2Dspark *d;
    GpuWeightStore *store;
    SparkLayer layer[INK2_DSPARK_LAYERS];
    Buf mask, norm, markov_norm, markov_embed, rnn, rnn_bias;
    float alpha[INK2_DSPARK_VISITS][INK2_DSPARK_VISITS];    /* softmaxed rows of fuse_weight */
    id<MTLBuffer> pending;                       /* [4][SPARK_PENDING, H]: the states of the last `waiting` tokens */
    uint32_t waiting;
    size_t rows_max;                             /* tokens in one context update, or rows of a block */
    id<MTLBuffer> packed, kv, work, turn, low, bias, part, best, tokens, probs;
    /* regions of `work`, in floats */
    size_t x, n, q, k, v, qn, att, o, gate, up, rows, mixed, state, latent, concat, z, base;
    uint32_t first, pos;                         /* the context is of the tokens first .. pos - 1, the waiting ones included */
    double ms;
};

static int failed(char *err, size_t cap, const char *what) { return fail(err, cap, "dspark: %s", what); }

static Buf weight(const Ink2DsparkGpu *s, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const GgufBinding *b = gpu_weights_find(s->store, name);      /* ink2_dspark_open found them all */
    return (Buf){(__bridge id<MTLBuffer>)gpu_weights_buffer(s->store, b), b->offset};
}

static Buf region(const Ink2DsparkGpu *s, size_t floats) { return (Buf){s->work, floats * sizeof(float)}; }

/* y[t] = w x[t] for t rows, w BF16 [rows, cols] */
static void mul(Enc *e, Buf w, uint32_t rows, uint32_t cols, uint32_t t, Buf x, Buf y) {
    e->g->weight = cols > rows ? "narrowing" : rows > cols ? "widening" : "square";    /* the profile's label */
    struct { uint32_t t, n, k, wtype, x_stride, y_stride; } a = {t, rows, cols, 30, cols, rows};
    uint32_t m = t <= 512 ? 16 : 64;
    const char *kernel = cols % 32 == 0 ? (m == 16 ? "ink2_gemm16d" : "ink2_gemm64d") : m == 16 ? "ink2_gemm16" : "ink2_gemm64";
    go(e, kernel, MTLSizeMake((rows + 63) / 64, (t + m - 1) / m, 1), 128, 3, (Buf[]){w, x, y}, &a, sizeof a);
}

/* as mul, for the block's few rows */
static void product(Ink2DsparkGpu *s, Enc *e, const SparkMat *w, uint32_t t, Buf x, Buf y) {
    static const char *const kernel[INK2_ROWS] = {"ink2_matvec12", "ink2_matvec12_2", "ink2_matvec12_3", "ink2_matvec12_4",
        "ink2_matvec12_5", "ink2_matvec12_6", "ink2_matvec12_7", "ink2_matvec12_8"};
    if (!w->packed || t > INK2_ROWS) { mul(e, w->w, w->rows, w->cols, t, x, y); return; }
    struct { uint32_t rows, cols, type; } a = {w->rows, w->cols, 30};
    go(e, kernel[t - 1], MTLSizeMake((w->rows + 3) / 4, 1, 1), 128, 5,
       (Buf[]){{s->packed, w->pack.head}, {s->packed, w->pack.data}, w->w, x, y}, &a, sizeof a);
}

static void grid(Enc *e, const char *kernel, size_t w, size_t h, int nbuf, const Buf *bufs, const void *args, size_t len) {
    bind(e, kernel, nbuf, bufs, args, len);
    [e->enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(w < 64 ? w : 64, 1, 1)];
    fence(e);
}

static int run(Ink2DsparkGpu *s, Enc *e) {
    [e->enc endEncoding];
    [e->cb commit];
    [e->cb waitUntilCompleted];
    s->ms = (e->cb.GPUEndTime - e->cb.GPUStartTime) * 1e3;
    if (s->g->profile) ink2_gpu_print_profile(s->g, e->t);
    if (e->cb.error) fprintf(stderr, "dspark gpu: %s\n", e->cb.error.localizedDescription.UTF8String);
    return e->cb.error ? -1 : 0;
}

/* cos and sin of the positions from .. from + count - 1, in double: FP32 angles drift at long positions */
static Buf turns(Ink2DsparkGpu *s, int table, uint32_t from, uint32_t count) {
    uint32_t half = s->d->c.head_dim / 2;
    size_t at = (size_t)table * s->rows_max * half * 2;
    float *out = (float *)s->turn.contents + at;
    for (uint32_t i = 0; i < half; i++) {
        double freq = pow(s->d->c.rope_base, -(double)i / half);
        for (uint32_t t = 0; t < count; t++) {
            double angle = (from + t) * freq;
            out[((size_t)t * half + i) * 2] = (float)cos(angle);
            out[((size_t)t * half + i) * 2 + 1] = (float)sin(angle);
        }
    }
    return (Buf){s->turn, at * sizeof(float)};
}

/* Queries or keys of t rows: normed, rotated, to the rows first + i of a ring of cap rows. */
static void heads(Enc *e, uint32_t n, uint32_t d, uint32_t t, Buf x, Buf norm, Buf turn, Buf out, uint32_t first, uint32_t cap, float eps) {
    struct { uint32_t heads, d, first, cap; float eps; } a = {n, d, first, cap, eps};
    go(e, "ink2_spark_heads", MTLSizeMake(n, t, 1), (d + 31) / 32 * 32, 4, (Buf[]){x, norm, turn, out}, &a, sizeof a);
}

static void ring_rows(Enc *e, uint32_t n, uint32_t t, Buf x, Buf out, uint32_t first, uint32_t cap) {
    struct { uint32_t n, first, cap; } a = {n, first, cap};
    grid(e, "ink2_spark_rows", n, t, 2, (Buf[]){x, out}, &a, sizeof a);
}

/* The states of some tokens: those of visit j, [tokens, H], start at at(src, j * stride). */
typedef struct { Buf src; size_t stride; } States;

/* The mix of `row` of fuse_weight over the t tokens from token `from` of the states. */
static void mix(Ink2DsparkGpu *s, Enc *e, States v, uint32_t row, uint32_t from, uint32_t t, Buf norm, Buf out) {
    uint32_t H = s->d->c.hidden;
    struct { uint32_t n, stride; float alpha[4]; } a = {H, (uint32_t)v.stride, {0}};
    memcpy(a.alpha, s->alpha[row], sizeof a.alpha);
    grid(e, "ink2_spark_mix", H, t, 2, (Buf[]){at(v.src, (size_t)from * H), region(s, s->x)}, &a, sizeof a);
    rms(e, region(s, s->x), norm, out, t, H, H, H, s->d->c.eps);
}

void ink2_dspark_gpu_reset(Ink2DsparkGpu *s) { s->first = s->pos = s->waiting = 0; }

/* The keys and values of t tokens from position `from`, and the Markov head's mix of the last one. */
static void add_context(Ink2DsparkGpu *s, Enc *e, States v, uint32_t from, uint32_t t) {
    const Ink2DsparkConfig *c = &s->d->c;
    uint32_t KV = c->kv_heads * c->head_dim;
    Buf turn = turns(s, 0, from, t);
    for (uint32_t i = 0; i < c->layers; i++) {
        SparkLayer *y = &s->layer[i];
        mix(s, e, v, i, 0, t, y->dflare_norm, region(s, s->n));
        parallel_begin(e);
        mul(e, y->k_ctx, KV, c->hidden, t, region(s, s->n), region(s, s->k));
        mul(e, y->v_ctx, KV, c->hidden, t, region(s, s->n), region(s, s->v));
        parallel_end(e);
        parallel_begin(e);
        heads(e, c->kv_heads, c->head_dim, t, region(s, s->k), y->k_norm_ctx, turn, (Buf){s->kv, y->kc * sizeof(float)}, from, y->cap, c->eps);
        ring_rows(e, KV, t, region(s, s->v), (Buf){s->kv, y->vc * sizeof(float)}, from, y->cap);
        parallel_end(e);
    }
    mix(s, e, v, c->layers, t - 1, 1, s->markov_norm, region(s, s->mixed));       /* only the last token's is read */
}

static void add_waiting(Ink2DsparkGpu *s, Enc *e) {
    if (s->waiting) add_context(s, e, (States){{s->pending, 0}, (size_t)SPARK_PENDING * s->d->c.hidden}, s->pos - s->waiting, s->waiting);
}

/* The waiting tokens, or the t of the engine's last block that end at s->pos, in their own command buffer. */
static int update(Ink2DsparkGpu *s, uint32_t block) {
    @autoreleasepool {
        Enc e = enc_open(s->g, block ? block : s->waiting, 0);
        if (block) add_context(s, &e, (States){{s->g->visits, 0}, TH(s->g)}, s->pos - block, block);
        else add_waiting(s, &e);
        if (run(s, &e)) { ink2_dspark_gpu_reset(s); return -1; }
    }
    if (!block) s->waiting = 0;
    return 0;
}

int ink2_dspark_gpu_context(Ink2DsparkGpu *s) {
    uint32_t t = s->g->visit_rows, from = s->g->pos - t;
    size_t H = s->d->c.hidden;
    s->ms = 0;
    if (!t) return 0;
    if (from != s->pos) { s->first = s->pos = from; s->waiting = 0; }
    if (s->waiting + t > SPARK_PENDING && s->waiting && update(s, 0)) return -1;
    if (t > SPARK_PENDING) {
        s->pos += t;
        return update(s, t);
    }
    const float *states = s->g->visits.contents;
    float *out = s->pending.contents;
    for (size_t j = 0; j < INK2_GPU_VISITS; j++)
        memcpy(out + (j * SPARK_PENDING + s->waiting) * H, states + j * TH(s->g), t * H * sizeof *out);
    s->waiting += t;
    s->pos += t;
    return 0;
}

/* x += the attention of layer i, then its MLP, for the block at position p */
static void spark_layer(Ink2DsparkGpu *s, Enc *e, uint32_t i, Buf turn) {
    const Ink2DsparkConfig *c = &s->d->c;
    SparkLayer *y = &s->layer[i];
    uint32_t B = c->block, H = c->hidden, KV = c->kv_heads * c->head_dim, p = s->pos;
    Buf x = region(s, s->x), n = region(s, s->n), kc = {s->kv, y->kc * sizeof(float)}, vc = {s->kv, y->vc * sizeof(float)};
    rms(e, x, y->in_norm, n, B, H, H, H, c->eps);
    parallel_begin(e);
    product(s, e, &y->q, B, n, region(s, s->q));
    product(s, e, &y->k, B, n, region(s, s->k));
    product(s, e, &y->v, B, n, region(s, s->v));
    parallel_end(e);
    parallel_begin(e);
    heads(e, c->heads, c->head_dim, B, region(s, s->q), y->q_norm, turn, region(s, s->qn), 0, B, c->eps);
    heads(e, c->kv_heads, c->head_dim, B, region(s, s->k), y->k_norm, turn, kc, p, y->cap, c->eps);
    ring_rows(e, KV, B, region(s, s->v), vc, p, y->cap);
    parallel_end(e);
    uint32_t lo = c->local[i] && p - s->first > c->window ? p - c->window : s->first;
    struct { uint32_t heads, kv_heads, d, rows, lo, hi, cap, splits; } a = {
        c->heads, c->kv_heads, c->head_dim, B, lo, p + B, y->cap, (p + B - lo + SPARK_KEYS - 1) / SPARK_KEYS};
    go(e, "ink2_spark_attend", MTLSizeMake(c->heads, a.splits, 1), 128, 4, (Buf[]){region(s, s->qn), kc, vc, {s->part, 0}}, &a, sizeof a);
    go(e, "ink2_spark_merge", MTLSizeMake(c->heads, B, 1), 32, 2, (Buf[]){{s->part, 0}, region(s, s->att)}, &a, sizeof a);
    product(s, e, &y->o, B, region(s, s->att), region(s, s->o));
    elems(e, "ink2_add", (size_t)B * H, 3, (Buf[]){x, region(s, s->o), x}, 0);
    rms(e, x, y->post_norm, n, B, H, H, H, c->eps);
    parallel_begin(e);
    product(s, e, &y->gate, B, n, region(s, s->gate));
    product(s, e, &y->up, B, n, region(s, s->up));
    parallel_end(e);
    elems(e, "ink2_spark_gated", (size_t)B * c->ffn, 2, (Buf[]){region(s, s->gate), region(s, s->up)}, 0);
    product(s, e, &y->down, B, region(s, s->gate), region(s, s->o));
    elems(e, "ink2_add", (size_t)B * H, 3, (Buf[]){x, region(s, s->o), x}, 0);
}

int ink2_dspark_gpu_draft(Ink2DsparkGpu *s, int32_t anchor, uint32_t count, int32_t *drafts, float *probs) {
    Ink2Gpu *g = s->g;
    const Ink2DsparkConfig *c = &s->d->c;
    uint32_t B = c->block, H = c->hidden, R = c->rank, V = g->m->c.vocab_unpadded;
    if (!count || count >= B || s->pos == s->first || s->pos != g->pos || anchor < 0 || (uint32_t)anchor >= c->vocab) return -1;
    @autoreleasepool {
        int32_t *tokens = s->tokens.contents;
        tokens[0] = anchor;
        memset((float *)s->work.contents + s->state, 0, R * sizeof(float));
        Enc e = enc_open(g, B, 0);
        add_waiting(s, &e);
        Buf turn = turns(s, 1, s->pos, B), tok = {s->tokens, 0};
        struct { uint32_t n; float value; } row = {H, 0};
        parallel_begin(&e);
        grid(&e, "ink2_embed_t", H, 1, 3, (Buf[]){W(g, "token_embd.weight"), tok, region(s, s->n)}, &row, sizeof row);
        grid(&e, "ink2_spark_fill", H, B - 1, 2, (Buf[]){s->mask, region(s, s->x + H)}, &row, sizeof row);
        parallel_end(&e);
        rms(&e, region(s, s->n), W(g, "token_embd_norm.weight"), region(s, s->x), 1, H, H, H, g->m->c.eps);
        for (uint32_t i = 0; i < c->layers; i++) spark_layer(s, &e, i, turn);
        rms(&e, region(s, s->x + H), s->norm, region(s, s->rows), count, H, H, H, c->eps);
        e.t = count; e.exact = 1;                /* the decode kernels: the packed unembedding, read once for all rows */
        lin(&e, W(g, "output.weight"), &g->m->output, region(s, s->rows), region(s, s->base));
        for (uint32_t j = 0; j < count; j++) {
            struct { uint32_t rank, hidden, j; } a = {R, H, j};
            struct { uint32_t rows, cols, type; } ma = {3 * R, 2 * R + 2 * H, 30};
            struct { uint32_t n, rank, j; float cap; } pa = {V, R, j, g->m->c.logit_softcap};
            grid(&e, "ink2_spark_concat", 2 * R + 2 * H, 1, 6, (Buf[]){region(s, s->state), s->markov_embed, tok,
                 region(s, s->rows), region(s, s->mixed), region(s, s->concat)}, &a, sizeof a);
            go(&e, "ink2_matvec8", MTLSizeMake((ma.rows + 3) / 4, 1, 1), 128, 3,
               (Buf[]){s->rnn, region(s, s->concat), region(s, s->z)}, &ma, sizeof ma);
            grid(&e, "ink2_spark_state", R, 1, 4, (Buf[]){region(s, s->z), s->rnn_bias, region(s, s->state), region(s, s->latent)}, &a, sizeof a);
            go(&e, "ink2_spark_pick", MTLSizeMake((V + 1023) / 1024, 1, 1), 128, 5,
               (Buf[]){region(s, s->base), {s->low, 0}, {s->bias, 0}, region(s, s->latent), {s->best, 0}}, &pa, sizeof pa);
            grid(&e, "ink2_spark_choose", 1, 1, 3, (Buf[]){{s->best, 0}, tok, {s->probs, 0}}, &pa, sizeof pa);
        }
        if (run(s, &e)) { ink2_dspark_gpu_reset(s); return -1; }
        s->waiting = 0;
        memcpy(drafts, tokens + 1, count * sizeof *drafts);
        memcpy(probs, s->probs.contents, count * sizeof *probs);
    }
    return 0;
}

/* U A as half [vocab, rank] and U a: what a draft's bias needs, made once. */
static int low_rank(Ink2DsparkGpu *s) {
    Ink2Gpu *g = s->g;
    const Ink2DsparkConfig *c = &s->d->c;
    uint32_t H = c->hidden, R = c->rank, V = g->m->c.vocab_unpadded;
    @autoreleasepool {
        id<MTLBuffer> x = [g->dev newBufferWithLength:(size_t)(R + 1) * H * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [g->dev newBufferWithLength:(size_t)R * V * sizeof(float) options:MTLResourceStorageModePrivate];
        if (!x || !y) return -1;
        Buf A_ = weight(s, "markov_head.hidden_out.weight"), a = weight(s, "markov_head.hidden_out.bias");
        const uint16_t *aw = (const uint16_t *)(const void *)((const char *)A_.b.contents + A_.off);
        const uint16_t *ab = (const uint16_t *)(const void *)((const char *)a.b.contents + a.off);
        float *rows = x.contents;                /* the columns of A, then a */
        for (size_t h = 0; h < H; h++) {
            for (size_t r = 0; r < R; r++) rows[r * H + h] = ink2_bf16(aw[h * R + r]);
            rows[(size_t)R * H + h] = ink2_bf16(ab[h]);
        }
        Enc e = enc_open(g, R, 0);
        struct { uint32_t rank, n; } ta = {R, V};
        parallel_begin(&e);
        mul(&e, W(g, "output.weight"), V, H, R, (Buf){x, 0}, (Buf){y, 0});
        mul(&e, W(g, "output.weight"), V, H, 1, (Buf){x, (size_t)R * H * sizeof(float)}, (Buf){s->bias, 0});
        parallel_end(&e);
        grid(&e, "ink2_spark_transpose", R, V, 2, (Buf[]){{y, 0}, {s->low, 0}}, &ta, sizeof ta);
        return run(s, &e);
    }
}

enum { SPARK_MATS = 7 };                         /* of each layer, for the block */
static void layer_mats(SparkLayer *y, SparkMat *out[SPARK_MATS]) {
    SparkMat *all[SPARK_MATS] = {&y->q, &y->k, &y->v, &y->o, &y->gate, &y->up, &y->down};
    memcpy(out, all, sizeof all);
}

/* Packs the block's matrices. With no memory for it they stay as they are. */
static size_t packed_size(const Ink2Mat *w) { return pad16(ink2_pack_head_bytes(w)) + pad16(ink2_pack_data_bytes(w)); }
static void pack_matrices(Ink2DsparkGpu *s, size_t bytes) {
    s->packed = bytes ? [s->g->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared] : nil;
    if (!s->packed) return;
    size_t at = 0;
    for (uint32_t i = 0; i < s->d->c.layers; i++) {
        SparkMat *mats[SPARK_MATS];
        layer_mats(&s->layer[i], mats);
        for (int j = 0; j < SPARK_MATS; j++) {
            Ink2Mat w = {(const char *)mats[j]->w.b.contents + mats[j]->w.off, 30, mats[j]->rows, mats[j]->cols};
            if (!ink2_pack_fits(&w)) continue;
            mats[j]->pack = (Packed){at, at + pad16(ink2_pack_head_bytes(&w))};
            char *base = s->packed.contents;
            ink2_pack(&w, (uint8_t *)base + mats[j]->pack.head, (uint32_t *)(void *)(base + mats[j]->pack.data));
            mats[j]->packed = true;
            at += packed_size(&w);
        }
    }
}

static void find_weights(Ink2DsparkGpu *s) {
    const Ink2DsparkConfig *c = &s->d->c;
    uint32_t H = c->hidden, A_ = c->heads * c->head_dim, KV = c->kv_heads * c->head_dim;
    for (uint32_t i = 0; i < s->d->c.layers; i++) {
        SparkLayer *y = &s->layer[i];
        y->dflare_norm = weight(s, "layers.%u.dflare_norm.weight", i);
        y->in_norm = weight(s, "layers.%u.input_layernorm.weight", i);
        y->post_norm = weight(s, "layers.%u.post_attention_layernorm.weight", i);
        y->q_norm = weight(s, "layers.%u.self_attn.q_norm.weight", i);
        y->k_norm = weight(s, "layers.%u.self_attn.k_norm.weight", i);
        y->k_norm_ctx = weight(s, "layers.%u.self_attn.k_norm_ctx.weight", i);
        y->q = (SparkMat){.w = weight(s, "layers.%u.self_attn.q_proj.weight", i), .rows = A_, .cols = H};
        y->k = (SparkMat){.w = weight(s, "layers.%u.self_attn.k_proj.weight", i), .rows = KV, .cols = H};
        y->v = (SparkMat){.w = weight(s, "layers.%u.self_attn.v_proj.weight", i), .rows = KV, .cols = H};
        y->k_ctx = weight(s, "layers.%u.self_attn.k_proj_ctx.weight", i);
        y->v_ctx = weight(s, "layers.%u.self_attn.v_proj_ctx.weight", i);
        y->o = (SparkMat){.w = weight(s, "layers.%u.self_attn.o_proj.weight", i), .rows = H, .cols = A_};
        y->gate = (SparkMat){.w = weight(s, "layers.%u.mlp.gate_proj.weight", i), .rows = c->ffn, .cols = H};
        y->up = (SparkMat){.w = weight(s, "layers.%u.mlp.up_proj.weight", i), .rows = c->ffn, .cols = H};
        y->down = (SparkMat){.w = weight(s, "layers.%u.mlp.down_proj.weight", i), .rows = H, .cols = c->ffn};
    }
    s->mask = weight(s, "mask_embed");
    s->norm = weight(s, "norm.weight");
    s->markov_norm = weight(s, "markov_head.dflare_norm.weight");
    s->markov_embed = weight(s, "markov_head.markov_w1.weight");
    s->rnn = weight(s, "markov_head.rnn_proj.weight");
    s->rnn_bias = weight(s, "markov_head.rnn_proj.bias");
    Buf fuse = weight(s, "fuse_weight");
    const uint16_t *f = (const uint16_t *)(const void *)((const char *)fuse.b.contents + fuse.off);
    for (size_t r = 0; r < INK2_DSPARK_VISITS; r++) {
        double total = 0, e[INK2_DSPARK_VISITS];
        for (size_t j = 0; j < INK2_DSPARK_VISITS; j++) total += e[j] = exp((double)ink2_bf16(f[r * INK2_DSPARK_VISITS + j]));
        for (size_t j = 0; j < INK2_DSPARK_VISITS; j++) s->alpha[r][j] = (float)(e[j] / total);
    }
}

int ink2_dspark_gpu_open(Ink2DsparkGpu **out, Ink2Gpu *g, const Ink2Dspark *d, char *err, size_t errcap) {
    const Ink2DsparkConfig *c = &d->c;
    *out = NULL;
    if (c->head_dim > 128 || c->head_dim % 4 || c->rank % 4 || c->block > INK2_ROWS || c->block > g->t_max)
        return failed(err, errcap, "head size, rank or block not supported by its kernels");
    @autoreleasepool {
        Ink2DsparkGpu *s = calloc(1, sizeof *s);
        if (!s) return failed(err, errcap, "out of memory");
        s->g = g;
        s->d = d;
        uint32_t T = g->t_max, B = c->block, H = c->hidden, A_ = c->heads * c->head_dim, KV = c->kv_heads * c->head_dim;
        uint32_t V = g->m->c.vocab_unpadded, R = c->rank;
        size_t kv = 0, at = 0, rows = max_u(max_u(T, B), SPARK_PENDING);
        s->rows_max = rows;
        for (uint32_t i = 0; i < c->layers; i++) {
            SparkLayer *y = &s->layer[i];
            y->cap = g->n_ctx + B;               /* the block's keys follow the context's */
            /* a local layer: the window, one update (its rows must not meet in the ring) and the block */
            if (c->local[i] && c->window + rows + B < y->cap) y->cap = c->window + (uint32_t)rows + B;
            y->kc = kv; kv += (size_t)y->cap * KV;
            y->vc = kv; kv += (size_t)y->cap * KV;
        }
#define TAKE(f, n) do { s->f = at; at += ((size_t)(n) + 63) / 64 * 64; } while (0)
        TAKE(x, rows * H); TAKE(n, rows * H); TAKE(k, rows * KV); TAKE(v, rows * KV);
        TAKE(q, (size_t)B * A_); TAKE(qn, (size_t)B * A_); TAKE(att, (size_t)B * A_); TAKE(o, (size_t)B * H);
        TAKE(gate, (size_t)B * c->ffn); TAKE(up, (size_t)B * c->ffn); TAKE(rows, (size_t)B * H); TAKE(mixed, H);
        TAKE(state, R); TAKE(latent, R); TAKE(concat, 2 * R + 2 * H); TAKE(z, 3 * R); TAKE(base, (size_t)(B - 1) * V);
#undef TAKE
        size_t splits = (g->n_ctx + B + SPARK_KEYS - 1) / SPARK_KEYS;
        size_t part = (size_t)c->heads * splits * B * (c->head_dim + 2);
        size_t turn = (size_t)SPARK_TURNS * rows * c->head_dim, low = (size_t)V * R * 2;
        size_t visits = g->visits ? 0 : INK2_GPU_VISITS * TH(g) * sizeof(float);
        /* as ink2_gpu_open: past the GPU budget the Mac swaps or freezes. The temporary U A is the largest
         * extra, R * V floats */
        double need = (double)g->dev.currentAllocatedSize + (double)d->g.file_size + (double)(kv + at + part + turn + V) * sizeof(float) +
                      (double)low + (double)visits + (double)R * V * sizeof(float) +
                      (double)((size_t)INK2_GPU_VISITS * SPARK_PENDING * H * sizeof(float));
        if (need > (double)g->dev.recommendedMaxWorkingSetSize) { free(s); return failed(err, errcap, "not enough GPU memory"); }
        s->store = gpu_weights_open((__bridge void *)g->dev, &d->g, 0);
        find_weights(s);
        size_t packed = 0;
        for (uint32_t i = 0; i < c->layers; i++) {
            SparkMat *mats[SPARK_MATS];
            layer_mats(&s->layer[i], mats);
            for (int j = 0; j < SPARK_MATS; j++) {
                Ink2Mat w = {(const char *)mats[j]->w.b.contents + mats[j]->w.off, 30, mats[j]->rows, mats[j]->cols};
                if (ink2_pack_fits(&w)) packed += packed_size(&w);
            }
        }
        if (need + (double)packed <= (double)g->dev.recommendedMaxWorkingSetSize && !getenv("PICOFORGE_INK2_NO_PACK"))
            pack_matrices(s, packed);
        s->kv = [g->dev newBufferWithLength:kv * sizeof(float) options:MTLResourceStorageModePrivate];
        s->pending = [g->dev newBufferWithLength:(size_t)INK2_GPU_VISITS * SPARK_PENDING * H * sizeof(float) options:MTLResourceStorageModeShared];
        s->work = [g->dev newBufferWithLength:at * sizeof(float) options:MTLResourceStorageModeShared];
        s->part = [g->dev newBufferWithLength:part * sizeof(float) options:MTLResourceStorageModePrivate];
        s->turn = [g->dev newBufferWithLength:turn * sizeof(float) options:MTLResourceStorageModeShared];
        s->low = [g->dev newBufferWithLength:low options:MTLResourceStorageModePrivate];
        s->bias = [g->dev newBufferWithLength:(size_t)V * sizeof(float) options:MTLResourceStorageModePrivate];
        s->best = [g->dev newBufferWithLength:(size_t)(V + 1023) / 1024 * 16 options:MTLResourceStorageModePrivate];
        s->tokens = [g->dev newBufferWithLength:(size_t)B * sizeof(int32_t) options:MTLResourceStorageModeShared];
        s->probs = [g->dev newBufferWithLength:(size_t)B * sizeof(float) options:MTLResourceStorageModeShared];
        if (!s->pending || !s->kv || !s->work || !s->part || !s->turn || !s->low || !s->bias || !s->best || !s->tokens || !s->probs ||
            low_rank(s) || ink2_gpu_keep_visits(g, c->visits)) {
            ink2_dspark_gpu_close(s);
            return failed(err, errcap, "no memory for its buffers, or a GPU error");
        }
        *out = s;
    }
    return 0;
}

double ink2_dspark_gpu_ms(const Ink2DsparkGpu *s) { return s->ms; }

void ink2_dspark_gpu_close(Ink2DsparkGpu *s) {
    if (!s) return;
    for (uint32_t i = 0; i < INK2_DSPARK_LAYERS; i++) s->layer[i] = (SparkLayer){0};
    s->mask = s->norm = s->markov_norm = s->markov_embed = s->rnn = s->rnn_bias = (Buf){nil, 0};
    if (s->store) gpu_weights_close(s->store);
    s->pending = nil; s->packed = nil; s->kv = nil; s->work = nil; s->turn = nil; s->low = nil; s->bias = nil; s->part = nil; s->best = nil;
    s->tokens = nil; s->probs = nil;
    free(s);
}
