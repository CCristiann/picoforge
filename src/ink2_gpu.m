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
#import <Metal/Metal.h>
#include "ink2_gpu.h"
#include "ink2_pack.h"
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_STATES 64            /* ink2.metal INK2_MAX_STATES */

typedef struct { id<MTLBuffer> b; NSUInteger off; } Buf;
typedef struct { uint32_t type, rows, cols, k; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertArgs;
typedef struct { uint32_t type, n, k, experts, tile_rows; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertGemmArgs;

/* activation regions, in floats from the start of `act`; each holds T_max rows */
typedef struct {
    size_t h, qkv, resid, m_in, x, moe_out, tmp, cat, z, f, g, msgs;
    size_t blocks, pre_h, pre_blocks, prev_h, prev_blocks;
    size_t q, k, v, rel, sink, att, gate, dyn, dyn2, router, weights, act, ypair, logits, trace, part;
    size_t total;
} Regions;

typedef struct { size_t head, data; } Packed;     /* offsets in the packed buffer */

struct Ink2Gpu {
    const Ink2Model *m;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
    GpuWeightStore *store;
    id<MTLBuffer> act, kv, conv, log, ids, tokens, group, order, where;
    Regions r;
    size_t *k_off, *v_off, *conv_off[4];         /* per slot, in floats */
    uint32_t n_ctx, pos, t_max, max_blocks;
    uint32_t rows_from, rows_count;              /* the last ink2_gpu_rows, for ink2_gpu_keep (count 0: none) */
    /* the next decode token's command buffer, encoded on the CPU while the GPU runs the current
     * one (it reads its token id from `tokens` when it runs); valid only at position next_pos */
    id<MTLCommandBuffer> next;
    uint32_t next_pos;
    /* the decode copy of the dense matrices (ink2_pack.h); pack_at[i]: 1 + the entry of the Ink2Mat
     * at byte i * sizeof(void *) of the model, 0 if it is not packed */
    id<MTLBuffer> packed;
    Packed *pack;
    uint16_t *pack_at;
    /* keeps the buffers ready for the GPU while in use (start_keepalive) */
    id residency;                                /* id<MTLResidencySet>, or nil */
    dispatch_queue_t keep_queue;
    dispatch_source_t keep_timer;
    _Atomic uint64_t last_use;                   /* CLOCK_UPTIME_RAW, ns */
    /* host-side lookups, built once: weight name -> binding (open addressing, FNV-1a) and kernel
     * name -> pipeline (keyed by the literal's address). A linear strcmp over 733 tensors per
     * dispatch and an NSString per pipeline lookup cost ~2 ms of CPU per decoded token. */
    const GgufBinding **wtab;
    size_t wmask;
    const char *pnames[64];
    void *pstates[64];
    size_t npipes;
    /* PICOFORGE_INK2_PROFILE: GPU time per stage (kernel, and the weight of a dense product) */
    bool profile;
    const char *weight;                          /* the last W() name, for the stage's label */
    NSMutableDictionary<NSString *, NSMutableArray<id<MTLCommandBuffer>> *> *stages;
};

static size_t pad16(size_t n) { return (n + 15) / 16 * 16; }

static size_t mat_slot(const Ink2Gpu *g, const Ink2Mat *w) {
    return (size_t)((const char *)w - (const char *)g->m) / sizeof(void *);
}

/* Every dense matrix of the model, to `out` (room for 22 per layer and the output). */
static size_t dense_matrices(const Ink2Model *m, const Ink2Mat **out) {
    size_t n = 0;
    for (uint32_t i = 0; i < m->c.layers; i++) {
        const Ink2Layer *y = &m->layer[i];
        const Ink2Mat *one[] = {&y->q, &y->k, &y->v, &y->o, &y->gate, &y->rel, &y->sink, &y->router, &y->k_conv_proj, &y->v_conv_proj};
        for (size_t j = 0; j < sizeof one / sizeof *one; j++) out[n++] = one[j];
        for (int k = 0; k < INK2_CTRL_COUNT; k++) {
            out[n++] = &y->ctrl_down[k]; out[n++] = &y->ctrl_forget[k]; out[n++] = &y->ctrl_gain[k];
        }
    }
    out[n++] = &m->output;
    return n;
}

static size_t packed_bytes(const Ink2Model *m) {
    const Ink2Mat *mats[INK2_MAX_LAYERS * 22 + 1];
    size_t total = 0;
    for (size_t i = 0, n = dense_matrices(m, mats); i < n; i++)
        if (ink2_pack_fits(mats[i])) total += pad16(ink2_pack_head_bytes(mats[i])) + pad16(ink2_pack_data_bytes(mats[i]));
    return total;
}

/* Fills g->packed; on no memory decode keeps using the BF16 weights. */
static void pack_weights(Ink2Gpu *g, size_t bytes) {
    const Ink2Mat *mats[INK2_MAX_LAYERS * 22 + 1];
    size_t n = dense_matrices(g->m, mats), at = 0, count = 0;
    g->pack = calloc(n, sizeof *g->pack);
    g->pack_at = calloc(sizeof *g->m / sizeof(void *), sizeof *g->pack_at);
    id<MTLBuffer> packed = [g->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!g->pack || !g->pack_at || !packed) return;
    for (size_t i = 0; i < n; i++) {
        if (!ink2_pack_fits(mats[i])) continue;
        Packed p = {at, at + pad16(ink2_pack_head_bytes(mats[i]))};
        at = p.data + pad16(ink2_pack_data_bytes(mats[i]));
        char *base = packed.contents;
        ink2_pack(mats[i], (uint8_t *)base + p.head, (uint32_t *)(void *)(base + p.data));
        g->pack[count++] = p;
        g->pack_at[mat_slot(g, mats[i])] = (uint16_t)count;
    }
    g->packed = packed;
}

static uint64_t uptime_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static uint32_t max_u(uint32_t a, uint32_t b) { return a > b ? a : b; }
static uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

#define DSPLIT 256u              /* ink2.metal: keys per threadgroup of the decode attention */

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

/* A concurrent compute encoder: dispatches only wait on each other at barriers. fence() follows
 * every dispatch (the serial semantics) except inside a parallel group, which the code opens around
 * dispatches that read the same inputs and write disjoint outputs, and closes with one barrier. */
typedef struct {
    Ink2Gpu *g;
    id<MTLComputeCommandEncoder> enc;
    uint32_t t;
    int parallel;
    int exact;               /* t tokens with the decode kernels, the bits of one token at a time (ink2_gpu_rows) */
    id<MTLCommandBuffer> cb;
    NSString *label;
} Enc;
static int decoding(const Enc *e) { return e->t == 1 || e->exact; }

static Enc enc_open(Ink2Gpu *g, uint32_t t, int exact) {
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    return (Enc){g, [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent], t, 0, exact, cb, nil};
}
/* Profile: a stage (what runs between two barriers) is a command buffer of its own, so its GPU time
 * can be read. A whole run is slower this way; the stages' sum is close to a normal block's time. */
static void stage_end(Enc *e) {
    Ink2Gpu *g = e->g;
    [e->enc endEncoding];
    [e->cb commit];
    if (e->label) {
        if (!g->stages[e->label]) g->stages[e->label] = [NSMutableArray array];
        [g->stages[e->label] addObject:e->cb];
    }
    Enc next = enc_open(g, e->t, e->exact);
    e->enc = next.enc; e->cb = next.cb; e->label = nil;
}
static void fence(Enc *e) {
    if (e->parallel) return;
    if (e->g->profile) stage_end(e);
    else [e->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static void parallel_begin(Enc *e) { e->parallel = 1; }
static void parallel_end(Enc *e) { e->parallel = 0; fence(e); }
/* the dispatches of the t tokens of one operation: together, inside an open group or in their own */
static int tokens_begin(Enc *e) { int own = !e->parallel; e->parallel = 1; return own; }
static void tokens_end(Enc *e, int own) { if (own) parallel_end(e); }

static Buf A(Ink2Gpu *g, size_t region) { return (Buf){g->act, region * sizeof(float)}; }
static Buf at(Buf b, size_t floats) { return (Buf){b.b, b.off + floats * sizeof(float)}; }
static Buf Aplus(Ink2Gpu *g, size_t region, size_t floats) { return (Buf){g->act, (region + floats) * sizeof(float)}; }
static size_t TH(const Ink2Gpu *g) { return (size_t)g->t_max * g->m->c.hidden; }   /* a [T_max, H] region */

static uint64_t fnv(const char *s) {
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ull;
    return h;
}

static Buf W(Ink2Gpu *g, const char *fmt, ...) {
    char name[128];
    g->weight = fmt;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    for (size_t i = fnv(name) & g->wmask;; i = (i + 1) & g->wmask) {
        const GgufBinding *b = g->wtab[i];
        if (!b) { fprintf(stderr, "ink2 gpu: no weight %s\n", name); abort(); }
        if (!strcmp(b->tensor.name, name)) return (Buf){(__bridge id<MTLBuffer>)gpu_weights_buffer(g->store, b), b->offset};
    }
}

static id<MTLComputePipelineState> pipeline(Ink2Gpu *g, const char *kernel) {
    for (size_t i = 0; i < g->npipes; i++) if (g->pnames[i] == kernel) return (__bridge id<MTLComputePipelineState>)g->pstates[i];
    for (size_t i = 0; i < g->npipes; i++)
        if (!strcmp(g->pnames[i], kernel)) return (__bridge id<MTLComputePipelineState>)g->pstates[i];
    fprintf(stderr, "ink2 gpu: no pipeline %s\n", kernel);
    abort();
}

static void bind(Enc *e, const char *kernel, int nbuf, const Buf *bufs, const void *args, size_t len) {
    if (e->g->profile) {
        if (!e->label) e->label = [NSString stringWithFormat:@"%s %s", kernel, e->g->weight ? e->g->weight : ""];
        e->g->weight = NULL;
    }
    [e->enc setComputePipelineState:pipeline(e->g, kernel)];
    for (int i = 0; i < nbuf; i++) [e->enc setBuffer:bufs[i].b offset:bufs[i].off atIndex:(NSUInteger)i];
    if (args) [e->enc setBytes:args length:len atIndex:(NSUInteger)nbuf];
}
static void go(Enc *e, const char *kernel, MTLSize grid, NSUInteger tg, int nbuf, const Buf *bufs, const void *args, size_t len) {
    bind(e, kernel, nbuf, bufs, args, len);
    [e->enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    fence(e);
}

/* element-wise kernels: one thread per element */
static void elems(Enc *e, const char *kernel, size_t n, int nbuf, const Buf *bufs, float value) {
    struct { uint32_t n; float value; } a = {(uint32_t)n, value};
    go(e, kernel, MTLSizeMake((n + 255) / 256, 1, 1), 256, nbuf, bufs, &a, sizeof a);
}
static void copy(Enc *e, Buf src, Buf dst, size_t n) { elems(e, "ink2_copy", n, 2, (Buf[]){src, dst}, 0); }

/* The rows of a dense prefill tile. The GPU computes the empty rows of a tile too, so a short block
 * takes smaller tiles, with the same bits (bench/ink2/l6_prefill_20261130); the experts' tiles mix
 * sizes (ink2.metal tile_split). `env` overrides the default (A/B; also used for other numbers). */
static uint32_t tile_rows(const char *env, uint32_t rows) {
    const char *v = getenv(env);
    return v ? (uint32_t)atoi(v) : rows;
}

/* Y[t] = W X[t] for the block's T rows: matvec when decoding, a Neural Accelerator GEMM for a prefill
 * block. Packed weights are read once for all the tokens; the other matrices (small) once for each. */
static void lin(Enc *e, Buf w, const Ink2Mat *shape, Buf x, Buf y) {
    if (decoding(e)) {
        static const char *const packed_kernel[INK2_ROWS] = {"ink2_matvec12", "ink2_matvec12_2", "ink2_matvec12_3",
            "ink2_matvec12_4", "ink2_matvec12_5", "ink2_matvec12_6", "ink2_matvec12_7", "ink2_matvec12_8"};
        struct { uint32_t rows, cols, type; } a = {shape->rows, shape->cols, shape->type};
        uint16_t entry = e->g->packed ? e->g->pack_at[mat_slot(e->g, shape)] : 0;
        if (entry) {
            Packed p = e->g->pack[entry - 1];
            go(e, packed_kernel[e->t - 1], MTLSizeMake((shape->rows + 3) / 4, 1, 1), 128, 5,
               (Buf[]){{e->g->packed, p.head}, {e->g->packed, p.data}, w, x, y}, &a, sizeof a);
            return;
        }
        int own = tokens_begin(e);
        for (size_t t = 0; t < e->t; t++) {
            Buf bufs[3] = {w, at(x, t * shape->cols), at(y, t * shape->rows)};
            if (getenv("PICOFORGE_INK2_MATVEC1"))     /* one row per threadgroup, scalar loads (A/B) */
                go(e, "ink2_matvec", MTLSizeMake(shape->rows, 1, 1), 32, 3, bufs, &a, sizeof a);
            else
                go(e, "ink2_matvec8", MTLSizeMake((shape->rows + 3) / 4, 1, 1), 128, 3, bufs, &a, sizeof a);
        }
        tokens_end(e, own);
    } else {
        struct { uint32_t t, n, k, wtype, x_stride, y_stride; } a = {e->t, shape->rows, shape->cols, shape->type, shape->cols, shape->rows};
        if (getenv("PICOFORGE_INK2_GEMM32"))      /* the 32-token tile (A/B) */
            go(e, "ink2_gemm", MTLSizeMake((shape->rows + 63) / 64, (e->t + 31) / 32, 1), 128, 3, (Buf[]){w, x, y}, &a, sizeof a);
        else {
            uint32_t m = tile_rows("PICOFORGE_INK2_DENSE_TILE", e->t <= 512 ? 16 : 64);
            /* K a multiple of 32: x and y in place; PICOFORGE_INK2_STAGED: always staged (A/B) */
            int direct = shape->cols % 32 == 0 && !getenv("PICOFORGE_INK2_STAGED");
            const char *kernel = direct ? (m == 16 ? "ink2_gemm16d" : "ink2_gemm64d") : m == 16 ? "ink2_gemm16" : "ink2_gemm64";
            go(e, kernel, MTLSizeMake((shape->rows + 63) / 64, (e->t + m - 1) / m, 1), 128, 3,
               (Buf[]){w, x, y}, &a, sizeof a);
        }
    }
}

/* y = rms(x) (* w) for `rows` rows; w.b nil = unweighted */
static void rms(Enc *e, Buf x, Buf w, Buf y, uint32_t rows, uint32_t n, uint32_t x_stride, uint32_t y_stride, float eps) {
    struct { uint32_t n, wtype, rows, x_stride, y_stride; float eps; } a = {n, w.b ? 30u : 0u, rows, x_stride, y_stride, eps};
    NSUInteger tg = n < 256 ? (n + 31) / 32 * 32 : 256;
    /* decode: 512 threads (short-prompt decode, alternating: 32 -> 22.0, 256 -> 32.9, 512 -> 33.7,
     * 1024 -> 32.4 tok/s); PICOFORGE_INK2_SMALL_TG overrides it for A/B */
    const char *wd = getenv("PICOFORGE_INK2_SMALL_TG");
    if (decoding(e)) tg = wd ? (NSUInteger)atoi(wd) : 512;
    go(e, "ink2_rms_t", MTLSizeMake(rows, 1, 1), tg, 3, (Buf[]){x, w.b ? w : x, y}, &a, sizeof a);
}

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
    const char *wd = getenv("PICOFORGE_INK2_SMALL_TG");             /* decode 512, as ink2_rms_t */
    NSUInteger tg = decoding(e) ? (wd ? (NSUInteger)atoi(wd) : 512) : 256;
    int fast = decoding(e) && !getenv("PICOFORGE_INK2_DEPTH_SERIAL");   /* A/B */
    go(e, fast ? "ink2_depth1" : "ink2_depth_t", MTLSizeMake(nq, rows, 1), tg, 3, (Buf[]){queries, (Buf){e->g->act, 0}, out}, &a, sizeof a);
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
    if (!decoding(e) && hd <= 128 && c->rel_dim <= 16 && !getenv("PICOFORGE_INK2_SIMPLE_ATTN")) {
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
            uint32_t few = max_u((uint32_t)fit, min_u(step, tile_rows("PICOFORGE_INK2_SCORES_MIN", 128)));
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
    } else if (decoding(e) && hd <= 128 && hd % 4 == 0 && c->rel_dim <= 16 && !getenv("PICOFORGE_INK2_SIMPLE_ATTN")) {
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
            bind(e, "ink2_attend_split", 6, (Buf[]){at(ab[0], (size_t)t * heads * hd), kc, vc, at(ab[3], (size_t)t * heads * c->rel_dim),
                 ab[4], Aplus(g, r->part, t * part)}, &da[t], sizeof da[t]);
            [e->enc dispatchThreadgroups:MTLSizeMake(heads, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        parallel_end(e);
        parallel_begin(e);
        for (uint32_t t = 0; t < e->t; t++)
            go(e, "ink2_attend_merge", MTLSizeMake(heads, 1, 1), 32, 4,
               (Buf[]){Aplus(g, r->part, t * part), at(ab[5], (size_t)t * heads), at(ab[6], (size_t)t * heads * hd),
                       Aplus(g, r->gate, (size_t)t * heads * hd)}, &da[t], sizeof da[t]);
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
    if (getenv("PICOFORGE_INK2_SERIAL_ROUTER"))  /* one thread per token (A/B): 13.4 ms of a 45 ms decode token */
        go(e, "ink2_router_batch", MTLSizeMake((e->t + 63) / 64, 1, 1), 64, 4, (Buf[]){A(g, r->router), bias, ids, A(g, r->weights)}, &ra, sizeof ra);
    else
        go(e, "ink2_router_par", MTLSizeMake(e->t, 1, 1), 128, 4, (Buf[]){A(g, r->router), bias, ids, A(g, r->weights)}, &ra, sizeof ra);
    if (decoding(e)) {                                         /* each token's k experts */
        /* lanes on 16-value sub-blocks (NVFP4) / 8-value groups (MXFP8); PICOFORGE_INK2_EXPERT_BLOCKS: whole blocks (A/B) */
        int whole = getenv("PICOFORGE_INK2_EXPERT_BLOCKS") != NULL;
        int single = getenv("PICOFORGE_INK2_EXPERT_ROW") != NULL;   /* one row per threadgroup (A/B) */
        ExpertArgs ga = {y->gate_up.type, 2 * F, H, K, gbytes, c->gate_softcap, c->up_softcap};
        ExpertArgs da = {y->down.type, H, F, K, dbytes, c->gate_softcap, c->up_softcap};
        parallel_begin(e);
        for (size_t t = 0; t < e->t; t++) {
            Buf bufs[5] = {gw, gf, at(ids, t * K), Aplus(g, r->x, t * H), Aplus(g, r->act, t * K * F)};
            if (whole || single)
                go(e, whole ? "ink2_expert_gate_up" : "ink2_expert_gate_up16", MTLSizeMake(F, K, 1), 32, 5, bufs, &ga, sizeof ga);
            else    /* gate and up rows in one pass, 4 rows per threadgroup */
                go(e, "ink2_expert_gate_up_pair", MTLSizeMake((F + 3) / 4, K, 1), 128, 5, bufs, &ga, sizeof ga);
        }
        parallel_end(e);
        parallel_begin(e);
        for (size_t t = 0; t < e->t; t++) {
            Buf bufs[6] = {dw, df, at(ids, t * K), Aplus(g, r->act, t * K * F), Aplus(g, r->weights, t * K), Aplus(g, r->moe_out, t * H)};
            if (whole || single)
                go(e, whole ? "ink2_expert_down" : "ink2_expert_down16", MTLSizeMake(H, 1, 1), 32, 6, bufs, &da, sizeof da);
            else
                go(e, "ink2_expert_down4", MTLSizeMake((H + 3) / 4, 1, 1), 128, 6, bufs, &da, sizeof da);
        }
        parallel_end(e);
        return;
    }
    /* prefill: pairs grouped by expert, their inputs gathered in group order (through ypair), grouped
     * GEMMs, then each token's k experts in slot order */
    uint32_t pairs = e->t * K, fixed = tile_rows("PICOFORGE_INK2_EXPERT_TILE", 0);   /* 64, 32, 16 or 8: one tile size (A/B) */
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
static void print_profile(Ink2Gpu *g, uint32_t T) {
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
        if (logits && !trace && !exact && g->pos < g->n_ctx && !g->profile && !getenv("PICOFORGE_INK2_NO_PREENCODE")) {
            g->next = encode_block(g, 1, false, false);
            g->next_pos = g->pos;
        }
        [cb waitUntilCompleted];
        if (g->profile) print_profile(g, T);
        if (getenv("PICOFORGE_INK2_TIMING"))      /* where a block's time goes: CPU encoding, GPU work */
            fprintf(stderr, "ink2 timing: T %u, encode %.2f ms%s, GPU %.2f ms, wall %.2f ms\n", T, (encoded - began) * 1e3,
                    reused ? " (pre-encoded)" : "", (cb.GPUEndTime - cb.GPUStartTime) * 1e3, (CFAbsoluteTimeGetCurrent() - began) * 1e3);
        if (cb.error) {
            fprintf(stderr, "ink2 gpu: %s\n", cb.error.localizedDescription.UTF8String);
            g->next = nil;
            g->pos = pos0;
            return -1;
        }
        const float *base = g->act.contents;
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
    g->rows_count = 0;
    return 0;
}

int ink2_gpu_token(Ink2Gpu *g, int32_t token, float *logits, float *trace) {
    return ink2_gpu_forward(g, &token, 1, logits, trace, NULL, NULL);
}

/* ------------------------------------------------------------------ setup */

static const char *const KERNELS[] = {
    "ink2_matvec", "ink2_expert_gate_up", "ink2_expert_down", "ink2_copy", "ink2_add", "ink2_mul_sigmoid", "ink2_softcap",
    "ink2_gate_mix", "ink2_gemm", "ink2_router_batch", "ink2_group", "ink2_expert_combine", "ink2_rms_t", "ink2_head_clip_t",
    "ink2_kv_post", "ink2_depth_t", "ink2_conv_t", "ink2_conv_log", "ink2_attend_t", "ink2_embed_t", "ink2_attend_mm", "ink2_gemm64",
    "ink2_attend_split", "ink2_attend_merge", "ink2_matvec8", "ink2_router_par", "ink2_expert_gate_up16", "ink2_expert_down16",
    "ink2_expert_gate_up_pair", "ink2_expert_down4", "ink2_depth1", "ink2_gemm16", "ink2_gemm64d", "ink2_gemm16d", "ink2_gather",
    "ink2_gate_up_direct64", "ink2_gate_up_direct32", "ink2_gate_up_direct16", "ink2_gate_up_direct8",
    "ink2_down_direct64", "ink2_down_direct32", "ink2_down_direct16", "ink2_down_direct8", "ink2_matvec12",
    "ink2_matvec12_2", "ink2_matvec12_3", "ink2_matvec12_4", "ink2_matvec12_5", "ink2_matvec12_6", "ink2_matvec12_7", "ink2_matvec12_8"};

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

int ink2_gpu_open(Ink2Gpu **out, const Ink2Model *m, const char *metallib, uint32_t n_ctx, char *err, size_t cap) {
    @autoreleasepool {
        *out = NULL;
        Ink2Gpu *g = calloc(1, sizeof *g);
        if (!g) return fail(err, cap, "ink2 gpu: out of memory");
        g->profile = getenv("PICOFORGE_INK2_PROFILE") != NULL;
        g->stages = [NSMutableDictionary dictionary];
        const Ink2Config *c = &m->c;
        g->m = m;
        g->n_ctx = n_ctx;
        /* prefill block size: 3668-token prompt, AC (2026-11-29): 256 -> 202 tok/s, 512 -> 246,
         * 1024 -> 285, 2048 -> 306 (more rows per expert tile); ~1 GB of activations and ~1 GB of
         * sliding rings at 2048 */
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
    g->rows_count = 0;
    g->next = nil;
    memset(g->conv.contents, 0, g->conv.length);
}

uint32_t ink2_gpu_position(const Ink2Gpu *g) { return g->pos; }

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
    g->act = nil; g->kv = nil; g->conv = nil; g->log = nil; g->ids = nil; g->tokens = nil; g->group = nil; g->order = nil; g->where = nil;
    g->packed = nil;
    g->stages = nil; g->pipes = nil; g->queue = nil; g->dev = nil; g->next = nil;
    free(g);
}
