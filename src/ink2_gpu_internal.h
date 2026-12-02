/* Inside the Inkling 2 Metal engine: its state and the helpers that encode GPU work, shared by
 * ink2_gpu.m and ink2_dspark_gpu.m. Nothing else includes this. */
#ifndef PICOFORGE_INK2_GPU_INTERNAL_H
#define PICOFORGE_INK2_GPU_INTERNAL_H
#import <Metal/Metal.h>
#include "ink2_gpu.h"
#include "ink2_f8.h"
#include "ink2_pack.h"
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { id<MTLBuffer> b; NSUInteger off; } Buf;

/* activation regions, in floats from the start of `act`; each holds T_max rows */
typedef struct {
    size_t h, qkv, resid, m_in, x, moe_out, tmp, cat, z, f, g, msgs;
    size_t blocks, pre_h, pre_blocks, prev_h, prev_blocks;
    size_t q, k, v, rel, sink, att, gate, dyn, dyn2, router, weights, act, ypair, logits, trace, part;
    size_t total;
} Regions;

typedef struct { size_t head, data; bool f8; } Packed;   /* offsets in the packed buffer; f8: ink2_f8.h codes */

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
    /* for the drafter (nil: off): of every token of the last block, the states at `visit`, [4][T_max, H] */
    id<MTLBuffer> visits;
    uint32_t visit[INK2_GPU_VISITS], visit_rows;     /* visit_rows: the last block's tokens */
    /* the next decode token's command buffer, encoded on the CPU while the GPU runs the current
     * one (it reads its token id from `tokens` when it runs); valid only at position next_pos */
    id<MTLCommandBuffer> next;
    uint32_t next_pos;
    /* the decode copy of the dense matrices (ink2_pack.h); pack_at[i]: 1 + the entry of the Ink2Mat
     * at byte i * sizeof(void *) of the model, 0 if it is not packed */
    id<MTLBuffer> packed;
    Packed *pack;
    uint16_t *pack_at;
    id<MTLBuffer> rounded;                       /* the model's rounded matrices (Ink2Model.rounded), not copied */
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
    const char *pnames[96];
    void *pstates[96];
    size_t npipes;
    /* environment, read once at open (a lookup per dispatch cost CPU time for every token): tests and
     * diagnostics. 0: the engine's own choice. PROFILE: GPU time per stage (kernel, and the weight
     * of a dense product) */
    uint32_t dense_tile, expert_tile, scores_min;    /* PICOFORGE_INK2_DENSE_TILE, _EXPERT_TILE, _SCORES_MIN */
    bool timing, no_preencode, no_shared_keys;       /* _TIMING, _NO_PREENCODE, _NO_SHARED_KEYS */
    bool no_wide_merge;                              /* _NARROW_MERGE */
    bool profile;
    const char *weight;                          /* the last W() name, for the stage's label */
    NSMutableDictionary<NSString *, NSMutableArray<id<MTLCommandBuffer>> *> *stages;
};

static inline size_t pad16(size_t n) { return (n + 15) / 16 * 16; }

static inline size_t mat_slot(const Ink2Gpu *g, const Ink2Mat *w) {
    return (size_t)((const char *)w - (const char *)g->m) / sizeof(void *);
}

static inline int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

void ink2_gpu_print_profile(Ink2Gpu *g, uint32_t T);      /* ink2_gpu.m: after a profiled run, waited for */

static inline uint32_t max_u(uint32_t a, uint32_t b) { return a > b ? a : b; }
static inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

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
static inline int decoding(const Enc *e) { return e->t == 1 || e->exact; }

static inline Enc enc_open(Ink2Gpu *g, uint32_t t, int exact) {
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    return (Enc){g, [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent], t, 0, exact, cb, nil};
}
/* Profile: a stage (what runs between two barriers) is a command buffer of its own, so its GPU time
 * can be read. A whole run is slower this way; the stages' sum is close to a normal block's time. */
static inline void stage_end(Enc *e) {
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
static inline void fence(Enc *e) {
    if (e->parallel) return;
    if (e->g->profile) stage_end(e);
    else [e->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static inline void parallel_begin(Enc *e) { e->parallel = 1; }
static inline void parallel_end(Enc *e) { e->parallel = 0; fence(e); }
/* the dispatches of the t tokens of one operation: together, inside an open group or in their own */
static inline int tokens_begin(Enc *e) { int own = !e->parallel; e->parallel = 1; return own; }
static inline void tokens_end(Enc *e, int own) { if (own) parallel_end(e); }

static inline Buf A(Ink2Gpu *g, size_t region) { return (Buf){g->act, region * sizeof(float)}; }
static inline Buf at(Buf b, size_t floats) { return (Buf){b.b, b.off + floats * sizeof(float)}; }
static inline Buf Aplus(Ink2Gpu *g, size_t region, size_t floats) { return (Buf){g->act, (region + floats) * sizeof(float)}; }
static inline size_t TH(const Ink2Gpu *g) { return (size_t)g->t_max * g->m->c.hidden; }   /* a [T_max, H] region */

static inline uint64_t fnv(const char *s) {
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ull;
    return h;
}

static inline Buf W(Ink2Gpu *g, const char *fmt, ...) {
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

static inline id<MTLComputePipelineState> pipeline(Ink2Gpu *g, const char *kernel) {
    for (size_t i = 0; i < g->npipes; i++) if (g->pnames[i] == kernel) return (__bridge id<MTLComputePipelineState>)g->pstates[i];
    for (size_t i = 0; i < g->npipes; i++)
        if (!strcmp(g->pnames[i], kernel)) return (__bridge id<MTLComputePipelineState>)g->pstates[i];
    fprintf(stderr, "ink2 gpu: no pipeline %s\n", kernel);
    abort();
}

static inline void bind(Enc *e, const char *kernel, int nbuf, const Buf *bufs, const void *args, size_t len) {
    if (e->g->profile) {
        if (!e->label) e->label = [NSString stringWithFormat:@"%s %s", kernel, e->g->weight ? e->g->weight : ""];
        e->g->weight = NULL;
    }
    [e->enc setComputePipelineState:pipeline(e->g, kernel)];
    for (int i = 0; i < nbuf; i++) [e->enc setBuffer:bufs[i].b offset:bufs[i].off atIndex:(NSUInteger)i];
    if (args) [e->enc setBytes:args length:len atIndex:(NSUInteger)nbuf];
}
static inline void go(Enc *e, const char *kernel, MTLSize grid, NSUInteger tg, int nbuf, const Buf *bufs, const void *args, size_t len) {
    bind(e, kernel, nbuf, bufs, args, len);
    [e->enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    fence(e);
}

/* element-wise kernels: one thread per element */
static inline void elems(Enc *e, const char *kernel, size_t n, int nbuf, const Buf *bufs, float value) {
    struct { uint32_t n; float value; } a = {(uint32_t)n, value};
    go(e, kernel, MTLSizeMake((n + 255) / 256, 1, 1), 256, nbuf, bufs, &a, sizeof a);
}
static inline void copy(Enc *e, Buf src, Buf dst, size_t n) { elems(e, "ink2_copy", n, 2, (Buf[]){src, dst}, 0); }

/* The rows of a dense prefill tile. The GPU computes the empty rows of a tile too, so a short block
 * takes smaller tiles, with the same bits (bench/ink2/l6_prefill_20261130); the experts' tiles mix
 * sizes (ink2.metal tile_split). */
static inline uint32_t dense_tile(const Ink2Gpu *g, uint32_t t) { return g->dense_tile ? g->dense_tile : t <= 512 ? 16 : 64; }

/* tiles of m (16 or 64) tokens; with cols a multiple of 32 the kernel reads x and writes y in place */
static inline const char *gemm_kernel(uint32_t m, uint32_t cols) {
    return cols % 32 == 0 ? (m == 16 ? "ink2_gemm16d" : "ink2_gemm64d") : m == 16 ? "ink2_gemm16" : "ink2_gemm64";
}

/* threads per row of the norms and the attention over depth in decode (short prompt, alternating:
 * 32 -> 22.0 tok/s, 256 -> 32.9, 512 -> 33.7, 1024 -> 32.4) */
enum { DECODE_THREADS = 512 };

/* Y[t] = W X[t] for the block's T rows: matvec when decoding, a Neural Accelerator GEMM for a prefill
 * block. Packed weights are read once for all the tokens; the other matrices (small) once for each. */
static inline void lin(Enc *e, Buf w, const Ink2Mat *shape, Buf x, Buf y) {
    const Ink2Model *model = e->g->m;                         /* a matrix of the 8-bit model is not in the file */
    const char *data = shape->data, *lo = (const char *)model->rounded;
    if (lo && data >= lo && data < lo + model->rounded_bytes) w = (Buf){e->g->rounded, (size_t)(data - lo)};
    if (decoding(e)) {
        static const char *const packed_kernel[INK2_ROWS] = {"ink2_matvec12", "ink2_matvec12_2", "ink2_matvec12_3",
            "ink2_matvec12_4", "ink2_matvec12_5", "ink2_matvec12_6", "ink2_matvec12_7", "ink2_matvec12_8"};
        struct { uint32_t rows, cols, type; } a = {shape->rows, shape->cols, shape->type};
        static const char *const f8_kernel[INK2_ROWS] = {"ink2_matvec_f8", "ink2_matvec_f8_2", "ink2_matvec_f8_3",
            "ink2_matvec_f8_4", "ink2_matvec_f8_5", "ink2_matvec_f8_6", "ink2_matvec_f8_7", "ink2_matvec_f8_8"};
        uint16_t entry = e->g->packed ? e->g->pack_at[mat_slot(e->g, shape)] : 0;
        if (entry) {
            Packed p = e->g->pack[entry - 1];
            go(e, (p.f8 ? f8_kernel : packed_kernel)[e->t - 1], MTLSizeMake((shape->rows + 3) / 4, 1, 1), 128, 5,
               (Buf[]){{e->g->packed, p.head}, {e->g->packed, p.data}, w, x, y}, &a, sizeof a);
            return;
        }
        int own = tokens_begin(e);
        for (size_t t = 0; t < e->t; t++) {
            Buf bufs[3] = {w, at(x, t * shape->cols), at(y, t * shape->rows)};
            go(e, "ink2_matvec8", MTLSizeMake((shape->rows + 3) / 4, 1, 1), 128, 3, bufs, &a, sizeof a);
        }
        tokens_end(e, own);
    } else {
        struct { uint32_t t, n, k, wtype, x_stride, y_stride; } a = {e->t, shape->rows, shape->cols, shape->type, shape->cols, shape->rows};
        uint32_t m = dense_tile(e->g, e->t);
        go(e, gemm_kernel(m, shape->cols), MTLSizeMake((shape->rows + 63) / 64, (e->t + m - 1) / m, 1), 128, 3,
           (Buf[]){w, x, y}, &a, sizeof a);
    }
}

/* y = rms(x) (* w) for `rows` rows; w.b nil = unweighted */
static inline void rms(Enc *e, Buf x, Buf w, Buf y, uint32_t rows, uint32_t n, uint32_t x_stride, uint32_t y_stride, float eps) {
    struct { uint32_t n, wtype, rows, x_stride, y_stride; float eps; } a = {n, w.b ? 30u : 0u, rows, x_stride, y_stride, eps};
    NSUInteger tg = n < 256 ? (n + 31) / 32 * 32 : 256;
    if (decoding(e)) tg = DECODE_THREADS;
    go(e, "ink2_rms_t", MTLSizeMake(rows, 1, 1), tg, 3, (Buf[]){x, w.b ? w : x, y}, &a, sizeof a);
}

#endif
