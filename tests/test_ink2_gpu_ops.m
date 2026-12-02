/* The Metal kernels the Inkling 2 engine uses, against the C CPU ops (which passed G3).
 *   test_ink2_gpu_ops MODEL.gguf ink2.metallib
 * Decode: matvecs (BF16, packed or not), the router and the routed experts (NVFP4 and MXFP8
 * layers). Prefill: GEMMs, grouped experts, attention. On the model's own weights with random
 * inputs; only the summation order differs, so the bound is a relative 1e-5. */
#import <Metal/Metal.h>
#include "ink2_model.h"
#include "ink2_gpu.h"     /* INK2_ROWS */
#include "ink2_f8.h"
#include "ink2_pack.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { uint32_t rows, cols, type; } MatArgs;
typedef struct { uint32_t type, rows, cols, k; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertArgs;
typedef struct { uint32_t t, n, k, wtype, x_stride, y_stride; } GemmArgs;
typedef struct { uint32_t t, experts, k; float scale; } RouterArgs;
typedef struct { uint32_t pairs, experts, tile_rows; } GroupArgs;
typedef struct { uint32_t type, n, k, experts, tile_rows; uint64_t expert_bytes; float gate_softcap, up_softcap; } ExpertGemmArgs;
typedef struct { uint32_t t, n, k; } CombineArgs;


static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static GpuWeightStore *store;
static int failures;
static id<MTLLibrary> lib;
static id<MTLComputePipelineState> kernel_pipe(const char *name) {
    NSError *e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:&e];
    if (!p) { fprintf(stderr, "pipeline %s\n", name); exit(1); }
    return p;
}

static id<MTLBuffer> weight(const char *name, NSUInteger *offset) {
    const GgufBinding *b = gpu_weights_find(store, name);
    if (!b) { fprintf(stderr, "no binding for %s\n", name); exit(1); }
    *offset = b->offset;
    return (__bridge id<MTLBuffer>)gpu_weights_buffer(store, b);
}

static id<MTLBuffer> floats(const float *src, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
    if (src) memcpy(b.contents, src, n * sizeof(float));
    return b;
}

static void report(const char *what, const float *gpu, const float *cpu, size_t n) {
    float err = 0, scale = 0;
    for (size_t i = 0; i < n; i++) { err = fmaxf(err, fabsf(gpu[i] - cpu[i])); scale = fmaxf(scale, fabsf(cpu[i])); }
    float rel = err / fmaxf(scale, 1e-30f);
    int ok = rel < 1e-5f && isfinite(err);
    printf("%-44s max |gpu - cpu| %.3e, relative %.3e %s\n", what, err, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}

static void run(id<MTLComputePipelineState> p, void (^bind)(id<MTLComputeCommandEncoder>), MTLSize grid, NSUInteger threads) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    bind(enc);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "command buffer: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
}

/* The packed copy of w: every weight must come back bit for bit, ink2_matvec12 must give the bits of
 * ink2_matvec8, and its kernels for 2 to 8 tokens the bits of one token at a time. wb, off: the BF16 weights on the GPU. Returns the blocks left in BF16. */
static size_t check_packed(const char *name, const Ink2Mat *w, id<MTLBuffer> wb, NSUInteger off, const float *x) {
    size_t hb = ink2_pack_head_bytes(w), db = ink2_pack_data_bytes(w), bad = 0;
    id<MTLBuffer> head = [dev newBufferWithLength:hb options:MTLResourceStorageModeShared];
    id<MTLBuffer> data = [dev newBufferWithLength:db options:MTLResourceStorageModeShared];
    size_t raw = ink2_pack(w, head.contents, data.contents);
    const uint8_t *h = head.contents;
    const uint32_t *d = data.contents;
    for (size_t i = 0; i < (size_t)w->rows * w->cols; i++) {
        uint32_t e = h[i / 32], byte = (d[i / 8 * 3 + (i % 8) / 4] >> (8 * (i % 4))) & 255u, o = (d[i / 8 * 3 + 2] >> (4 * (i % 8))) & 15u;
        if (e && (((byte & 0x80u) << 8) | ((e - o) << 7) | (byte & 0x7Fu)) != ((const uint16_t *)w->data)[i]) bad++;
    }
    id<MTLBuffer> xb = floats(x, w->cols), y8 = floats(NULL, w->rows), y12 = floats(NULL, w->rows);
    MatArgs a = {w->rows, w->cols, w->type};
    MTLSize grid = MTLSizeMake((a.rows + 3) / 4, 1, 1);
    run(kernel_pipe("ink2_matvec8"), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:wb offset:off atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
        [enc setBuffer:y8 offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
    }, grid, 128);
    run(kernel_pipe("ink2_matvec12"), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:head offset:0 atIndex:0]; [enc setBuffer:data offset:0 atIndex:1]; [enc setBuffer:wb offset:off atIndex:2];
        [enc setBuffer:xb offset:0 atIndex:3]; [enc setBuffer:y12 offset:0 atIndex:4]; [enc setBytes:&a length:sizeof a atIndex:5];
    }, grid, 128);
    const float *p8 = y8.contents, *p12 = y12.contents;
    size_t diff = 0;
    for (uint32_t r = 0; r < a.rows; r++) diff += isnan(p8[r]) ? !isnan(p12[r]) : memcmp(&p8[r], &p12[r], sizeof(float)) != 0;
    /* rows of x that differ from each other, so a row read in place of another shows */
    id<MTLBuffer> xs = floats(NULL, (size_t)INK2_ROWS * w->cols), ys = floats(NULL, (size_t)INK2_ROWS * w->rows);
    float *xr = xs.contents;
    for (uint32_t t = 0; t < INK2_ROWS; t++)
        for (uint32_t c = 0; c < w->cols; c++) xr[(size_t)t * w->cols + c] = x[(c + 13 * t) % w->cols] * (1.0f + 0.1f * (float)t);
    for (uint32_t n = 2; n <= INK2_ROWS; n++) {
        char kernel[32];
        snprintf(kernel, sizeof kernel, "ink2_matvec12_%u", n);
        run(kernel_pipe(kernel), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:head offset:0 atIndex:0]; [enc setBuffer:data offset:0 atIndex:1]; [enc setBuffer:wb offset:off atIndex:2];
            [enc setBuffer:xs offset:0 atIndex:3]; [enc setBuffer:ys offset:0 atIndex:4]; [enc setBytes:&a length:sizeof a atIndex:5];
        }, grid, 128);
        for (uint32_t t = 0; t < n; t++) {
            run(kernel_pipe("ink2_matvec12"), ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:head offset:0 atIndex:0]; [enc setBuffer:data offset:0 atIndex:1]; [enc setBuffer:wb offset:off atIndex:2];
                [enc setBuffer:xs offset:(NSUInteger)t * w->cols * sizeof(float) atIndex:3];
                [enc setBuffer:y12 offset:0 atIndex:4]; [enc setBytes:&a length:sizeof a atIndex:5];
            }, grid, 128);
            const float *row = (const float *)ys.contents + (size_t)t * a.rows;
            for (uint32_t r = 0; r < a.rows; r++) diff += isnan(p12[r]) ? !isnan(row[r]) : memcmp(&p12[r], &row[r], sizeof(float)) != 0;
        }
    }
    printf("packed %-37s %zu of %zu blocks in BF16, %zu weights and %zu results differ %s\n", name, raw, hb, bad, diff,
           bad || diff ? "FAIL" : "ok");
    failures += bad || diff;
    return raw;
}

/* The 8-bit model's copy of w (ink2_f8.h): the weights rounded, then ink2_matvec_f8 on their codes
 * must give the bits of ink2_matvec8 on the rounded BF16 weights, and its kernels for 2 to 8 tokens
 * the bits of one token at a time. Returns the blocks that stay in BF16. */
static size_t check_f8(const char *name, const Ink2Mat *w, const float *x) {
    size_t n = (size_t)w->rows * w->cols, blocks = n / INK2_F8_BLOCK, bad = 0, diff = 0;
    id<MTLBuffer> rb = [dev newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> head = [dev newBufferWithLength:blocks options:MTLResourceStorageModeShared];
    id<MTLBuffer> codes = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    uint8_t *again = malloc(blocks);
    size_t stay = ink2_f8_round(w->data, blocks, head.contents, codes.contents, rb.contents);
    ink2_f8_round(rb.contents, blocks, again, codes.contents, NULL);      /* as the engine packs: from the rounded weights */
    const uint8_t *h = head.contents, *cd = codes.contents;
    const uint16_t *rounded = rb.contents;
    for (size_t i = 0; i < n; i++) bad += h[i / 32] != again[i / 32] || (h[i / 32] && ink2_f8_value(h[i / 32], cd[i]) != rounded[i]);
    free(again);
    id<MTLBuffer> xb = floats(x, w->cols), y8 = floats(NULL, w->rows), yf = floats(NULL, w->rows);
    MatArgs a = {w->rows, w->cols, w->type};
    MTLSize grid = MTLSizeMake((a.rows + 3) / 4, 1, 1);
    run(kernel_pipe("ink2_matvec8"), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:rb offset:0 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
        [enc setBuffer:y8 offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
    }, grid, 128);
    void (^f8)(const char *, id<MTLBuffer>, NSUInteger, id<MTLBuffer>) = ^(const char *kernel, id<MTLBuffer> in, NSUInteger off, id<MTLBuffer> out) {
        run(kernel_pipe(kernel), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:head offset:0 atIndex:0]; [enc setBuffer:codes offset:0 atIndex:1]; [enc setBuffer:rb offset:0 atIndex:2];
            [enc setBuffer:in offset:off atIndex:3]; [enc setBuffer:out offset:0 atIndex:4]; [enc setBytes:&a length:sizeof a atIndex:5];
        }, grid, 128);
    };
    f8("ink2_matvec_f8", xb, 0, yf);
    const float *p8 = y8.contents, *pf = yf.contents;
    for (uint32_t r = 0; r < a.rows; r++) diff += isnan(p8[r]) ? !isnan(pf[r]) : memcmp(&p8[r], &pf[r], sizeof(float)) != 0;
    id<MTLBuffer> xs = floats(NULL, (size_t)INK2_ROWS * w->cols), ys = floats(NULL, (size_t)INK2_ROWS * w->rows);
    float *xr = xs.contents;
    for (uint32_t t = 0; t < INK2_ROWS; t++)
        for (uint32_t c = 0; c < w->cols; c++) xr[(size_t)t * w->cols + c] = x[(c + 13 * t) % w->cols] * (1.0f + 0.1f * (float)t);
    for (uint32_t k = 2; k <= INK2_ROWS; k++) {
        char kernel[32];
        snprintf(kernel, sizeof kernel, "ink2_matvec_f8_%u", k);
        f8(kernel, xs, 0, ys);
        for (uint32_t t = 0; t < k; t++) {
            f8("ink2_matvec_f8", xs, (NSUInteger)t * w->cols * sizeof(float), yf);
            const float *row = (const float *)ys.contents + (size_t)t * a.rows;
            for (uint32_t r = 0; r < a.rows; r++) diff += isnan(pf[r]) ? !isnan(row[r]) : memcmp(&pf[r], &row[r], sizeof(float)) != 0;
        }
    }
    printf("8-bit  %-37s %zu of %zu blocks in BF16, %zu weights and %zu results differ %s\n", name, stay, blocks, bad, diff,
           bad || diff ? "FAIL" : "ok");
    failures += bad || diff;
    return stay;
}

/* Rows of every kind a block can meet; the fixture's matrices are too narrow to be packed. */
static void check_packed_edges(void) {
    enum { ROWS = 130, COLS = 768 };             /* a partial last threadgroup, three steps per lane */
    static uint16_t v[ROWS * COLS];
    for (uint32_t r = 0; r < ROWS; r++)
        for (uint32_t c = 0; c < COLS; c++) {
            uint32_t bits = (uint32_t)rand(), e = 120, i = r * COLS + c;
            switch (r % 6) {
            case 0: e = 120 - bits % 8; break;                                  /* close exponents */
            case 1: e = 130 - (c % 32 == 5 ? 15 : bits % 4); break;             /* the largest distance, 15 */
            case 2: e = 130 - (c % 64 == 5 ? 16 : bits % 4); break;             /* 16: every other block stays in BF16 */
            case 3: e = c % 96 == 7 ? 0 : 110 - bits % 4; break;                /* zeros and subnormals */
            case 4: e = 1 + bits % 16; break;                                   /* the smallest normal numbers */
            default: e = 140 - bits % 30; break;                                /* wide blocks */
            }
            v[i] = (uint16_t)(((bits >> 20) & 1) << 15 | e << 7 | ((bits >> 8) & 127));
            if (r % 6 == 3 && c % 192 == 7) v[i] = (uint16_t)(bits & 0x8000);   /* +0 and -0 */
        }
    for (uint32_t c = 0; c < 32; c++) v[129 * COLS + c] = (uint16_t)(0x7F80 | (c & 1));   /* inf and NaN, one block */
    Ink2Mat w = {v, 30, ROWS, COLS};
    float x[COLS];
    for (int c = 0; c < COLS; c++) x[c] = (float)(rand() % 2001 - 1000) / 1000.0f;
    id<MTLBuffer> wb = [dev newBufferWithBytes:v length:sizeof v options:MTLResourceStorageModeShared];
    if (!ink2_pack_fits(&w)) { printf("packed edge cases: the matrix does not fit FAIL\n"); failures++; return; }
    size_t raw = check_packed("edge cases", &w, wb, 0, x);
    if (!raw || raw == ink2_pack_head_bytes(&w)) { printf("packed edge cases: only one kind of block FAIL\n"); failures++; }
    size_t stay = check_f8("edge cases", &w, x);
    if (!stay || stay == (size_t)ROWS * COLS / 32) { printf("8-bit edge cases: only one kind of block FAIL\n"); failures++; }
}

/* The grouped experts of `pairs` (token, slot) pairs, k per token, as the engine runs them: grouping,
 * the gathered inputs (through `out`), gate+up and down with every tile size (tile 0) or one. */
typedef struct { id<MTLBuffer> gw, gf, dw, df; NSUInteger g, gfo, d, dfo; uint64_t gbytes, dbytes; } ExpertWeights;
static void grouped(const Ink2Config *c, const Ink2Layer *y, const ExpertWeights *w, uint32_t pairs, uint32_t k, uint32_t tile,
                    id<MTLBuffer> ids, id<MTLBuffer> x, id<MTLBuffer> where, id<MTLBuffer> out) {
    uint32_t H = c->hidden, F = c->ffn, E = c->experts;
    id<MTLBuffer> grp = [dev newBufferWithLength:(size_t)5 * (E + 1) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ord = [dev newBufferWithLength:pairs * 4 options:MTLResourceStorageModeShared], act = floats(NULL, (size_t)pairs * F);
    ExpertWeights e = *w;
    GroupArgs gra = {pairs, E, tile};
    run(kernel_pipe("ink2_group"), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:ids offset:0 atIndex:0]; [enc setBuffer:grp offset:0 atIndex:1];
        [enc setBuffer:ord offset:0 atIndex:2]; [enc setBuffer:where offset:0 atIndex:3]; [enc setBytes:&gra length:sizeof gra atIndex:4];
    }, MTLSizeMake(1, 1, 1), 128);
    CombineArgs ga = {pairs / k, H, k};
    run(kernel_pipe("ink2_gather"), ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:ord offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&ga length:sizeof ga atIndex:3];
    }, MTLSizeMake(H / 4, pairs, 1), 1);
    ExpertGemmArgs ua = {y->gate_up.type, 2 * F, H, E, tile, e.gbytes, c->gate_softcap, c->up_softcap};
    ExpertGemmArgs da = {y->down.type, H, F, E, tile, e.dbytes, c->gate_softcap, c->up_softcap};
    for (int down = 0; down < 2; down++) {
        if (down) for (size_t i = 0; i < (size_t)pairs * H; i++) ((float *)out.contents)[i] = NAN;   /* a row no tile writes */
        for (uint32_t m = 64; m >= 8; m /= 2) {
            uint32_t tiles = ((uint32_t *)grp.contents)[(m == 64 ? 2 : m == 32 ? 3 : m == 16 ? 4 : 5) * (E + 1) - 1];
            char name[40];
            snprintf(name, sizeof name, "ink2_%s_direct%u", down ? "down" : "gate_up", m);
            if (tiles) run(kernel_pipe(name), ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:down ? e.dw : e.gw offset:down ? e.d : e.g atIndex:0];
                [enc setBuffer:down ? (e.df ? e.df : e.dw) : e.gf ? e.gf : e.gw offset:down ? e.dfo : e.gfo atIndex:1];
                [enc setBuffer:grp offset:0 atIndex:2]; [enc setBuffer:down ? act : out offset:0 atIndex:3];
                [enc setBuffer:down ? out : act offset:0 atIndex:4]; [enc setBytes:down ? &da : &ua length:sizeof ua atIndex:5];
            }, MTLSizeMake(((down ? H : F) + 63) / 64, tiles + 1, 1), 128);       /* one past the last must do nothing */
        }
    }
}

/* Experts with every kind of row count for the mixed tiles: the same bits as with one tile size. */
static void check_tiles(const Ink2Config *c, const Ink2Layer *y, const ExpertWeights *w) {
    static const uint32_t counts[] = {1, 8, 9, 16, 17, 32, 33, 40, 41, 48, 49, 63, 64, 65, 97, 113};
    enum { N = sizeof counts / sizeof *counts };
    for (uint32_t from = 0; from < N; from += 8) {
        uint32_t pairs = 0, left[8];
        for (uint32_t i = 0; i < 8; i++) pairs += left[i] = counts[from + i];
        id<MTLBuffer> ids = [dev newBufferWithLength:pairs * sizeof(int) options:MTLResourceStorageModeShared];
        id<MTLBuffer> where = [dev newBufferWithLength:pairs * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> x = floats(NULL, (size_t)pairs * c->hidden), out[5];
        for (uint32_t p = 0; p < pairs; p++) {                       /* one expert per token, interleaved */
            uint32_t e = (uint32_t)rand() % 8;
            while (!left[e]) e = (e + 1) % 8;
            left[e]--;
            ((int *)ids.contents)[p] = (int)e;
        }
        for (size_t i = 0; i < (size_t)pairs * c->hidden; i++) ((float *)x.contents)[i] = (float)(rand() % 2001 - 1000) / 1000.0f;
        size_t bytes = (size_t)pairs * c->hidden * sizeof(float);
        int same = 1;
        for (int v = 0; v < 5; v++) {
            out[v] = floats(NULL, (size_t)pairs * c->hidden);
            grouped(c, y, w, pairs, 1, v ? 4u << v : 0, ids, x, where, out[v]);        /* mixed, then 8, 16, 32, 64 */
            if (v) same = same && !memcmp(out[0].contents, out[v].contents, bytes);
        }
        const float *o = out[0].contents;
        for (size_t i = 0; i < (size_t)pairs * c->hidden; i++) same = same && isfinite(o[i]);
        printf("expert tiles, %u to %u rows (%s): %s\n", counts[from], counts[from + 7], y->gate_up.type == INK2_NVFP4 ? "NVFP4" : "MXFP8",
               same ? "the same bits ok" : "other bits FAIL");
        failures += !same;
    }
}

/* The prefill attention (wide heads, whole key chunks read in place: the fixture's 16-wide heads take
 * neither path) against the simple kernel, with the ring wrapping and bias extents that end inside a
 * group of 4 keys. Keeping all the scores, in one dispatch or in batches, or only the first 64 keys',
 * must not change a bit. */
static void check_attention(void) {
    enum { HEADS = 6, KV = 2, HD = 64, T = 70, REL = 5, AQ_ = 32 };
    struct { uint32_t pos0, window, full, cap, extent; } cases[] = {
        {0, 200, 0, 300, 200}, {250, 200, 0, 300, 200}, {517, 201, 0, 300, 201}, {190, 0, 1, 300, 99}, {0, 0, 1, 70, 33}};
    for (size_t n = 0; n < sizeof cases / sizeof *cases; n++) {
        uint32_t pos0 = cases[n].pos0, cap = cases[n].cap, full = cases[n].full, ext = cases[n].extent;
        size_t nq = (size_t)T * HEADS * HD, nk = (size_t)cap * KV * HD, nb = (size_t)REL * ext;
        id<MTLBuffer> b[7] = {floats(NULL, nq), floats(NULL, nk), floats(NULL, nk), floats(NULL, (size_t)T * HEADS * REL),
                              [dev newBufferWithLength:nb * 2 options:MTLResourceStorageModeShared], floats(NULL, T * HEADS), nil};
        size_t lens[4] = {nq, nk, nk, (size_t)T * HEADS * REL};
        for (int j = 0; j < 4; j++)
            for (size_t i = 0; i < lens[j]; i++) ((float *)b[j].contents)[i] = (float)(rand() % 2001 - 1000) / 1000.0f;
        for (size_t i = 0; i < nb; i++) ((uint16_t *)b[4].contents)[i] = (uint16_t)((rand() & 1) << 15 | (124 + rand() % 4) << 7 | (rand() & 127));
        for (int i = 0; i < T * HEADS; i++) ((float *)b[5].contents)[i] = (float)(rand() % 100) / 100.0f;
        uint32_t keys = pos0 + T;
        if (!full && keys > cases[n].window + AQ_ - 1) keys = cases[n].window + AQ_ - 1;
        uint32_t room = (keys + 63) / 64 * 64;
        id<MTLBuffer> kept = floats(NULL, (size_t)(T + AQ_) * HEADS * room);
        id<MTLBuffer> outs[5];
        for (int v = 0; v < 5; v++) {   /* 0: simple; 1: scores twice; 2: kept; 3: kept, 32 tokens at a time; 4: 64 keys' kept */
            outs[v] = floats(NULL, nq);
            struct { uint32_t heads, kv_heads, head_dim, pos0, window, full, cap, extent, rel_dim, t, t_first, stride; } a = {
                HEADS, KV, HD, pos0, cases[n].window, full, cap, ext, REL, T, 0, v == 4 ? 64 : v > 1 ? room : 0};
            uint32_t step = v == 3 ? AQ_ : T;
            id<MTLBuffer> __strong *in = b, out = outs[v];     /* blocks cannot capture arrays */
            for (; a.t_first < T; a.t_first += step) {
                uint32_t left = T - a.t_first, tiles = ((left < step ? left : step) + AQ_ - 1) / AQ_;
                run(kernel_pipe(v ? "ink2_attend_mm" : "ink2_attend_t"), ^(id<MTLComputeCommandEncoder> enc) {
                    for (NSUInteger j = 0; j < 6; j++) [enc setBuffer:in[j] offset:0 atIndex:j];
                    [enc setBuffer:out offset:0 atIndex:6];
                    if (v) [enc setBuffer:kept offset:0 atIndex:7];
                    [enc setBytes:&a length:v ? sizeof a : sizeof a - 3 * sizeof(uint32_t) atIndex:v ? 8 : 7];
                }, MTLSizeMake(HEADS, v ? tiles : T, 1), v ? 128 : HD);
                if (!v) break;
            }
        }
        char what[80];
        snprintf(what, sizeof what, "attention %s pos %u extent %u", full ? "full" : "sliding", pos0, ext);
        report(what, outs[1].contents, outs[0].contents, nq);
        int same = 1;
        for (int v = 2; v < 5; v++) same = same && !memcmp(outs[1].contents, outs[v].contents, nq * sizeof(float));
        printf("%-44s kept scores: %s\n", what, same ? "the same bits ok" : "other bits FAIL");
        failures += !same;
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) { fprintf(stderr, "usage: %s MODEL.gguf ink2.metallib\n", argv[0]); return 2; }
        Ink2Model m;
        char err[256];
        if (ink2_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *e = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&e];
        if (!lib) { fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); return 1; }
        store = gpu_weights_open((__bridge void *)dev, &m.g, 0);
        const Ink2Config *c = &m.c;
        uint32_t H = c->hidden, F = c->ffn, K = c->top_k;
        srand(1);
        float *x = malloc(H * 4 * sizeof *x), *cpu = malloc((size_t)c->vocab * sizeof *cpu);
        for (uint32_t i = 0; i < H * 4; i++) x[i] = (float)(rand() % 20001) / 10000.0f - 1.0f;
        uint32_t layers[3] = {0, 0, c->layers - 1};
        for (uint32_t i = 0; i < c->layers; i++) if (c->full[i]) { layers[1] = i; break; }
        for (int li = 0; li < 3; li++) {
            uint32_t i = layers[li];
            const Ink2Layer *y = &m.layer[i];
            struct { const char *suffix; const Ink2Mat *w; const float *in; } mats[] = {
                {"attn_q.weight", &y->q, x}, {"attn_output.weight", &y->o, x}, {"ffn_gate_inp.weight", &y->router, x}};
            /* prefill GEMM: T = 37 rows of x (partial tiles), the same matrices plus a K = rank one */
            const uint32_t T = 37;
            const Ink2Mat *rank_mat = c->loop_rank && i >= c->loop_start && i < c->loop_end ? &y->ctrl_forget[0] : NULL;
            struct { const char *name; const Ink2Mat *w; } gm[4] = {{"attn_q.weight", &y->q}, {"attn_output.weight", &y->o},
                {"attn_sink_proj.weight", &y->sink}, {"loop_q_ctrl_forget.weight", rank_mat}};
            for (int k = 0; k < 4; k++) {
                if (!gm[k].w) continue;
                char name[96], what[96];
                snprintf(name, sizeof name, "blk.%u.%s", i, gm[k].name);
                NSUInteger off;
                id<MTLBuffer> wb = weight(name, &off);
                uint32_t N = gm[k].w->rows, Kd = gm[k].w->cols;
                float *xt = malloc((size_t)T * Kd * sizeof *xt), *want = malloc((size_t)T * N * sizeof *want);
                for (size_t q = 0; q < (size_t)T * Kd; q++) xt[q] = (float)(rand() % 20001) / 10000.0f - 1.0f;
                for (uint32_t t = 0; t < T; t++) ink2_matvec(gm[k].w, xt + (size_t)t * Kd, want + (size_t)t * N);
                id<MTLBuffer> xb = floats(xt, (size_t)T * Kd), yb = floats(NULL, (size_t)T * N);
                GemmArgs ga = {T, N, Kd, gm[k].w->type, Kd, N};
                for (int v = 0; v < 4; v++) {              /* the host's tiles, staged; and in place when K allows it */
                    static const char *const kernels[4] = {"ink2_gemm16", "ink2_gemm64", "ink2_gemm16d", "ink2_gemm64d"};
                    uint32_t tile = v % 2 ? 64 : 16;
                    if (v >= 2 && Kd % 32) continue;
                    memset(yb.contents, 0x7f, yb.length);
                    run(kernel_pipe(kernels[v]), ^(id<MTLComputeCommandEncoder> enc) {
                        [enc setBuffer:wb offset:off atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                        [enc setBuffer:yb offset:0 atIndex:2]; [enc setBytes:&ga length:sizeof ga atIndex:3];
                    }, MTLSizeMake((N + 63) / 64, (T + tile - 1) / tile, 1), 128);
                    snprintf(what, sizeof what, "%s T=%u %s", kernels[v] + 5, T, name);
                    report(what, yb.contents, want, (size_t)T * N);
                }
                free(xt); free(want);
            }
            for (int k = 0; k < 3; k++) {
                char name[96], what[96];
                snprintf(name, sizeof name, "blk.%u.%s", i, mats[k].suffix);
                NSUInteger off;
                id<MTLBuffer> wb = weight(name, &off);
                id<MTLBuffer> xb = floats(mats[k].in, mats[k].w->cols), yb = floats(NULL, mats[k].w->rows);
                MatArgs a = {mats[k].w->rows, mats[k].w->cols, mats[k].w->type};
                run(kernel_pipe("ink2_matvec8"), ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:wb offset:off atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:yb offset:0 atIndex:2]; [enc setBytes:&a length:sizeof a atIndex:3];
                }, MTLSizeMake((a.rows + 3) / 4, 1, 1), 128);
                ink2_matvec(mats[k].w, mats[k].in, cpu);
                snprintf(what, sizeof what, "matvec %s", name);
                report(what, yb.contents, cpu, a.rows);
                if (ink2_pack_fits(mats[k].w)) check_packed(name, mats[k].w, wb, off, mats[k].in);
                if (ink2_pack_fits(mats[k].w)) check_f8(name, mats[k].w, mats[k].in);
            }
            /* experts: the first K ids spread over the expert range, router weights 1/K */
            int ids[64];
            float wts[64];
            for (uint32_t k = 0; k < K; k++) { ids[k] = (int)((k * 37u + i) % c->experts); wts[k] = 1.0f / (float)K; }
            char gname[96], dname[96], what[96];
            snprintf(gname, sizeof gname, "blk.%u.ffn_gate_up_exps.weight", i);
            snprintf(dname, sizeof dname, "blk.%u.ffn_down_exps.weight", i);
            NSUInteger goff, doff, foff = 0, fdoff = 0;
            id<MTLBuffer> gw = weight(gname, &goff), dw = weight(dname, &doff), gf = nil, df = nil;
            if (y->gate_up.type == INK2_NVFP4) {
                snprintf(gname, sizeof gname, "blk.%u.ffn_gate_up_exps.scale", i);
                snprintf(dname, sizeof dname, "blk.%u.ffn_down_exps.scale", i);
                gf = weight(gname, &foff); df = weight(dname, &fdoff);
            }
            id<MTLBuffer> idb = [dev newBufferWithBytes:ids length:K * sizeof(int) options:MTLResourceStorageModeShared];
            id<MTLBuffer> wtb = floats(wts, K), xb = floats(x, H), actb = floats(NULL, (size_t)K * F), outb = floats(NULL, H);
            uint64_t gbytes = (uint64_t)2 * F * (y->gate_up.type == INK2_NVFP4 ? H / 64 * 36 : H / 32 * 33);
            uint64_t dbytes = (uint64_t)H * (y->down.type == INK2_NVFP4 ? F / 64 * 36 : F / 32 * 33);
            ExpertArgs ga = {y->gate_up.type, 2 * F, H, K, gbytes, c->gate_softcap, c->up_softcap};
            ExpertArgs da = {y->down.type, H, F, K, dbytes, c->gate_softcap, c->up_softcap};
            run(kernel_pipe("ink2_expert_gate_up_pair"), ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:gw offset:goff atIndex:0]; [enc setBuffer:(gf ? gf : gw) offset:(gf ? foff : 0) atIndex:1];
                [enc setBuffer:idb offset:0 atIndex:2]; [enc setBuffer:xb offset:0 atIndex:3];
                [enc setBuffer:actb offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof ga atIndex:5];
            }, MTLSizeMake((F + 3) / 4, K, 1), 128);
            run(kernel_pipe("ink2_expert_down4"), ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:dw offset:doff atIndex:0]; [enc setBuffer:(df ? df : dw) offset:(df ? fdoff : 0) atIndex:1];
                [enc setBuffer:idb offset:0 atIndex:2]; [enc setBuffer:actb offset:0 atIndex:3];
                [enc setBuffer:wtb offset:0 atIndex:4]; [enc setBuffer:outb offset:0 atIndex:5];
                [enc setBytes:&da length:sizeof da atIndex:6];
            }, MTLSizeMake((H + 3) / 4, 1, 1), 128);
            float *gu = malloc(2 * F * sizeof *gu), *act = malloc((size_t)K * F * sizeof *act), *ey = malloc(H * sizeof *ey);
            memset(cpu, 0, H * sizeof *cpu);
            for (uint32_t k = 0; k < K; k++) {
                ink2_expert_matvec(&y->gate_up, (uint32_t)ids[k], x, gu);
                for (uint32_t j = 0; j < F; j++) {
                    float g = gu[j], u = gu[F + j];
                    act[(size_t)k * F + j] = ink2_softcap(g, c->gate_softcap) * ink2_sigmoid(g) * ink2_softcap(u, c->up_softcap);
                }
                ink2_expert_matvec(&y->down, (uint32_t)ids[k], act + (size_t)k * F, ey);
                for (uint32_t r = 0; r < H; r++) cpu[r] += wts[k] * ey[r];
            }
            snprintf(what, sizeof what, "experts gate_up layer %u (%s)", i, y->gate_up.type == INK2_NVFP4 ? "NVFP4" : "MXFP8");
            report(what, actb.contents, act, (size_t)K * F);
            snprintf(what, sizeof what, "experts down layer %u", i);
            report(what, outb.contents, cpu, H);
            free(gu); free(act); free(ey);
            /* blocked MoE: T tokens through router, grouping, grouped GEMMs and the combine */
            {
                const uint32_t T2 = 37, E = c->experts;
                float *xt = malloc((size_t)T2 * H * sizeof *xt), *logit = malloc((size_t)T2 * E * sizeof *logit);
                float *want = calloc((size_t)T2 * H, sizeof *want), *g2 = malloc(2 * F * sizeof *g2), *a2 = malloc(F * sizeof *a2), *e2 = malloc(H * sizeof *e2);
                for (size_t q = 0; q < (size_t)T2 * H; q++) xt[q] = (float)(rand() % 20001) / 10000.0f - 1.0f;
                for (uint32_t t = 0; t < T2; t++) {
                    ink2_matvec(&y->router, xt + (size_t)t * H, logit + (size_t)t * E);
                    float sc[512], wt[64], total = 0; uint32_t ch[64];
                    for (uint32_t x2 = 0; x2 < E; x2++) sc[x2] = ink2_sigmoid(logit[(size_t)t * E + x2]);
                    for (uint32_t k = 0; k < K; k++) {
                        uint32_t best = UINT32_MAX;
                        for (uint32_t x2 = 0; x2 < E; x2++) {
                            int taken = 0;
                            for (uint32_t j = 0; j < k; j++) taken |= ch[j] == x2;
                            if (!taken && (best == UINT32_MAX || sc[x2] + y->router_bias[x2] > sc[best] + y->router_bias[best])) best = x2;
                        }
                        ch[k] = best; total += wt[k] = sc[best];
                    }
                    for (uint32_t k = 0; k < K; k++) {
                        ink2_expert_matvec(&y->gate_up, ch[k], xt + (size_t)t * H, g2);
                        for (uint32_t j = 0; j < F; j++)
                            a2[j] = ink2_softcap(g2[j], c->gate_softcap) * ink2_sigmoid(g2[j]) * ink2_softcap(g2[F + j], c->up_softcap);
                        ink2_expert_matvec(&y->down, ch[k], a2, e2);
                        for (uint32_t r = 0; r < H; r++) want[(size_t)t * H + r] += wt[k] / (total + 1e-20f) * c->route_scale * e2[r];
                    }
                }
                NSUInteger boff;
                char bname[96];
                snprintf(bname, sizeof bname, "blk.%u.exp_probs_b.bias", i);
                id<MTLBuffer> bias = weight(bname, &boff);
                id<MTLBuffer> lb = floats(logit, (size_t)T2 * E), xb2 = floats(xt, (size_t)T2 * H);
                id<MTLBuffer> idb2 = [dev newBufferWithLength:T2 * K * sizeof(int) options:MTLResourceStorageModeShared];
                id<MTLBuffer> wb2 = floats(NULL, (size_t)T2 * K);
                id<MTLBuffer> whr = [dev newBufferWithLength:T2 * K * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> yb2 = floats(NULL, (size_t)T2 * K * H), outb2 = floats(NULL, (size_t)T2 * H);
                RouterArgs ra = {T2, E, K, c->route_scale};
                run(kernel_pipe("ink2_router_par"), ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:lb offset:0 atIndex:0]; [enc setBuffer:bias offset:boff atIndex:1];
                    [enc setBuffer:idb2 offset:0 atIndex:2]; [enc setBuffer:wb2 offset:0 atIndex:3]; [enc setBytes:&ra length:sizeof ra atIndex:4];
                }, MTLSizeMake(T2, 1, 1), 128);
                ExpertWeights ew = {gw, gf, dw, df, goff, gf ? foff : goff, doff, df ? fdoff : doff, gbytes, dbytes};
                for (uint32_t size = 4; size <= 64; size *= 2) {
                    uint32_t tile = size == 4 ? 0 : size;                  /* 0: the engine's mixed sizes */
                    grouped(c, y, &ew, T2 * K, K, tile, idb2, xb2, whr, yb2);
                    CombineArgs cba = {T2, H, K};
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:kernel_pipe("ink2_expert_combine")];
                    [enc setBuffer:yb2 offset:0 atIndex:0]; [enc setBuffer:whr offset:0 atIndex:1]; [enc setBuffer:wb2 offset:0 atIndex:2];
                    [enc setBuffer:outb2 offset:0 atIndex:3]; [enc setBytes:&cba length:sizeof cba atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(H, T2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    snprintf(what, sizeof what, "blocked MoE tile %u T=%u layer %u (%s)", tile, T2, i, y->gate_up.type == INK2_NVFP4 ? "NVFP4" : "MXFP8");
                    report(what, outb2.contents, want, (size_t)T2 * H);
                }
                check_tiles(c, y, &ew);
                free(xt); free(logit); free(want); free(g2); free(a2); free(e2);
            }
        }
        check_packed_edges();
        check_attention();
        gpu_weights_close(store);
        ink2_model_close(&m);
        free(x); free(cpu);
        if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
        printf("test_ink2_gpu_ops: ok\n");
    }
    return 0;
}
