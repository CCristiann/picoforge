/* m5_gpu.m — see m5_gpu.h. Each dispatch goes to a serial compute encoder (it sees the previous
 * one's writes); every kernel is one operation of src/m5_cpu.c, in the same order. */
#import <Metal/Metal.h>
#include "m5_gpu.h"
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>

typedef struct { uint32_t rows, cols, act, accumulate; float clamp; } MvArgs;
typedef struct { uint32_t n, streams; float eps; uint32_t pad; } VecArgs;
typedef struct { uint32_t heads, dk, dv, steps, taps, channels; float eps; uint32_t pad; } GdpArgs;
typedef struct { uint32_t heads, dim, n, pos; float scale, eps; uint32_t idim, pad; } AttArgs;
typedef struct { uint32_t experts, used, normalize, bias_on_logits; float scale; uint32_t pad[3]; } RouteArgs;
typedef struct { uint32_t rows, cols, used, slot_base; float clamp; uint32_t act, pad[2]; } ExpArgs;

static const char *const KERNELS[] = {
    "m5_mv_q8", "m5_mv_f32", "m5_embed", "m5_read", "m5_write", "m5_gdp_conv", "m5_gdp_qk_norm",
    "m5_gdp_scan", "m5_gdp_out", "m5_layer_norm", "m5_attend", "m5_route", "m5_expert_up",
    "m5_expert_down", "m5_expert_sum", "m5_argmax",
    "m5_mm_q8", "m5_mm_f32", "m5_embed_t", "m5_read_t", "m5_write_t", "m5_gdp_conv_t", "m5_gdp_qk_norm_t",
    "m5_gdp_scan_t", "m5_gdp_out_t", "m5_layer_norm_t", "m5_attend_t", "m5_route_t", "m5_expert_up_g",
    "m5_expert_down_g", "m5_expert_sum_t", "m5_idx_scores_t", "m5_topk_t", "m5_attend_sel_t"};
enum { K_MV_Q8, K_MV_F32, K_EMBED, K_READ, K_WRITE, K_CONV, K_QKNORM, K_SCAN, K_GOUT, K_LNORM, K_ATTEND,
       K_ROUTE, K_EUP, K_EDOWN, K_ESUM, K_ARGMAX,
       K_MM_Q8, K_MM_F32, K_EMBED_T, K_READ_T, K_WRITE_T, K_CONV_T, K_QKNORM_T, K_SCAN_T, K_GOUT_T, K_LNORM_T,
       K_ATTEND_T, K_ROUTE_T, K_EUP_G, K_EDOWN_G, K_ESUM_T, K_IDX_SCORES, K_TOPK, K_ATTEND_SEL, K_COUNT };
typedef struct { uint32_t heads, dim, tokens, pos; float wscale; uint32_t topk, ld, pad; } IdxArgs;
enum { TMAX = 128 };                              /* tokens of one prefill command */
typedef struct { uint32_t rows, cols, tokens, act, accumulate; float clamp; uint32_t ldx, ldy; } MmArgs;
typedef struct { uint32_t rows, cols, groups, used; float clamp; uint32_t act, pad[2]; } GroupArgs;

typedef struct { id<MTLBuffer> b; NSUInteger off; } Buf;

struct M5Gpu {
    const M5Model *m;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLBuffer> dense;                          /* every non-expert tensor, copied */
    size_t *dense_off;                            /* per GGUF tensor index, or SIZE_MAX */
    id<MTLBuffer> act, state, kv, table, routes, ids_host;
    id<MTLBuffer> pool_buf[2];
    M5Pool *pool;
    int fd;
    pthread_t warm;                               /* fills the pool's free slots after open */
    _Atomic int warm_stop, warm_running;
    id<MTLSharedEvent> event;
    uint64_t event_value;
    uint32_t moe_index[M5_MAX_BLOCKS], n_moe;    /* MoE block -> its pool layer */
    size_t conv_off[M5_MAX_BLOCKS], st_off[M5_MAX_BLOCKS], k_off[M5_MAX_BLOCKS], v_off[M5_MAX_BLOCKS], ik_off[M5_MAX_BLOCKS];
    /* activation regions (floats) */
    size_t a_streams, a_cur, a_short, a_upd, a_qkv, a_mixed, a_y, a_gate, a_decay, a_beta, a_q, a_o,
           a_tmp, a_h, a_logit_e, a_lat, a_eh, a_ey, a_acc, a_logits, a_trace;
    uint32_t n_ctx, pos, channels;
    double last_seconds;
    /* prefill: activations for TMAX tokens, the tokens, per MoE layer its routes, expert groups,
     * routed pairs and the indirect grids of the grouped expert kernels */
    id<MTLBuffer> pact, ptok, proutes, pgroups, ppairs, pgrid;
    id<MTLBuffer> scores, sel;                    /* the indexer: [TMAX][n_ctx] scores, [TMAX][top_k] positions */
    size_t p_streams, p_cur, p_short, p_upd, p_qkv, p_mixed, p_y, p_gate, p_decay, p_beta, p_q, p_o, p_tmp, p_h,
           p_logit_e, p_lat, p_eh, p_ey, p_acc, p_xn, p_qi, p_iw;
};

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

/* ---------------------------------------------------------------- dense weights */

static size_t tensor_index(const M5Model *m, const void *ptr) {
    const size_t off = (size_t)((const uint8_t *)ptr - m->map);
    size_t lo = 0, hi = m->g.tensor_count;                /* tensors are sorted by file offset */
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        if (m->g.tensors[mid].file_offset <= off) lo = mid; else hi = mid;
    }
    return lo;
}

static Buf W(M5Gpu *g, const void *ptr) {
    const size_t i = tensor_index(g->m, ptr);
    return (Buf){g->dense, (NSUInteger)(g->dense_off[i] + ((size_t)((const uint8_t *)ptr - g->m->map) - g->m->g.tensors[i].file_offset))};
}

static int load_dense(M5Gpu *g, char *err, size_t cap) {
    const Gguf *gg = &g->m->g;
    g->dense_off = malloc(gg->tensor_count * sizeof(size_t));
    if (!g->dense_off) return fail(err, cap, "m5 gpu: out of memory");
    size_t total = 0;
    for (size_t i = 0; i < gg->tensor_count; i++) {
        const GgufTensor *t = &gg->tensors[i];
        if (strstr(t->name, ".experts.") || !strncmp(t->name, "mtp.", 4)) { g->dense_off[i] = SIZE_MAX; continue; }
        g->dense_off[i] = total;
        total += (t->bytes + 255) / 256 * 256;
    }
    g->dense = [g->dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!g->dense) return fail(err, cap, "m5 gpu: cannot allocate %.2f GiB of dense weights", (double)total / (1 << 30));
    uint8_t *dst = g->dense.contents;
    for (size_t i = 0; i < gg->tensor_count; i++)
        if (g->dense_off[i] != SIZE_MAX) memcpy(dst + g->dense_off[i], g->m->map + gg->tensors[i].file_offset, gg->tensors[i].bytes);
    return 0;
}

/* ---------------------------------------------------------------- open */

static size_t region(size_t *top, size_t floats) {
    const size_t at = *top;
    *top += (floats + 63) / 64 * 64;
    return at;
}

static int compile(M5Gpu *g, const char *kernels, char *err, size_t cap) {
    NSError *e = nil;
    id<MTLLibrary> lib = nil;
    NSString *path = @(kernels);
    if ([path hasSuffix:@".metallib"]) lib = [g->dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    else {
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
        if (!src) return fail(err, cap, "m5 gpu: cannot read %s", kernels);
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeSafe;
        lib = [g->dev newLibraryWithSource:src options:o error:&e];
    }
    if (!lib) return fail(err, cap, "m5 gpu: kernels %s: %s", kernels, e.localizedDescription.UTF8String);
    for (int k = 0; k < K_COUNT; k++) {
        id<MTLFunction> f = [lib newFunctionWithName:@(KERNELS[k])];
        if (!f) return fail(err, cap, "m5 gpu: kernel %s missing", KERNELS[k]);
        g->pso[k] = [g->dev newComputePipelineStateWithFunction:f error:&e];
        if (!g->pso[k]) return fail(err, cap, "m5 gpu: pipeline %s", KERNELS[k]);
    }
    return 0;
}

static int open_pool(M5Gpu *g, uint32_t slots, char *err, size_t cap) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    uint64_t offsets[2 * M5_MAX_BLOCKS];
    size_t bytes[2] = {0, 0};
    for (uint32_t b = 0; b < c->blocks; b++) {
        if (c->ffn[b] != 'E') continue;
        const M5Block *k = &m->b[b];
        g->moe_index[b] = g->n_moe;
        offsets[g->n_moe * 2] = (uint64_t)(k->ex_w1.data - m->map);
        offsets[g->n_moe * 2 + 1] = (uint64_t)(k->ex_w2.data - m->map);
        bytes[0] = (size_t)k->ex_w1.rows * (k->ex_w1.cols / 32) * 17;
        bytes[1] = (size_t)k->ex_w2.rows * (k->ex_w2.cols / 32) * 17;
        g->n_moe++;
    }
    if (!slots) {   /* default: 26 GiB. A full 30-36 GiB pool (Qwen R5's budget) with the 5.2 GiB of dense
                     * weights raised the memory pressure to warn and stalled the GPU (12-18) */
        const double budget = 26.0 * (1 << 30);
        slots = (uint32_t)(budget / (double)(bytes[0] + bytes[1]));
    }
    if (slots > g->n_moe * c->experts) slots = g->n_moe * c->experts;
    g->fd = dup(m->g.fd);
    if (g->fd < 0) return fail(err, cap, "m5 gpu: cannot reopen the GGUF");
    fcntl(g->fd, F_NOCACHE, 1);                    /* the pool is the cache: no second copy in the page cache */
    g->pool = m5_pool_create(g->fd, offsets, g->n_moe, c->experts, bytes, slots);
    if (!g->pool) return fail(err, cap, "m5 gpu: cannot create a pool of %u experts", slots);
    for (int r = 0; r < 2; r++) {
        size_t len;
        void *p = m5_pool_region(g->pool, r, &len);
        g->pool_buf[r] = [g->dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (!g->pool_buf[r]) return fail(err, cap, "m5 gpu: cannot wrap the expert pool");
    }
    return 0;
}

/* After open, the free slots fill with experts spread evenly over the MoE layers (4 at a time, so
 * a decode that needs the pool waits at most one such read), until the pool is full: the first
 * replies then read few experts from the SSD. */
static void *warm_pool(void *arg) {
    M5Gpu *g = arg;
    const uint32_t E = g->m->c.experts, slots = m5_pool_slots(g->pool);
    for (uint32_t e = 0; e < E && !g->warm_stop; e += 4)
        for (uint32_t l = 0; l < g->n_moe && !g->warm_stop; l++) {
            if (m5_pool_used(g->pool) >= slots) return NULL;
            m5_pool_warm(g->pool, l, e, 4);
        }
    return NULL;
}

int m5_gpu_open(M5Gpu **out, const M5Model *m, const char *kernels, uint32_t n_ctx, uint32_t pool_slots,
                char *err, size_t cap) {
    @autoreleasepool {
        *out = NULL;
        M5Gpu *g = calloc(1, sizeof *g);
        if (!g) return fail(err, cap, "m5 gpu: out of memory");
        g->m = m;
        g->fd = -1;
        g->n_ctx = n_ctx;
        const M5Config *c = &m->c;
        g->dev = MTLCreateSystemDefaultDevice();
        g->queue = [g->dev newCommandQueue];
        if (compile(g, kernels, err, cap) || load_dense(g, err, cap) || open_pool(g, pool_slots, err, cap)) {
            m5_gpu_close(g);
            return -1;
        }
        const uint32_t D = c->hidden, H = c->gdp_heads;
        g->channels = H * c->gdp_dk + c->gdp_steps * H * (c->gdp_dk + c->gdp_dv);
        size_t top = 0;
        g->a_streams = region(&top, (size_t)c->streams * D);
        g->a_cur = region(&top, D);
        g->a_short = region(&top, D);
        g->a_upd = region(&top, D);
        g->a_qkv = region(&top, g->channels);
        g->a_mixed = region(&top, g->channels);
        g->a_y = region(&top, (size_t)H * c->gdp_dv);
        g->a_gate = region(&top, (size_t)H * c->gdp_dv);
        g->a_decay = region(&top, H);
        g->a_beta = region(&top, (size_t)c->gdp_steps * H);
        g->a_q = region(&top, (size_t)c->heads * c->head_dim);
        g->a_o = region(&top, (size_t)c->heads * c->head_dim);
        g->a_tmp = region(&top, 1024);
        g->a_h = region(&top, c->ffn_hidden > c->expert_hidden ? c->ffn_hidden : c->expert_hidden);
        g->a_logit_e = region(&top, c->experts);
        g->a_lat = region(&top, c->latent);
        g->a_eh = region(&top, (size_t)c->used * c->expert_hidden);
        g->a_ey = region(&top, (size_t)c->used * c->latent);
        g->a_acc = region(&top, c->latent);
        g->a_logits = region(&top, c->vocab);
        g->a_trace = region(&top, (size_t)c->blocks * c->streams * D);
        g->act = [g->dev newBufferWithLength:top * sizeof(float) options:MTLResourceStorageModeShared];
        size_t pt = 0;
        const size_t T = TMAX, U = c->used;
        g->p_streams = region(&pt, T * c->streams * D);
        g->p_cur = region(&pt, T * D);
        g->p_short = region(&pt, T * D);
        g->p_upd = region(&pt, T * D);
        g->p_qkv = region(&pt, T * g->channels);
        g->p_mixed = region(&pt, T * g->channels);
        g->p_y = region(&pt, T * H * c->gdp_dv);
        g->p_gate = region(&pt, T * H * c->gdp_dv);
        g->p_decay = region(&pt, T * H);
        g->p_beta = region(&pt, T * c->gdp_steps * H);
        g->p_q = region(&pt, T * c->heads * c->head_dim);
        g->p_o = region(&pt, T * c->heads * c->head_dim);
        g->p_tmp = region(&pt, T * c->dsa_dim);
        g->p_h = region(&pt, T * (c->ffn_hidden > c->expert_hidden ? c->ffn_hidden : c->expert_hidden));
        g->p_logit_e = region(&pt, T * c->experts);
        g->p_lat = region(&pt, T * c->latent);
        g->p_eh = region(&pt, T * U * c->expert_hidden);
        g->p_ey = region(&pt, T * U * c->latent);
        g->p_acc = region(&pt, T * c->latent);
        g->p_xn = region(&pt, T * D);
        g->p_qi = region(&pt, T * c->dsa_heads * c->dsa_dim);
        g->p_iw = region(&pt, T * c->dsa_heads);
        g->pact = [g->dev newBufferWithLength:pt * sizeof(float) options:MTLResourceStorageModePrivate];
        g->ptok = [g->dev newBufferWithLength:T * sizeof(int32_t) options:MTLResourceStorageModeShared];
        g->proutes = [g->dev newBufferWithLength:(size_t)g->n_moe * T * U * 8 options:MTLResourceStorageModeShared];
        g->pgroups = [g->dev newBufferWithLength:(size_t)g->n_moe * T * U * 3 * 4 options:MTLResourceStorageModeShared];
        g->ppairs = [g->dev newBufferWithLength:(size_t)g->n_moe * T * U * 4 options:MTLResourceStorageModeShared];
        g->pgrid = [g->dev newBufferWithLength:(size_t)g->n_moe * 6 * 4 options:MTLResourceStorageModeShared];
        g->scores = [g->dev newBufferWithLength:T * n_ctx * sizeof(float) options:MTLResourceStorageModePrivate];
        g->sel = [g->dev newBufferWithLength:T * c->dsa_topk * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        size_t st = 0, kv = 0;
        for (uint32_t b = 0; b < c->blocks; b++) {
            if (c->mixer[b] == 'M') {
                g->conv_off[b] = region(&st, (size_t)(c->gdp_conv - 1) * g->channels);
                g->st_off[b] = region(&st, (size_t)H * c->gdp_dv * c->gdp_dk);
            } else {
                g->k_off[b] = region(&kv, (size_t)n_ctx * c->head_dim);
                g->v_off[b] = region(&kv, (size_t)n_ctx * c->head_dim);
                g->ik_off[b] = region(&kv, (size_t)n_ctx * c->dsa_dim);
            }
        }
        g->state = [g->dev newBufferWithLength:st * sizeof(float) options:MTLResourceStorageModeShared];
        g->kv = [g->dev newBufferWithLength:(kv ? kv : 64) * sizeof(float) options:MTLResourceStorageModePrivate];
        g->table = [g->dev newBufferWithLength:(size_t)g->n_moe * c->used * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g->routes = [g->dev newBufferWithLength:(size_t)g->n_moe * c->used * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        g->ids_host = [g->dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        g->event = [g->dev newSharedEvent];
        if (!g->act || !g->state || !g->kv || !g->table || !g->routes || !g->event || !g->pact || !g->ptok ||
            !g->proutes || !g->pgroups || !g->ppairs || !g->pgrid || !g->scores || !g->sel) {
            m5_gpu_close(g);
            return fail(err, cap, "m5 gpu: cannot allocate the state for %u positions", n_ctx);
        }
        m5_gpu_reset(g);
        if (!getenv("PICOFORGE_M5_NO_WARM") && pthread_create(&g->warm, NULL, warm_pool, g) == 0) g->warm_running = 1;
        *out = g;
        return 0;
    }
}

void m5_gpu_close(M5Gpu *g) {
    if (!g) return;
    if (g->warm_running) { g->warm_stop = 1; pthread_join(g->warm, NULL); }
    @autoreleasepool {
        for (int k = 0; k < K_COUNT; k++) g->pso[k] = nil;
        g->dense = g->act = g->state = g->kv = g->table = g->routes = g->ids_host = nil;
        g->pact = g->ptok = g->proutes = g->pgroups = g->ppairs = g->pgrid = g->scores = g->sel = nil;
        g->pool_buf[0] = g->pool_buf[1] = nil;
        g->event = nil;
        g->queue = nil;
        g->dev = nil;
    }
    m5_pool_destroy(g->pool);
    if (g->fd >= 0) close(g->fd);
    free(g->dense_off);
    free(g);
}

void m5_gpu_reset(M5Gpu *g) {
    memset(g->state.contents, 0, g->state.length);
    g->pos = 0;
}

uint32_t m5_gpu_pos(const M5Gpu *g) { return g->pos; }
M5PoolStats m5_gpu_pool_stats(const M5Gpu *g) { return m5_pool_stats(g->pool); }
uint32_t m5_gpu_pool_slots(const M5Gpu *g) { return m5_pool_slots(g->pool); }
double m5_gpu_last_seconds(const M5Gpu *g) { return g->last_seconds; }

/* ---------------------------------------------------------------- encoding helpers */

typedef struct { M5Gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; } Enc;

static Buf A(M5Gpu *g, size_t floats) { return (Buf){g->act, floats * sizeof(float)}; }
static void bind(Enc *E, Buf b, NSUInteger i) { [E->e setBuffer:b.b offset:b.off atIndex:i]; }
static void args(Enc *E, const void *p, size_t n, NSUInteger i) { [E->e setBytes:p length:n atIndex:i]; }
static void grid(Enc *E, int k, MTLSize tgs, NSUInteger threads) {
    [E->e setComputePipelineState:E->g->pso[k]];
    [E->e dispatchThreadgroups:tgs threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}
static void threads(Enc *E, int k, NSUInteger n) {
    [E->e setComputePipelineState:E->g->pso[k]];
    [E->e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(n < 256 ? n : 256, 1, 1)];
}

/* y (+)= act(W x), W Q8_0 or F32 */
static void mv(Enc *E, const M5Mat *w, Buf x, Buf y, uint32_t act, uint32_t accumulate) {
    MvArgs a = {w->rows, w->cols, act, accumulate, E->g->m->c.clamp};
    bind(E, W(E->g, w->data), 0); bind(E, x, 1); bind(E, y, 2); args(E, &a, sizeof a, 3);
    if (w->type == 8) grid(E, K_MV_Q8, MTLSizeMake((w->rows + 7) / 8, 1, 1), 128);
    else grid(E, K_MV_F32, MTLSizeMake((w->rows + 3) / 4, 1, 1), 128);
}

static void read_norm(Enc *E, const float *r, const float *norm, Buf out, const float *r2, const float *norm2, Buf out2) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, g->m->c.streams, g->m->c.eps, r2 != NULL};
    bind(E, A(g, g->a_streams), 0); bind(E, W(g, r), 1); bind(E, W(g, norm), 2); bind(E, out, 3);
    bind(E, W(g, r2 ? r2 : r), 4); bind(E, W(g, norm2 ? norm2 : norm), 5); bind(E, r2 ? out2 : out, 6);
    args(E, &a, sizeof a, 7);
    grid(E, K_READ, MTLSizeMake(1, 1, 1), 1024);
}

static void write_streams(Enc *E, const M5Conn *c) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, g->m->c.streams, 0, 0};
    bind(E, A(g, g->a_streams), 0); bind(E, W(g, c->retain), 1); bind(E, W(g, c->write), 2); bind(E, A(g, g->a_upd), 3);
    args(E, &a, sizeof a, 4);
    threads(E, K_WRITE, g->m->c.hidden);
}

static void new_encoder(Enc *E) {
    if (E->e) [E->e endEncoding];
    E->e = [E->cb computeCommandEncoder];
}

/* ---------------------------------------------------------------- mixers */

static void select_positions(Enc *E, uint32_t b, Buf x, uint32_t T);

static void enc_gdp(Enc *E, uint32_t b) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t H = c->gdp_heads, dq = H * c->gdp_dk, dk = c->gdp_steps * H * c->gdp_dk;
    GdpArgs ga = {H, c->gdp_dk, c->gdp_dv, c->gdp_steps, c->gdp_conv, g->channels, c->eps, 0};
    Buf cur = A(g, g->a_cur);
    mv(E, &k->gq, cur, A(g, g->a_qkv), 0, 0);
    mv(E, &k->gk, cur, A(g, g->a_qkv + dq), 0, 0);
    mv(E, &k->gv, cur, A(g, g->a_qkv + dq + dk), 0, 0);
    mv(E, &k->gdecay, cur, A(g, g->a_decay), 0, 0);
    mv(E, &k->gbeta, cur, A(g, g->a_beta), 0, 0);
    mv(E, &k->ggate, cur, A(g, g->a_gate), 0, 0);
    bind(E, A(g, g->a_qkv), 0); bind(E, (Buf){g->state, g->conv_off[b] * 4}, 1); bind(E, W(g, k->conv), 2);
    bind(E, A(g, g->a_mixed), 3); args(E, &ga, sizeof ga, 4);
    threads(E, K_CONV, g->channels);
    bind(E, A(g, g->a_mixed), 0); args(E, &ga, sizeof ga, 1);
    grid(E, K_QKNORM, MTLSizeMake(H + c->gdp_steps * H, 1, 1), 32);
    bind(E, A(g, g->a_mixed), 0); bind(E, (Buf){g->state, g->st_off[b] * 4}, 1); bind(E, A(g, g->a_decay), 2);
    bind(E, A(g, g->a_beta), 3); bind(E, W(g, k->a_log), 4); bind(E, W(g, k->dt_bias), 5); bind(E, A(g, g->a_y), 6);
    args(E, &ga, sizeof ga, 7);
    grid(E, K_SCAN, MTLSizeMake(c->gdp_dv / 4, H, 1), 128);
    bind(E, A(g, g->a_y), 0); bind(E, A(g, g->a_gate), 1); bind(E, W(g, k->o_norm), 2); args(E, &ga, sizeof ga, 3);
    grid(E, K_GOUT, MTLSizeMake(H, 1, 1), 32);
    mv(E, &k->go, A(g, g->a_y), A(g, g->a_upd), 0, 0);
}

static void enc_attention(Enc *E, uint32_t b) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t hd = c->head_dim;
    Buf cur = A(g, g->a_cur);
    mv(E, &k->aq, cur, A(g, g->a_q), 0, 0);
    mv(E, &k->ak, cur, (Buf){g->kv, (g->k_off[b] + (size_t)g->pos * hd) * 4}, 0, 0);
    mv(E, &k->av, cur, (Buf){g->kv, (g->v_off[b] + (size_t)g->pos * hd) * 4}, 0, 0);
    mv(E, &k->ik, cur, A(g, g->a_tmp), 0, 0);
    VecArgs la = {c->dsa_dim, 1, c->dsa_eps, 0};
    bind(E, A(g, g->a_tmp), 0); bind(E, W(g, k->ik_norm_w), 1); bind(E, W(g, k->ik_norm_b), 2);
    bind(E, (Buf){g->kv, (g->ik_off[b] + (size_t)g->pos * c->dsa_dim) * 4}, 3); args(E, &la, sizeof la, 4);
    grid(E, K_LNORM, MTLSizeMake(1, 1, 1), 128);
    if (g->pos + 1 > c->dsa_topk) {               /* the indexer's top_k positions only */
        select_positions(E, b, A(g, g->a_cur), 1);
        AttArgs sa = {c->heads, hd, c->dsa_topk, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
        bind(E, A(g, g->a_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4}, 2);
        bind(E, A(g, g->a_o), 3); bind(E, (Buf){g->sel, 0}, 4); args(E, &sa, sizeof sa, 5);
        grid(E, K_ATTEND_SEL, MTLSizeMake(c->heads, 1, 1), 512);
    } else {
        AttArgs aa = {c->heads, hd, g->pos + 1, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
        bind(E, A(g, g->a_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4}, 2);
        bind(E, A(g, g->a_o), 3); bind(E, A(g, g->a_tmp), 4); args(E, &aa, sizeof aa, 5);
        grid(E, K_ATTEND, MTLSizeMake(c->heads, 1, 1), 512);
    }
    mv(E, &k->ao, A(g, g->a_o), A(g, g->a_upd), 0, 0);
}

/* ---------------------------------------------------------------- token */

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

int m5_gpu_token(M5Gpu *g, int32_t token, float *logits, float *trace, int32_t *greedy, char *err, size_t cap) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    if (g->pos >= g->n_ctx) return fail(err, cap, "m5 gpu: context full (%u)", g->n_ctx);
    @autoreleasepool {
        const uint32_t D = c->hidden, S = c->streams, U = c->used;
        ((int32_t *)g->ids_host.contents)[0] = token;
        Enc E = {g, [g->queue commandBuffer], nil};
        new_encoder(&E);
        VecArgs ea = {D, S, 0, 0};
        bind(&E, W(g, m->embed.data), 0); bind(&E, (Buf){g->ids_host, 0}, 1); bind(&E, A(g, g->a_streams), 2);
        args(&E, &ea, sizeof ea, 3);
        threads(&E, K_EMBED, D);
        const uint64_t base = g->event_value;
        for (uint32_t b = 0; b < c->blocks; b++) {
            const M5Block *k = &m->b[b];
            const uint32_t l = g->moe_index[b];
            if (c->ffn[b] == 'E') {
                read_norm(&E, k->attn_conn.read, k->attn_norm, A(g, g->a_cur), k->sc_read, k->sc_norm, A(g, g->a_short));
                mv(&E, &k->router, A(g, g->a_short), A(g, g->a_logit_e), 0, 0);
                RouteArgs ra = {c->experts, U, (uint32_t)c->normalize_weights, (uint32_t)c->bias_on_logits, c->routed_scale, {0}};
                bind(&E, A(g, g->a_logit_e), 0); bind(&E, W(g, k->router_bias), 1);
                bind(&E, (Buf){g->routes, (size_t)l * U * 8}, 2); bind(&E, (Buf){g->routes, (size_t)l * U * 8 + U * 4}, 3);
                args(&E, &ra, sizeof ra, 4);
                grid(&E, K_ROUTE, MTLSizeMake(1, 1, 1), c->experts);
                [E.e endEncoding];
                E.e = nil;
                [E.cb encodeSignalEvent:g->event value:base + 2 * l + 1];
                new_encoder(&E);
            } else {
                read_norm(&E, k->attn_conn.read, k->attn_norm, A(g, g->a_cur), NULL, NULL, A(g, g->a_cur));
            }
            if (c->mixer[b] == 'M') enc_gdp(&E, b); else enc_attention(&E, b);
            write_streams(&E, &k->attn_conn);
            if (c->ffn[b]) read_norm(&E, k->ffn_conn.read, k->ffn_norm, A(g, g->a_cur), NULL, NULL, A(g, g->a_cur));
            if (c->ffn[b] == '-') {
                mv(&E, &k->w1, A(g, g->a_cur), A(g, g->a_h), 1, 0);
                mv(&E, &k->w2, A(g, g->a_h), A(g, g->a_upd), 0, 0);
            } else if (c->ffn[b] == 'E') {
                mv(&E, &k->sh_w1, A(g, g->a_cur), A(g, g->a_h), 1, 0);
                mv(&E, &k->sh_w2, A(g, g->a_h), A(g, g->a_upd), 0, 0);
                mv(&E, &k->lat_down, A(g, g->a_short), A(g, g->a_lat), 0, 0);
                [E.e endEncoding];
                E.e = nil;
                [E.cb encodeWaitForEvent:g->event value:base + 2 * l + 2];
                new_encoder(&E);
                ExpArgs xa = {k->ex_w1.rows, k->ex_w1.cols, U, l * U, c->clamp, 1, {0}};
                bind(&E, (Buf){g->pool_buf[0], 0}, 0); bind(&E, A(g, g->a_lat), 1); bind(&E, A(g, g->a_eh), 2);
                bind(&E, (Buf){g->routes, (size_t)l * U * 8}, 3); bind(&E, (Buf){g->table, 0}, 4); args(&E, &xa, sizeof xa, 5);
                grid(&E, K_EUP, MTLSizeMake(k->ex_w1.rows / 16, U, 1), 128);
                ExpArgs ya = {k->ex_w2.rows, k->ex_w2.cols, U, l * U, c->clamp, 0, {0}};
                bind(&E, (Buf){g->pool_buf[1], 0}, 0); bind(&E, A(g, g->a_eh), 1); bind(&E, A(g, g->a_ey), 2);
                bind(&E, (Buf){g->routes, (size_t)l * U * 8}, 3); bind(&E, (Buf){g->table, 0}, 4);
                bind(&E, (Buf){g->routes, (size_t)l * U * 8 + U * 4}, 5); args(&E, &ya, sizeof ya, 6);
                grid(&E, K_EDOWN, MTLSizeMake(k->ex_w2.rows / 16, U, 1), 128);
                VecArgs sa = {c->latent, U, c->eps, 0};
                bind(&E, A(g, g->a_ey), 0); bind(&E, W(g, k->lat_norm), 1); bind(&E, A(g, g->a_acc), 2); args(&E, &sa, sizeof sa, 3);
                grid(&E, K_ESUM, MTLSizeMake(1, 1, 1), 256);
                mv(&E, &k->lat_up, A(g, g->a_acc), A(g, g->a_upd), 0, 1);
            }
            if (c->ffn[b]) write_streams(&E, &k->ffn_conn);
            if (trace) {
                [E.e endEncoding];
                id<MTLBlitCommandEncoder> bl = [E.cb blitCommandEncoder];
                [bl copyFromBuffer:g->act sourceOffset:g->a_streams * 4 toBuffer:g->act
                 destinationOffset:(g->a_trace + (size_t)b * S * D) * 4 size:(size_t)S * D * 4];
                [bl endEncoding];
                E.e = [E.cb computeCommandEncoder];
            }
        }
        read_norm(&E, m->output_read, m->output_norm, A(g, g->a_cur), NULL, NULL, A(g, g->a_cur));
        mv(&E, &m->output, A(g, g->a_cur), A(g, g->a_logits), 0, 0);
        VecArgs aa = {c->vocab, 0, 0, 0};
        bind(&E, A(g, g->a_logits), 0); bind(&E, (Buf){g->ids_host, 16}, 1); args(&E, &aa, sizeof aa, 2);
        grid(&E, K_ARGMAX, MTLSizeMake(1, 1, 1), 1024);
        [E.e endEncoding];
        [E.cb commit];
        /* the host side of every MoE block: wait for its router, make its experts resident */
        uint32_t pinned[M5_MAX_BLOCKS * 16];
        size_t n_pinned = 0;
        int bad = 0;
        const int32_t *routes = g->routes.contents;
        uint32_t *table = g->table.contents;
        for (uint32_t l = 0; l < g->n_moe && !bad; l++) {
            const uint64_t ready = base + 2 * l + 1, t0 = now_ns();
            while (g->event.signaledValue < ready) {
                if (E.cb.status >= MTLCommandBufferStatusCompleted || now_ns() - t0 > 4000000000ull) { bad = 1; break; }
            }
            if (bad) break;
            const int32_t *ids = routes + (size_t)l * U * 2;
            if (m5_pool_acquire(g->pool, l, ids, U, table + (size_t)l * U)) { bad = 2; break; }
            memcpy(pinned + n_pinned, table + (size_t)l * U, U * sizeof(uint32_t));
            n_pinned += U;
            g->event.signaledValue = base + 2 * l + 2;
        }
        if (bad) g->event.signaledValue = base + 2 * g->n_moe + 2;   /* let the GPU finish */
        [E.cb waitUntilCompleted];
        m5_pool_release(g->pool, pinned, n_pinned);
        g->event_value = base + 2 * g->n_moe + 2;
        if (bad) return fail(err, cap, bad == 1 ? "m5 gpu: router event never came" : "m5 gpu: expert pool read failed");
        if (E.cb.error) return fail(err, cap, "m5 gpu: %s", E.cb.error.localizedDescription.UTF8String);
        g->last_seconds = E.cb.GPUEndTime - E.cb.GPUStartTime;
        const float *act = g->act.contents;
        if (logits) memcpy(logits, act + g->a_logits, (size_t)c->vocab * sizeof(float));
        if (trace) memcpy(trace, act + g->a_trace, (size_t)c->blocks * S * D * sizeof(float));
        if (greedy) *greedy = ((const int32_t *)g->ids_host.contents)[4];
        g->pos++;
        return 0;
    }
}

/* ================================================================== prefill */

static Buf P(M5Gpu *g, size_t floats) { return (Buf){g->pact, floats * sizeof(float)}; }

/* Y (+)= act(X W^T) for T token rows; ldx, ldy in floats. */
static void mm(Enc *E, const M5Mat *w, Buf x, uint32_t ldx, Buf y, uint32_t ldy, uint32_t T, uint32_t act, uint32_t accumulate) {
    MmArgs a = {w->rows, w->cols, T, act, accumulate, E->g->m->c.clamp, ldx, ldy};
    bind(E, W(E->g, w->data), 0); bind(E, x, 1); bind(E, y, 2); args(E, &a, sizeof a, 3);
    if (w->type == 8) grid(E, K_MM_Q8, MTLSizeMake((w->rows + 31) / 32, (T + 31) / 32, 1), 128);
    else grid(E, K_MM_F32, MTLSizeMake((w->rows + 3) / 4, T, 1), 128);
}

static void read_t(Enc *E, uint32_t T, const float *r, const float *norm, Buf out, const float *r2, const float *norm2, Buf out2) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, g->m->c.streams, g->m->c.eps, r2 != NULL};
    bind(E, P(g, g->p_streams), 0); bind(E, W(g, r), 1); bind(E, W(g, norm), 2); bind(E, out, 3);
    bind(E, W(g, r2 ? r2 : r), 4); bind(E, W(g, norm2 ? norm2 : norm), 5); bind(E, r2 ? out2 : out, 6);
    args(E, &a, sizeof a, 7);
    grid(E, K_READ_T, MTLSizeMake(T, 1, 1), 1024);
}

static void write_t(Enc *E, uint32_t T, const M5Conn *c) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, g->m->c.streams, 0, 0};
    bind(E, P(g, g->p_streams), 0); bind(E, W(g, c->retain), 1); bind(E, W(g, c->write), 2); bind(E, P(g, g->p_upd), 3);
    args(E, &a, sizeof a, 4);
    [E->e setComputePipelineState:g->pso[K_WRITE_T]];
    [E->e dispatchThreads:MTLSizeMake(g->m->c.hidden, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gdp_t(Enc *E, uint32_t b, uint32_t T) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t H = c->gdp_heads, C = g->channels, D = c->hidden, dq = H * c->gdp_dk, dk = c->gdp_steps * H * c->gdp_dk;
    GdpArgs ga = {H, c->gdp_dk, c->gdp_dv, c->gdp_steps, c->gdp_conv, C, c->eps, T};
    Buf cur = P(g, g->p_cur);
    mm(E, &k->gq, cur, D, P(g, g->p_qkv), C, T, 0, 0);
    mm(E, &k->gk, cur, D, P(g, g->p_qkv + dq), C, T, 0, 0);
    mm(E, &k->gv, cur, D, P(g, g->p_qkv + dq + dk), C, T, 0, 0);
    mm(E, &k->gdecay, cur, D, P(g, g->p_decay), H, T, 0, 0);
    mm(E, &k->gbeta, cur, D, P(g, g->p_beta), c->gdp_steps * H, T, 0, 0);
    mm(E, &k->ggate, cur, D, P(g, g->p_gate), H * c->gdp_dv, T, 0, 0);
    bind(E, P(g, g->p_qkv), 0); bind(E, (Buf){g->state, g->conv_off[b] * 4}, 1); bind(E, W(g, k->conv), 2);
    bind(E, P(g, g->p_mixed), 3); args(E, &ga, sizeof ga, 4);
    threads(E, K_CONV_T, C);
    bind(E, P(g, g->p_mixed), 0); args(E, &ga, sizeof ga, 1);
    grid(E, K_QKNORM_T, MTLSizeMake(H + c->gdp_steps * H, T, 1), 32);
    bind(E, P(g, g->p_mixed), 0); bind(E, (Buf){g->state, g->st_off[b] * 4}, 1); bind(E, P(g, g->p_decay), 2);
    bind(E, P(g, g->p_beta), 3); bind(E, W(g, k->a_log), 4); bind(E, W(g, k->dt_bias), 5); bind(E, P(g, g->p_y), 6);
    args(E, &ga, sizeof ga, 7);
    grid(E, K_SCAN_T, MTLSizeMake(c->gdp_dv / 4, H, 1), 128);
    bind(E, P(g, g->p_y), 0); bind(E, P(g, g->p_gate), 1); bind(E, W(g, k->o_norm), 2); args(E, &ga, sizeof ga, 3);
    grid(E, K_GOUT_T, MTLSizeMake(H, T, 1), 32);
    mm(E, &k->go, P(g, g->p_y), H * c->gdp_dv, P(g, g->p_upd), D, T, 0, 0);
}

static void attention_t(Enc *E, uint32_t b, uint32_t T) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t hd = c->head_dim, D = c->hidden, Q = c->heads * hd;
    Buf cur = P(g, g->p_cur);
    mm(E, &k->aq, cur, D, P(g, g->p_q), Q, T, 0, 0);
    mm(E, &k->ak, cur, D, (Buf){g->kv, (g->k_off[b] + (size_t)g->pos * hd) * 4}, hd, T, 0, 0);
    mm(E, &k->av, cur, D, (Buf){g->kv, (g->v_off[b] + (size_t)g->pos * hd) * 4}, hd, T, 0, 0);
    mm(E, &k->ik, cur, D, P(g, g->p_tmp), c->dsa_dim, T, 0, 0);
    VecArgs la = {c->dsa_dim, 1, c->dsa_eps, 0};
    bind(E, P(g, g->p_tmp), 0); bind(E, W(g, k->ik_norm_w), 1); bind(E, W(g, k->ik_norm_b), 2);
    bind(E, (Buf){g->kv, (g->ik_off[b] + (size_t)g->pos * c->dsa_dim) * 4}, 3); args(E, &la, sizeof la, 4);
    grid(E, K_LNORM_T, MTLSizeMake(T, 1, 1), 128);
    if (g->pos + 1 > c->dsa_topk) {               /* the whole command is past top_k (prefill splits there) */
        select_positions(E, b, cur, T);
        AttArgs sa = {c->heads, hd, c->dsa_topk, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
        bind(E, P(g, g->p_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4}, 2);
        bind(E, P(g, g->p_o), 3); bind(E, (Buf){g->sel, 0}, 4); args(E, &sa, sizeof sa, 5);
        grid(E, K_ATTEND_SEL, MTLSizeMake(c->heads, T, 1), 512);
    } else {
        AttArgs aa = {c->heads, hd, 0, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
        bind(E, P(g, g->p_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4}, 2);
        bind(E, P(g, g->p_o), 3); args(E, &aa, sizeof aa, 4);
        grid(E, K_ATTEND_T, MTLSizeMake(c->heads, T, 1), 512);
    }
    mm(E, &k->ao, P(g, g->p_o), Q, P(g, g->p_upd), D, T, 0, 0);
}

static int cmp_u32(const void *a, const void *b) {
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

/* The host side of one MoE layer of a prefill command: the distinct experts of its T * used routes
 * made resident, grouped with the pairs routed to each, and the grids of the grouped kernels. */
static int group_layer(M5Gpu *g, uint32_t l, uint32_t T, uint32_t *slots_out, size_t *n_slots) {
    const M5Config *c = &g->m->c;
    const uint32_t U = c->used, n = T * U;
    const int32_t *ids = (const int32_t *)g->proutes.contents + (size_t)l * TMAX * U * 2;
    uint32_t *key = malloc(n * sizeof(uint32_t)), *uniq_slot = malloc(n * sizeof(uint32_t));
    int32_t *uniq = malloc(n * sizeof(int32_t));
    if (!key || !uniq || !uniq_slot) { free(key); free(uniq); free(uniq_slot); return -1; }
    for (uint32_t i = 0; i < n; i++) key[i] = (uint32_t)ids[i] << 16 | i;    /* expert, then pair */
    qsort(key, n, sizeof *key, cmp_u32);
    uint32_t nu = 0;
    for (uint32_t i = 0; i < n; i++)
        if (!i || key[i] >> 16 != key[i - 1] >> 16) uniq[nu++] = (int32_t)(key[i] >> 16);
    if (m5_pool_acquire(g->pool, l, uniq, nu, uniq_slot)) { free(key); free(uniq); free(uniq_slot); return -1; }
    uint32_t *groups = (uint32_t *)g->pgroups.contents + (size_t)l * TMAX * U * 3;
    uint32_t *pairs = (uint32_t *)g->ppairs.contents + (size_t)l * TMAX * U;
    uint32_t gi = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!i || key[i] >> 16 != key[i - 1] >> 16) {
            groups[gi * 3] = uniq_slot[gi];
            groups[gi * 3 + 1] = i;
            groups[gi * 3 + 2] = 0;
            gi++;
        }
        groups[(gi - 1) * 3 + 2]++;
        pairs[i] = key[i] & 0xffffu;
    }
    uint32_t *grid3 = (uint32_t *)g->pgrid.contents + (size_t)l * 6;
    const M5Block *k = NULL;
    for (uint32_t b = 0; b < c->blocks; b++) if (c->ffn[b] == 'E' && g->moe_index[b] == l) k = &g->m->b[b];
    grid3[0] = k->ex_w1.rows / 4; grid3[1] = nu; grid3[2] = 1;
    grid3[3] = k->ex_w2.rows / 4; grid3[4] = nu; grid3[5] = 1;
    memcpy(slots_out, uniq_slot, nu * sizeof(uint32_t));
    *n_slots = nu;
    free(key); free(uniq); free(uniq_slot);
    return 0;
}

static int prefill_chunk(M5Gpu *g, const int32_t *tokens, uint32_t T, float *logits, int32_t *greedy, char *err, size_t cap) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    const uint32_t D = c->hidden, S = c->streams, U = c->used;
    memcpy(g->ptok.contents, tokens, T * sizeof(int32_t));
    Enc E = {g, [g->queue commandBuffer], nil};
    new_encoder(&E);
    VecArgs ea = {D, S, 0, 0};
    bind(&E, W(g, m->embed.data), 0); bind(&E, (Buf){g->ptok, 0}, 1); bind(&E, P(g, g->p_streams), 2);
    args(&E, &ea, sizeof ea, 3);
    [E.e setComputePipelineState:g->pso[K_EMBED_T]];
    [E.e dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    const uint64_t base = g->event_value;
    for (uint32_t b = 0; b < c->blocks; b++) {
        const M5Block *k = &m->b[b];
        const uint32_t l = g->moe_index[b];
        if (c->ffn[b] == 'E') {
            read_t(&E, T, k->attn_conn.read, k->attn_norm, P(g, g->p_cur), k->sc_read, k->sc_norm, P(g, g->p_short));
            mm(&E, &k->router, P(g, g->p_short), D, P(g, g->p_logit_e), c->experts, T, 0, 0);
            RouteArgs ra = {c->experts, U, (uint32_t)c->normalize_weights, (uint32_t)c->bias_on_logits, c->routed_scale, {0}};
            const size_t at = (size_t)l * TMAX * U * 8;
            bind(&E, P(g, g->p_logit_e), 0); bind(&E, W(g, k->router_bias), 1);
            bind(&E, (Buf){g->proutes, at}, 2); bind(&E, (Buf){g->proutes, at + (size_t)TMAX * U * 4}, 3);
            args(&E, &ra, sizeof ra, 4);
            grid(&E, K_ROUTE_T, MTLSizeMake(T, 1, 1), c->experts);
            [E.e endEncoding];
            E.e = nil;
            [E.cb encodeSignalEvent:g->event value:base + 2 * l + 1];
            new_encoder(&E);
        } else {
            read_t(&E, T, k->attn_conn.read, k->attn_norm, P(g, g->p_cur), NULL, NULL, P(g, g->p_cur));
        }
        if (c->mixer[b] == 'M') gdp_t(&E, b, T); else attention_t(&E, b, T);
        write_t(&E, T, &k->attn_conn);
        if (c->ffn[b]) read_t(&E, T, k->ffn_conn.read, k->ffn_norm, P(g, g->p_cur), NULL, NULL, P(g, g->p_cur));
        if (c->ffn[b] == '-') {
            mm(&E, &k->w1, P(g, g->p_cur), D, P(g, g->p_h), c->ffn_hidden, T, 1, 0);
            mm(&E, &k->w2, P(g, g->p_h), c->ffn_hidden, P(g, g->p_upd), D, T, 0, 0);
        } else if (c->ffn[b] == 'E') {
            const uint32_t F = c->expert_hidden, Lt = c->latent;
            mm(&E, &k->sh_w1, P(g, g->p_cur), D, P(g, g->p_h), F, T, 1, 0);
            mm(&E, &k->sh_w2, P(g, g->p_h), F, P(g, g->p_upd), D, T, 0, 0);
            mm(&E, &k->lat_down, P(g, g->p_short), D, P(g, g->p_lat), Lt, T, 0, 0);
            [E.e endEncoding];
            E.e = nil;
            [E.cb encodeWaitForEvent:g->event value:base + 2 * l + 2];
            new_encoder(&E);
            const size_t gat = (size_t)l * TMAX * U * 3 * 4, pat = (size_t)l * TMAX * U * 4, rat = (size_t)l * TMAX * U * 8;
            GroupArgs ua = {k->ex_w1.rows, k->ex_w1.cols, 0, U, c->clamp, 1, {0}};
            bind(&E, (Buf){g->pool_buf[0], 0}, 0); bind(&E, P(g, g->p_lat), 1); bind(&E, P(g, g->p_eh), 2);
            bind(&E, (Buf){g->pgroups, gat}, 3); bind(&E, (Buf){g->ppairs, pat}, 4); args(&E, &ua, sizeof ua, 5);
            [E.e setComputePipelineState:g->pso[K_EUP_G]];
            [E.e dispatchThreadgroupsWithIndirectBuffer:g->pgrid indirectBufferOffset:(size_t)l * 24 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            GroupArgs da = {k->ex_w2.rows, k->ex_w2.cols, 0, U, c->clamp, 0, {0}};
            bind(&E, (Buf){g->pool_buf[1], 0}, 0); bind(&E, P(g, g->p_eh), 1); bind(&E, P(g, g->p_ey), 2);
            bind(&E, (Buf){g->pgroups, gat}, 3); bind(&E, (Buf){g->ppairs, pat}, 4);
            bind(&E, (Buf){g->proutes, rat + (size_t)TMAX * U * 4}, 5); args(&E, &da, sizeof da, 6);
            [E.e setComputePipelineState:g->pso[K_EDOWN_G]];
            [E.e dispatchThreadgroupsWithIndirectBuffer:g->pgrid indirectBufferOffset:(size_t)l * 24 + 12 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            VecArgs sa = {Lt, U, c->eps, 0};
            bind(&E, P(g, g->p_ey), 0); bind(&E, W(g, k->lat_norm), 1); bind(&E, P(g, g->p_acc), 2); args(&E, &sa, sizeof sa, 3);
            grid(&E, K_ESUM_T, MTLSizeMake(T, 1, 1), 256);
            mm(&E, &k->lat_up, P(g, g->p_acc), Lt, P(g, g->p_upd), D, T, 0, 1);
        }
        if (c->ffn[b]) write_t(&E, T, &k->ffn_conn);
    }
    /* the head on the last token only */
    {
        VecArgs a = {D, S, c->eps, 0};
        Buf st = P(g, g->p_streams + (size_t)(T - 1) * S * D);
        bind(&E, st, 0); bind(&E, W(g, m->output_read), 1); bind(&E, W(g, m->output_norm), 2); bind(&E, A(g, g->a_cur), 3);
        bind(&E, W(g, m->output_read), 4); bind(&E, W(g, m->output_norm), 5); bind(&E, A(g, g->a_cur), 6);
        args(&E, &a, sizeof a, 7);
        grid(&E, K_READ, MTLSizeMake(1, 1, 1), 1024);
        mv(&E, &m->output, A(g, g->a_cur), A(g, g->a_logits), 0, 0);
        VecArgs aa = {c->vocab, 0, 0, 0};
        bind(&E, A(g, g->a_logits), 0); bind(&E, (Buf){g->ids_host, 16}, 1); args(&E, &aa, sizeof aa, 2);
        grid(&E, K_ARGMAX, MTLSizeMake(1, 1, 1), 1024);
    }
    [E.e endEncoding];
    [E.cb commit];
    uint32_t *held = malloc((size_t)c->experts * sizeof(uint32_t)), *prev = malloc((size_t)c->experts * sizeof(uint32_t));
    size_t n_held = 0, n_prev = 0;
    int bad = held && prev ? 0 : 3;
    for (uint32_t l = 0; l < g->n_moe && !bad; l++) {
        const uint64_t ready = base + 2 * l + 1, t0 = now_ns();
        while (g->event.signaledValue < ready) {
            if (E.cb.status >= MTLCommandBufferStatusCompleted || now_ns() - t0 > 4000000000ull) { bad = 1; break; }
        }
        if (bad) break;
        /* the previous layer's experts are done (this signal follows them): unpin them */
        m5_pool_release(g->pool, prev, n_prev);
        if (group_layer(g, l, T, held, &n_held)) { bad = 2; break; }
        uint32_t *t = prev; prev = held; held = t;
        n_prev = n_held;
        g->event.signaledValue = base + 2 * l + 2;
    }
    if (bad) g->event.signaledValue = base + 2 * g->n_moe + 2;
    [E.cb waitUntilCompleted];
    if (prev) m5_pool_release(g->pool, prev, n_prev);
    free(held); free(prev);
    g->event_value = base + 2 * g->n_moe + 2;
    if (bad) return fail(err, cap, bad == 1 ? "m5 gpu: router event never came" : "m5 gpu: expert pool failed");
    if (E.cb.error) return fail(err, cap, "m5 gpu: %s", E.cb.error.localizedDescription.UTF8String);
    g->last_seconds = E.cb.GPUEndTime - E.cb.GPUStartTime;
    if (logits) memcpy(logits, (const float *)g->act.contents + g->a_logits, (size_t)c->vocab * sizeof(float));
    if (greedy) *greedy = ((const int32_t *)g->ids_host.contents)[4];
    g->pos += T;
    return 0;
}

int m5_gpu_prefill(M5Gpu *g, const int32_t *tokens, uint32_t n, float *logits, int32_t *greedy, char *err, size_t cap) {
    const M5Config *c = &g->m->c;
    if (g->pos + n > g->n_ctx) return fail(err, cap, "m5 gpu: context full (%u)", g->n_ctx);
    @autoreleasepool {
        for (uint32_t done = 0; done < n;) {
            uint32_t T = n - done < TMAX ? n - done : TMAX;
            /* a command is all dense or all sparse attention: split at position top_k */
            if (g->pos < c->dsa_topk && g->pos + T > c->dsa_topk) T = c->dsa_topk - g->pos;
            const int last = done + T == n;
            if (prefill_chunk(g, tokens + done, T, last ? logits : NULL, last ? greedy : NULL, err, cap)) return -1;
            done += T;
        }
    }
    return 0;
}

/* The indexer for T token rows of x (positions pos..pos+T-1, keys already in the cache): their
 * scores over every earlier position, then the top_k of each into sel. Uses the prefill regions
 * p_xn, p_qi, p_iw (T <= TMAX). */
static void select_positions(Enc *E, uint32_t b, Buf x, uint32_t T) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t D = c->hidden, ih = c->dsa_heads, id = c->dsa_dim;
    VecArgs la = {D, 1, c->dsa_eps, 0};
    bind(E, x, 0); bind(E, W(g, k->iq_norm_w), 1); bind(E, W(g, k->iq_norm_b), 2); bind(E, P(g, g->p_xn), 3);
    args(E, &la, sizeof la, 4);
    grid(E, K_LNORM_T, MTLSizeMake(T, 1, 1), 1024);
    mm(E, &k->iq, P(g, g->p_xn), D, P(g, g->p_qi), ih * id, T, 0, 0);
    mm(E, &k->iw, x, D, P(g, g->p_iw), ih, T, 0, 0);
    IdxArgs ia = {ih, id, T, g->pos, 1.0f / sqrtf((float)(id * ih)), c->dsa_topk, g->n_ctx, 0};
    bind(E, P(g, g->p_qi), 0); bind(E, P(g, g->p_iw), 1); bind(E, (Buf){g->kv, g->ik_off[b] * 4}, 2);
    bind(E, (Buf){g->scores, 0}, 3); args(E, &ia, sizeof ia, 4);
    [E->e setComputePipelineState:g->pso[K_IDX_SCORES]];
    [E->e dispatchThreads:MTLSizeMake(g->pos + T, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    bind(E, (Buf){g->scores, 0}, 0); bind(E, (Buf){g->sel, 0}, 1); args(E, &ia, sizeof ia, 2);
    grid(E, K_TOPK, MTLSizeMake(T, 1, 1), 1024);
}
