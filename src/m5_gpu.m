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

typedef struct { uint32_t rows, cols, act, accumulate; float clamp; } MvArgs;
typedef struct { uint32_t n, streams; float eps; uint32_t pad; } VecArgs;
typedef struct { uint32_t heads, dk, dv, steps, taps, channels; float eps; uint32_t pad; } GdpArgs;
typedef struct { uint32_t heads, dim, n, pos; float scale, eps; uint32_t idim, pad; } AttArgs;
typedef struct { uint32_t experts, used, normalize, bias_on_logits; float scale; uint32_t pad[3]; } RouteArgs;
typedef struct { uint32_t rows, cols, used, slot_base; float clamp; uint32_t act, pad[2]; } ExpArgs;

static const char *const KERNELS[] = {
    "m5_mv_q8", "m5_mv_f32", "m5_embed", "m5_read", "m5_write", "m5_gdp_conv", "m5_gdp_qk_norm",
    "m5_gdp_scan", "m5_gdp_out", "m5_layer_norm", "m5_attend", "m5_route", "m5_expert_up",
    "m5_expert_down", "m5_expert_sum", "m5_argmax"};
enum { K_MV_Q8, K_MV_F32, K_EMBED, K_READ, K_WRITE, K_CONV, K_QKNORM, K_SCAN, K_GOUT, K_LNORM, K_ATTEND,
       K_ROUTE, K_EUP, K_EDOWN, K_ESUM, K_ARGMAX, K_COUNT };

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
    id<MTLSharedEvent> event;
    uint64_t event_value;
    uint32_t moe_index[M5_MAX_BLOCKS], n_moe;    /* MoE block -> its pool layer */
    size_t conv_off[M5_MAX_BLOCKS], st_off[M5_MAX_BLOCKS], k_off[M5_MAX_BLOCKS], v_off[M5_MAX_BLOCKS], ik_off[M5_MAX_BLOCKS];
    /* activation regions (floats) */
    size_t a_streams, a_cur, a_short, a_upd, a_qkv, a_mixed, a_y, a_gate, a_decay, a_beta, a_q, a_o,
           a_tmp, a_h, a_logit_e, a_lat, a_eh, a_ey, a_acc, a_logits, a_trace;
    uint32_t n_ctx, pos, channels;
    double last_seconds;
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
    if (!slots) {   /* default: 36 GiB, the R5 budget that kept the Q4 Qwen run at normal pressure */
        const double budget = 36.0 * (1 << 30);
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
        if (!g->act || !g->state || !g->kv || !g->table || !g->routes || !g->event) {
            m5_gpu_close(g);
            return fail(err, cap, "m5 gpu: cannot allocate the state for %u positions", n_ctx);
        }
        m5_gpu_reset(g);
        *out = g;
        return 0;
    }
}

void m5_gpu_close(M5Gpu *g) {
    if (!g) return;
    @autoreleasepool {
        for (int k = 0; k < K_COUNT; k++) g->pso[k] = nil;
        g->dense = g->act = g->state = g->kv = g->table = g->routes = g->ids_host = nil;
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
    AttArgs aa = {c->heads, hd, g->pos + 1, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
    bind(E, A(g, g->a_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4}, 2);
    bind(E, A(g, g->a_o), 3); bind(E, A(g, g->a_tmp), 4); args(E, &aa, sizeof aa, 5);
    grid(E, K_ATTEND, MTLSizeMake(c->heads, 1, 1), 512);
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
    if (g->pos + 1 > c->dsa_topk) return fail(err, cap, "m5 gpu: positions past %u need the indexer (not yet on the GPU)", c->dsa_topk);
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
                grid(&E, K_EUP, MTLSizeMake(k->ex_w1.rows / 4, U, 1), 128);
                ExpArgs ya = {k->ex_w2.rows, k->ex_w2.cols, U, l * U, c->clamp, 0, {0}};
                bind(&E, (Buf){g->pool_buf[1], 0}, 0); bind(&E, A(g, g->a_eh), 1); bind(&E, A(g, g->a_ey), 2);
                bind(&E, (Buf){g->routes, (size_t)l * U * 8}, 3); bind(&E, (Buf){g->table, 0}, 4);
                bind(&E, (Buf){g->routes, (size_t)l * U * 8 + U * 4}, 5); args(&E, &ya, sizeof ya, 6);
                grid(&E, K_EDOWN, MTLSizeMake(k->ex_w2.rows / 4, U, 1), 128);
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
