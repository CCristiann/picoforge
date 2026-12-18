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
#include <mach/mach.h>
#include <sys/sysctl.h>

typedef struct { uint32_t rows, cols, act, accumulate; float clamp; uint32_t ldx, ldy, pad; } MvArgs;
typedef struct { uint64_t woff[4]; uint32_t n, cols; float clamp; uint32_t pad; uint32_t rows[4], act[4], ldx[4], ldy[4], xsel[4], tg0[5]; } MvxArgs;
typedef struct { uint32_t n, streams; float eps; uint32_t pad, ld_in, ld_out, pad2, pad3; } VecArgs;
typedef struct { uint32_t heads, dk, dv, steps, taps, channels; float eps; uint32_t pad;
                 uint32_t live, slots, slot_floats, conv_floats; } GdpArgs;
typedef struct { uint32_t heads, dim, n, pos; float scale, eps; uint32_t idim, pad; } AttArgs;
typedef struct { uint32_t experts, used, normalize, bias_on_logits; float scale; uint32_t pad[3]; } RouteArgs;
typedef struct { uint32_t rows, cols, used, slot_base; float clamp; uint32_t act, pad[2]; } ExpArgs;

static const char *const KERNELS[] = {
    "m5_embed", "m5_write_read", "m5_read", "m5_write", "m5_gdp_conv", "m5_gdp_qk_norm",
    "m5_gdp_scan", "m5_gdp_out", "m5_layer_norm", "m5_attend", "m5_route", "m5_expert_up",
    "m5_expert_down", "m5_expert_sum", "m5_argmax",
    "m5_mm_q8", "m5_mm_f32", "m5_embed_t", "m5_read_t", "m5_write_t", "m5_gdp_conv_t", "m5_gdp_qk_norm_t",
    "m5_gdp_scan_t", "m5_gdp_out_t", "m5_layer_norm_t", "m5_attend_t", "m5_route_t", "m5_expert_mm",
    "m5_expert_sum_t", "m5_idx_scores_t", "m5_topk_t", "m5_attend_sel_t"};
enum { K_EMBED, K_WRITE_READ, K_READ, K_WRITE, K_CONV, K_QKNORM, K_SCAN, K_GOUT, K_LNORM, K_ATTEND,
       K_ROUTE, K_EUP, K_EDOWN, K_ESUM, K_ARGMAX,
       K_MM_Q8, K_MM_F32, K_EMBED_T, K_READ_T, K_WRITE_T, K_CONV_T, K_QKNORM_T, K_SCAN_T, K_GOUT_T, K_LNORM_T,
       K_ATTEND_T, K_ROUTE_T, K_EMM, K_ESUM_T, K_IDX_SCORES, K_TOPK, K_ATTEND_SEL, K_COUNT };
typedef struct { uint32_t heads, dim, tokens, pos; float wscale; uint32_t topk, ld, pad; } IdxArgs;
enum { ROWS = M5_GPU_ROWS };                      /* token rows of one decode step */
/* decode activation regions: ROWS rows of a_ld[r] floats each */
enum { R_STREAMS, R_CUR, R_SHORT, R_UPD, R_QKV, R_MIXED, R_Y, R_GATE, R_DECAY, R_BETA, R_Q, R_O, R_TMP, R_H,
       R_LOGIT_E, R_LAT, R_EH, R_EY, R_ACC, R_LOGITS, R_HFIN, R_CAT, R_MX, R_MH, R_PX, R_PLOG, R_TRACE, R_COUNT };
typedef struct { uint32_t rows, cols, tokens, act, accumulate; float clamp; uint32_t ldx, ldy; } MmArgs;
typedef struct { uint32_t rows, cols, groups, used; float clamp; uint32_t act, pad[2]; } GroupArgs;

typedef struct { id<MTLBuffer> b; NSUInteger off; uint32_t ld; } Buf;    /* ld: floats between token rows */

struct M5Gpu {
    const M5Model *m;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLComputePipelineState> mv_pso[2][ROWS + 1];   /* [Q8_0, F32][rows] */
    id<MTLComputePipelineState> mvx_pso[2][ROWS + 1];  /* several matrices per dispatch */
    id<MTLBuffer> dense;                          /* every non-expert tensor, copied */
    size_t *dense_off;                            /* per GGUF tensor index, or SIZE_MAX */
    id<MTLBuffer> act, state, kv, table, routes, ids_host;
    id<MTLBuffer> pool_buf[2];
    M5Pool *pool;
    int fd;
    pthread_t warm;                               /* fills the pool's free slots after open */
    /* prefetch: at each MoE block's gate the next MoE block's router, applied to the streams the
     * block read, predicts that block's experts (66% right, bench/m5/prefetch_20261218); a thread
     * reads the missing ones while the GPU goes on */
    int next_moe[M5_MAX_BLOCKS];                  /* the next MoE block, -1 if none */
    pthread_t pf_thread;
    pthread_mutex_t pf_lock;
    pthread_cond_t pf_cond;
    struct { uint32_t layer, n; int32_t ids[M5_GPU_ROWS * 16]; } pf_queue[64];
    uint32_t pf_head, pf_tail;
    int pf_running, pf_stop, prefetch;
    _Atomic int warm_stop, warm_running;
    id<MTLSharedEvent> event;
    uint64_t event_value;
    uint32_t moe_index[M5_MAX_BLOCKS], n_moe;    /* MoE block -> its pool layer */
    uint32_t mtp_layer, n_layers;                 /* the MTP layer's pool layer (n_moe), pool layers */
    id<MTLBuffer> one;                            /* 1.0f: the read weight of the MTP layer's one stream */
    uint32_t h_rows;                              /* rows of R_HFIN that hold the hidden of positions pos-h_rows.. */
    /* GDP state: per block ROWS slots of (conv window, state matrices); slot `live` is current */
    size_t gdp_base[M5_MAX_BLOCKS], slot_floats, conv_floats;
    uint32_t live, step_rows;                      /* step_rows: rows of the last decode step */
    size_t k_off[M5_MAX_BLOCKS], v_off[M5_MAX_BLOCKS], ik_off[M5_MAX_BLOCKS];
    size_t a_off[R_COUNT];                         /* activation regions (floats) */
    uint32_t a_ld[R_COUNT];
    uint32_t n_ctx, pos, channels;
    uint32_t tmax;                                /* tokens of one prefill command */
    int prefill_more;                             /* the caller's next prefill call continues this prompt */
    double last_seconds;
    /* prefill: activations for tmax tokens, the tokens, per MoE layer its routes, expert groups,
     * routed pairs and the indirect grids of the grouped expert kernels */
    id<MTLBuffer> pact, ptok, proutes, pgroups, ppairs, pgrid;
    id<MTLBuffer> scores, sel;                    /* the indexer: [tmax][n_ctx] scores, [tmax][top_k] positions */
    size_t p_streams, p_cur, p_short, p_upd, p_qkv, p_mixed, p_y, p_gate, p_decay, p_beta, p_q, p_o, p_tmp, p_h,
           p_logit_e, p_lat, p_eh, p_ey, p_acc, p_xn, p_qi, p_iw, p_hf, p_cat;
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
    return (Buf){g->dense, (NSUInteger)(g->dense_off[i] + ((size_t)((const uint8_t *)ptr - g->m->map) - g->m->g.tensors[i].file_offset)), 0};
}

static int load_dense(M5Gpu *g, char *err, size_t cap) {
    const Gguf *gg = &g->m->g;
    g->dense_off = malloc(gg->tensor_count * sizeof(size_t));
    if (!g->dense_off) return fail(err, cap, "m5 gpu: out of memory");
    size_t total = 0;
    for (size_t i = 0; i < gg->tensor_count; i++) {
        const GgufTensor *t = &gg->tensors[i];
        if (strstr(t->name, ".experts.")) { g->dense_off[i] = SIZE_MAX; continue; }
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
    /* the dense products, specialised on the rows of a decode step (M5_T) */
    const char *mv[4] = {"m5_mv_q8", "m5_mv_f32", "m5_mv_q8x", "m5_mv_f32x"};
    for (int k = 0; k < 4; k++)
        for (uint32_t t = 1; t <= ROWS; t++) {
            MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
            [cv setConstantValue:&t type:MTLDataTypeUInt atIndex:0];
            id<MTLFunction> f = [lib newFunctionWithName:@(mv[k]) constantValues:cv error:&e];
            id<MTLComputePipelineState> pso = f ? [g->dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!pso) return fail(err, cap, "m5 gpu: pipeline %s rows %u", mv[k], t);
            if (k < 2) g->mv_pso[k][t] = pso; else g->mvx_pso[k - 2][t] = pso;
        }
    return 0;
}

/* Bytes a prefill command holds per token row (its activations and the indexer's scores), for the
 * pool's budget. */
static double prefill_row_bytes(const M5Gpu *g) {
    const M5Config *c = &g->m->c;
    const double D = c->hidden, H = c->gdp_heads, C = H * c->gdp_dk + c->gdp_steps * H * (c->gdp_dk + c->gdp_dv);
    const double hmax = c->ffn_hidden > c->expert_hidden ? c->ffn_hidden : c->expert_hidden;
    const double floats = c->streams * D + 7 * D + 2 * C + 2 * H * c->gdp_dv + H + c->gdp_steps * H +
                          2.0 * c->heads * c->head_dim + c->dsa_dim + hmax + c->experts + 2 * c->latent +
                          (double)c->used * (c->expert_hidden + c->latent) + c->dsa_heads * (c->dsa_dim + 1.0) +
                          g->n_ctx + c->dsa_topk;
    return floats * sizeof(float);
}

static int open_pool(M5Gpu *g, uint32_t slots, char *err, size_t cap) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    uint64_t offsets[2 * (M5_MAX_BLOCKS + 1)];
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
    g->n_layers = g->mtp_layer = g->n_moe;
    if (m->has_mtp) {
        const M5Block *k = &m->b[c->blocks];
        offsets[g->n_layers * 2] = (uint64_t)(k->ex_w1.data - m->map);
        offsets[g->n_layers * 2 + 1] = (uint64_t)(k->ex_w2.data - m->map);
        g->n_layers++;
    }
    if (!slots) {   /* default: 24 GiB. A full 30-36 GiB pool (Qwen R5's budget) with the 5.2 GiB of dense
                     * weights raised the memory pressure to warn and stalled the GPU (12-18); 26 GiB
                     * did too once the MTP layer and the multi-row regions were added */
        double budget = 24.0 * (1 << 30);
        /* a context past 32K takes its keys from the pool's budget: the footprint stays the measured one */
        uint32_t attn = (uint32_t)m->has_mtp;
        for (uint32_t b = 0; b < c->blocks; b++) attn += c->mixer[b] == '*';
        if (g->n_ctx > 32768)
            budget -= (double)(g->n_ctx - 32768) * attn * (2.0 * c->head_dim + c->dsa_dim) * sizeof(float);
        /* and prefill commands past 128 tokens their rows */
        if (g->tmax > 128) budget -= (double)(g->tmax - 128) * prefill_row_bytes(g);
        slots = (uint32_t)(budget / (double)(bytes[0] + bytes[1]));
    }
    if (slots > g->n_layers * c->experts) slots = g->n_layers * c->experts;
    g->fd = dup(m->g.fd);
    if (g->fd < 0) return fail(err, cap, "m5 gpu: cannot reopen the GGUF");
    fcntl(g->fd, F_NOCACHE, 1);                    /* the pool is the cache: no second copy in the page cache */
    g->pool = m5_pool_create(g->fd, offsets, g->n_layers, c->experts, bytes, slots);
    if (!g->pool) return fail(err, cap, "m5 gpu: cannot create a pool of %u experts", slots);
    for (int r = 0; r < 2; r++) {
        size_t len;
        void *p = m5_pool_region(g->pool, r, &len);
        g->pool_buf[r] = [g->dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (!g->pool_buf[r]) return fail(err, cap, "m5 gpu: cannot wrap the expert pool");
    }
    return 0;
}

/* Memory the system has compressed (bytes), and whether its pressure level is above normal. */
static uint64_t compressed_bytes(void) {
    vm_statistics64_data_t vm;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &n) != KERN_SUCCESS) return 0;
    return (uint64_t)vm.compressor_page_count * vm_page_size;
}
static int pressure_high(void) {
    int level = 1;
    size_t len = sizeof level;
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, NULL, 0) == 0 && level > 1;
}

/* After open, the free slots fill with experts spread evenly over the MoE layers (4 at a time, so
 * a decode that needs the pool waits at most one such read), until the pool is full: the first
 * replies then read few experts from the SSD. The warm-up only uses memory the system has spare: it
 * stops if the pressure level leaves normal or the compressor grows by 1 GiB (12-18: a 32 GiB
 * footprint filled in 5 s once made the system compress 30 GiB and stalled the GPU for > 4 s). */
static void *warm_pool(void *arg) {
    M5Gpu *g = arg;
    const uint32_t E = g->m->c.experts, slots = m5_pool_slots(g->pool);
    const uint64_t compressed0 = compressed_bytes();
    for (uint32_t e = 0; e < E && !g->warm_stop; e += 4)
        for (uint32_t l = 0; l < g->n_layers && !g->warm_stop; l++) {
            if (m5_pool_used(g->pool) >= slots) return NULL;
            if (pressure_high() || compressed_bytes() > compressed0 + (1ull << 30)) return NULL;
            m5_pool_warm(g->pool, l, e, 4);
        }
    return NULL;
}

static void *prefetch_thread(void *arg) {
    M5Gpu *g = arg;
    for (;;) {
        pthread_mutex_lock(&g->pf_lock);
        while (g->pf_head == g->pf_tail && !g->pf_stop) pthread_cond_wait(&g->pf_cond, &g->pf_lock);
        if (g->pf_stop) { pthread_mutex_unlock(&g->pf_lock); return NULL; }
        const uint32_t at = g->pf_head % 64;
        const uint32_t layer = g->pf_queue[at].layer, n = g->pf_queue[at].n;
        int32_t ids[M5_GPU_ROWS * 16];
        memcpy(ids, g->pf_queue[at].ids, n * sizeof(int32_t));
        g->pf_head++;
        pthread_mutex_unlock(&g->pf_lock);
        m5_pool_prefetch(g->pool, layer, ids, n);
    }
}

/* Queues the predicted experts of a layer (dropped when the queue is full: a hint, not a need). */
static void prefetch_post(M5Gpu *g, uint32_t layer, const int32_t *ids, uint32_t n) {
    pthread_mutex_lock(&g->pf_lock);
    if (g->pf_tail - g->pf_head < 64) {
        const uint32_t at = g->pf_tail % 64;
        g->pf_queue[at].layer = layer;
        g->pf_queue[at].n = n;
        memcpy(g->pf_queue[at].ids, ids, n * sizeof(int32_t));
        g->pf_tail++;
        pthread_cond_signal(&g->pf_cond);
    }
    pthread_mutex_unlock(&g->pf_lock);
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
        /* prefill commands of 1024 tokens: the experts of a command are read and decoded once
         * (106 -> 270 tokens/s on 4096 tokens against 128, bench/m5/prefill_20261218) */
        const char *chunk = getenv("PICOFORGE_M5_CHUNK");
        g->tmax = chunk && atoi(chunk) >= 32 && atoi(chunk) <= 2048 ? (uint32_t)atoi(chunk) : 1024;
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
        const uint32_t hmax = c->ffn_hidden > c->expert_hidden ? c->ffn_hidden : c->expert_hidden;
        const uint32_t ld[R_COUNT] = {
            [R_STREAMS] = c->streams * D, [R_CUR] = D, [R_SHORT] = D, [R_UPD] = D, [R_QKV] = g->channels,
            [R_MIXED] = g->channels, [R_Y] = H * c->gdp_dv, [R_GATE] = H * c->gdp_dv, [R_DECAY] = H,
            [R_BETA] = c->gdp_steps * H, [R_Q] = c->heads * c->head_dim, [R_O] = c->heads * c->head_dim,
            [R_TMP] = 1024, [R_H] = hmax, [R_LOGIT_E] = c->experts, [R_LAT] = c->latent,
            [R_EH] = c->used * c->expert_hidden, [R_EY] = c->used * c->latent, [R_ACC] = c->latent,
            [R_LOGITS] = c->vocab, [R_HFIN] = D, [R_CAT] = 2 * D, [R_MX] = D, [R_MH] = D, [R_PX] = D, [R_PLOG] = c->experts,
            [R_TRACE] = c->blocks * c->streams * D};
        for (int r = 0; r < R_COUNT; r++) {
            g->a_ld[r] = (ld[r] + 3) / 4 * 4;      /* rows stay float4-aligned */
            g->a_off[r] = region(&top, (size_t)(r == R_TRACE ? 1 : ROWS) * g->a_ld[r]);
        }
        /* the kernels step rows by these widths themselves (principle 5) */
        for (int r = 0; r < R_COUNT; r++)
            if (r != R_TMP && r != R_LOGITS && r != R_TRACE && g->a_ld[r] != ld[r]) {
                m5_gpu_close(g);
                return fail(err, cap, "m5 gpu: activation width %u is not a multiple of 4", ld[r]);
            }
        g->act = [g->dev newBufferWithLength:top * sizeof(float) options:MTLResourceStorageModeShared];
        size_t pt = 0;
        const size_t T = g->tmax, U = c->used;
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
        g->p_hf = region(&pt, T * D);
        g->p_cat = region(&pt, T * 2 * D);
        g->pact = [g->dev newBufferWithLength:pt * sizeof(float) options:MTLResourceStorageModePrivate];
        g->ptok = [g->dev newBufferWithLength:T * sizeof(int32_t) options:MTLResourceStorageModeShared];
        g->proutes = [g->dev newBufferWithLength:(size_t)g->n_moe * T * U * 8 options:MTLResourceStorageModeShared];
        g->pgroups = [g->dev newBufferWithLength:(size_t)g->n_moe * T * U * 3 * 4 options:MTLResourceStorageModeShared];
        g->ppairs = [g->dev newBufferWithLength:(size_t)g->n_moe * T * U * 4 options:MTLResourceStorageModeShared];
        g->pgrid = [g->dev newBufferWithLength:(size_t)g->n_moe * 6 * 4 options:MTLResourceStorageModeShared];
        g->scores = [g->dev newBufferWithLength:T * n_ctx * sizeof(float) options:MTLResourceStorageModePrivate];
        g->sel = [g->dev newBufferWithLength:T * c->dsa_topk * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        size_t st = 0, kv = 0;
        g->conv_floats = (size_t)(c->gdp_conv - 1) * g->channels;
        g->slot_floats = (g->conv_floats + (size_t)H * c->gdp_dv * c->gdp_dk + 63) / 64 * 64;
        for (uint32_t b = 0; b < c->blocks + (uint32_t)m->has_mtp; b++) {   /* + the MTP layer's attention */
            if (c->mixer[b] == 'M') {
                g->gdp_base[b] = region(&st, ROWS * g->slot_floats);
            } else {
                g->k_off[b] = region(&kv, (size_t)n_ctx * c->head_dim);
                g->v_off[b] = region(&kv, (size_t)n_ctx * c->head_dim);
                g->ik_off[b] = region(&kv, (size_t)n_ctx * c->dsa_dim);
            }
        }
        g->state = [g->dev newBufferWithLength:st * sizeof(float) options:MTLResourceStorageModeShared];
        g->kv = [g->dev newBufferWithLength:(kv ? kv : 64) * sizeof(float) options:MTLResourceStorageModePrivate];
        /* route slots: one per MoE block, one per draft of a chain, then one per MoE block's prediction */
        g->table = [g->dev newBufferWithLength:(size_t)(2 * g->n_moe + ROWS) * ROWS * c->used * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g->routes = [g->dev newBufferWithLength:(size_t)(2 * g->n_moe + ROWS) * ROWS * c->used * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        g->one = [g->dev newBufferWithBytes:ones length:sizeof ones options:MTLResourceStorageModeShared];
        g->ids_host = [g->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        g->event = [g->dev newSharedEvent];
        if (!g->act || !g->state || !g->kv || !g->table || !g->routes || !g->event || !g->pact || !g->ptok ||
            !g->proutes || !g->pgroups || !g->ppairs || !g->pgrid || !g->scores || !g->sel) {
            m5_gpu_close(g);
            return fail(err, cap, "m5 gpu: cannot allocate the state for %u positions", n_ctx);
        }
        m5_gpu_reset(g);
        if (!getenv("PICOFORGE_M5_NO_WARM") && pthread_create(&g->warm, NULL, warm_pool, g) == 0) g->warm_running = 1;
        for (uint32_t b = 0, last = UINT32_MAX; b < c->blocks; b++) {
            g->next_moe[b] = -1;
            if (c->ffn[b] != 'E') continue;
            if (last != UINT32_MAX) g->next_moe[last] = (int)b;
            last = b;
        }
        pthread_mutex_init(&g->pf_lock, NULL);
        pthread_cond_init(&g->pf_cond, NULL);
        g->prefetch = !getenv("PICOFORGE_M5_NO_PREFETCH") && pthread_create(&g->pf_thread, NULL, prefetch_thread, g) == 0;
        g->pf_running = g->prefetch;
        *out = g;
        return 0;
    }
}

void m5_gpu_close(M5Gpu *g) {
    if (!g) return;
    if (g->warm_running) { g->warm_stop = 1; pthread_join(g->warm, NULL); }
    if (g->pf_running) {
        pthread_mutex_lock(&g->pf_lock);
        g->pf_stop = 1;
        pthread_cond_signal(&g->pf_cond);
        pthread_mutex_unlock(&g->pf_lock);
        pthread_join(g->pf_thread, NULL);
    }
    @autoreleasepool {
        for (int k = 0; k < K_COUNT; k++) g->pso[k] = nil;
        for (int k = 0; k < 2; k++) for (int t = 0; t <= ROWS; t++) g->mv_pso[k][t] = g->mvx_pso[k][t] = nil;
        g->dense = g->act = g->state = g->kv = g->table = g->routes = g->ids_host = g->one = nil;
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
    g->live = 0;
    g->step_rows = 0;
    g->h_rows = 0;
}

/* A block's live GDP state: the conv window, then the state matrices. */
static Buf conv_live(M5Gpu *g, uint32_t b) { return (Buf){g->state, (g->gdp_base[b] + g->live * g->slot_floats) * 4, 0}; }
static Buf state_live(M5Gpu *g, uint32_t b) {
    return (Buf){g->state, (g->gdp_base[b] + g->live * g->slot_floats + g->conv_floats) * 4, 0};
}

void m5_gpu_keep(M5Gpu *g, uint32_t n) {
    if (!g->step_rows || n >= g->step_rows || !n) return;
    g->pos -= g->step_rows - n;
    g->live = (g->live + n) % ROWS;               /* the state after row n-1 (m5_gdp_scan's slots) */
    g->step_rows = g->h_rows = n;
}

uint32_t m5_gpu_pos(const M5Gpu *g) { return g->pos; }
uint32_t m5_gpu_chunk(const M5Gpu *g) { return g->tmax; }
void m5_gpu_prefill_continues(M5Gpu *g, int more) { g->prefill_more = more; }
M5PoolStats m5_gpu_pool_stats(const M5Gpu *g) { return m5_pool_stats(g->pool); }
uint32_t m5_gpu_pool_slots(const M5Gpu *g) { return m5_pool_slots(g->pool); }
double m5_gpu_last_seconds(const M5Gpu *g) { return g->last_seconds; }

/* ---------------------------------------------------------------- saved state
 * The state after pos tokens: each GDP block's live slot, the keys, values and indexer keys of the
 * attention blocks and of the MTP layer for positions 0..pos-1, and the hidden of the last rows (the
 * MTP layer pairs it with the next token). The key cache is GPU-private: it goes through a shared
 * buffer. */

static const char STATE_MAGIC[] = "M5ST0001";   /* 8 bytes written, no NUL */

/* One stretch of the key cache to or from f, through `stage`. */
static int kv_io(M5Gpu *g, id<MTLBuffer> stage, size_t off_floats, size_t floats, FILE *f, int write) {
    const size_t bytes = floats * sizeof(float);
    if (!bytes) return 0;
    if (!write && fread(stage.contents, 1, bytes, f) != bytes) return -1;
    id<MTLCommandBuffer> cb = [g->queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if (write) [bl copyFromBuffer:g->kv sourceOffset:off_floats * 4 toBuffer:stage destinationOffset:0 size:bytes];
    else [bl copyFromBuffer:stage sourceOffset:0 toBuffer:g->kv destinationOffset:off_floats * 4 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (write && fwrite(stage.contents, 1, bytes, f) != bytes) return -1;
    return cb.error ? -1 : 0;
}

static int state_io(M5Gpu *g, FILE *f, int write) {
    const M5Config *c = &g->m->c;
    const uint32_t hd = c->head_dim, idim = c->dsa_dim, wide = hd > idim ? hd : idim;
    @autoreleasepool {
        id<MTLBuffer> stage = g->pos ? [g->dev newBufferWithLength:(size_t)g->pos * wide * 4 options:MTLResourceStorageModeShared] : nil;
        if (g->pos && !stage) return -1;
        float *st = g->state.contents;
        for (uint32_t b = 0; b < c->blocks + (uint32_t)g->m->has_mtp; b++) {
            if (c->mixer[b] == 'M') {
                float *slot = st + g->gdp_base[b] + (size_t)g->live * g->slot_floats;
                if (write ? fwrite(slot, sizeof(float), g->slot_floats, f) != g->slot_floats
                          : fread(slot, sizeof(float), g->slot_floats, f) != g->slot_floats) return -1;
            } else if (kv_io(g, stage, g->k_off[b], (size_t)g->pos * hd, f, write) ||
                       kv_io(g, stage, g->v_off[b], (size_t)g->pos * hd, f, write) ||
                       kv_io(g, stage, g->ik_off[b], (size_t)g->pos * idim, f, write)) return -1;
        }
        float *h = (float *)g->act.contents + g->a_off[R_HFIN];
        const size_t hn = (size_t)g->h_rows * g->a_ld[R_HFIN];
        if (write ? fwrite(h, sizeof(float), hn, f) != hn : fread(h, sizeof(float), hn, f) != hn) return -1;
    }
    return 0;
}

int m5_gpu_state_write(M5Gpu *g, FILE *f) {
    const uint32_t head[2] = {g->pos, g->h_rows};
    if (fwrite(STATE_MAGIC, 1, 8, f) != 8 || fwrite(head, sizeof head, 1, f) != 1) return -1;
    return state_io(g, f, 1);
}

int m5_gpu_state_read(M5Gpu *g, FILE *f) {
    char magic[8];
    uint32_t head[2];
    m5_gpu_reset(g);
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, STATE_MAGIC, 8) || fread(head, sizeof head, 1, f) != 1 ||
        head[0] > g->n_ctx || head[1] > ROWS || head[1] > head[0]) return -1;
    g->pos = head[0];
    g->h_rows = head[1];
    if (state_io(g, f, 0)) { m5_gpu_reset(g); return -1; }
    return 0;
}

/* ---------------------------------------------------------------- encoding helpers */

typedef struct { M5Gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; uint32_t T; } Enc;

static Buf A(M5Gpu *g, int r) { return (Buf){g->act, g->a_off[r] * sizeof(float), g->a_ld[r]}; }
static Buf AO(M5Gpu *g, int r, size_t at) {          /* `at` floats into each row of region r */
    Buf b = A(g, r);
    b.off += at * sizeof(float);
    return b;
}
static Buf KV(M5Gpu *g, size_t off, uint32_t ld) { return (Buf){g->kv, off * sizeof(float), ld}; }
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
static void threads2(Enc *E, int k, NSUInteger n, NSUInteger rows) {
    [E->e setComputePipelineState:E->g->pso[k]];
    [E->e dispatchThreads:MTLSizeMake(n, rows, 1) threadsPerThreadgroup:MTLSizeMake(n < 256 ? n : 256, 1, 1)];
}

/* y[t] (+)= act(W x[t]) for the step's E->T rows, W Q8_0 or F32 */
static void mv(Enc *E, const M5Mat *w, Buf x, Buf y, uint32_t act, uint32_t accumulate) {
    MvArgs a = {w->rows, w->cols, act, accumulate, E->g->m->c.clamp, x.ld, y.ld, 0};
    bind(E, W(E->g, w->data), 0); bind(E, x, 1); bind(E, y, 2); args(E, &a, sizeof a, 3);
    const int f32 = w->type != 8;
    [E->e setComputePipelineState:E->g->mv_pso[f32][E->T]];
    [E->e dispatchThreadgroups:MTLSizeMake(f32 ? (w->rows + 3) / 4 : (w->rows + 7) / 8, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

/* Several matrices of one type and width in one dispatch (m5_mv_q8x / m5_mv_f32x: each row as in mv):
 * part i reads x0, or x1 when xsel, into y. */
typedef struct { const M5Mat *w; Buf y; uint32_t act, xsel; } MvPart;

static void mvx(Enc *E, Buf x0, Buf x1, const MvPart *p, uint32_t n) {
    M5Gpu *g = E->g;
    const int f32 = p[0].w->type != 8;
    const uint32_t per = f32 ? 4 : 8;           /* rows per threadgroup, as in mv */
    MvxArgs a = {{0}, n, p[0].w->cols, g->m->c.clamp, 0, {0}, {0}, {0}, {0}, {0}, {0}};
    uint32_t tg = 0;
    for (uint32_t i = 0; i < n; i++) {
        a.woff[i] = W(g, p[i].w->data).off;
        a.rows[i] = p[i].w->rows;
        a.act[i] = p[i].act;
        a.xsel[i] = p[i].xsel;
        a.ldx[i] = p[i].xsel ? x1.ld : x0.ld;
        a.ldy[i] = p[i].y.ld;
        a.tg0[i] = tg;
        tg += (p[i].w->rows + per - 1) / per;
    }
    a.tg0[n] = tg;
    bind(E, (Buf){g->dense, 0, 0}, 0); bind(E, x0, 1); bind(E, x1, 2);
    for (uint32_t i = 0; i < 4; i++) bind(E, p[i < n ? i : 0].y, 3 + i);
    args(E, &a, sizeof a, 7);
    [E->e setComputePipelineState:g->mvx_pso[f32][E->T]];
    [E->e dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

/* out = rms(sum_s r[s] in[s]) * norm (and a second read of the same streams into out2) */
static void read_norm(Enc *E, Buf in, uint32_t streams, const float *r, const float *norm, Buf out,
                      const float *r2, const float *norm2, Buf out2) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, streams, g->m->c.eps, r2 != NULL, in.ld, out.ld, 0, 0};
    bind(E, in, 0); bind(E, W(g, r), 1); bind(E, W(g, norm), 2); bind(E, out, 3);
    bind(E, W(g, r2 ? r2 : r), 4); bind(E, W(g, norm2 ? norm2 : norm), 5); bind(E, r2 ? out2 : out, 6);
    args(E, &a, sizeof a, 7);
    grid(E, K_READ, MTLSizeMake(E->T, 1, 1), 1024);
}

/* stream[s] = stream[s] * retain[s] + upd * write[s] */
static void write_streams(Enc *E, Buf streams, uint32_t n_streams, const float *retain, const float *write, Buf upd) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, n_streams, 0, 0, streams.ld, upd.ld, 0, 0};
    bind(E, streams, 0); bind(E, W(g, retain), 1); bind(E, W(g, write), 2); bind(E, upd, 3);
    args(E, &a, sizeof a, 4);
    threads2(E, K_WRITE, g->m->c.hidden, E->T);
}

/* A stream write not yet encoded: the next read takes it (m5_write_read: the same values, one
 * dispatch fewer). */
typedef struct { const M5Conn *conn; Buf upd; } Pending;

static void read_after(Enc *E, Pending *pd, Buf in, uint32_t streams, const float *r, const float *norm, Buf out,
                       const float *r2, const float *norm2, Buf out2) {
    if (!pd->conn) { read_norm(E, in, streams, r, norm, out, r2, norm2, out2); return; }
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, streams, g->m->c.eps, r2 != NULL, in.ld, out.ld, pd->upd.ld, 0};
    bind(E, in, 0); bind(E, W(g, pd->conn->retain), 1); bind(E, W(g, pd->conn->write), 2); bind(E, pd->upd, 3);
    bind(E, W(g, r), 4); bind(E, W(g, norm), 5); bind(E, out, 6);
    bind(E, W(g, r2 ? r2 : r), 7); bind(E, W(g, norm2 ? norm2 : norm), 8); bind(E, r2 ? out2 : out, 9);
    args(E, &a, sizeof a, 10);
    grid(E, K_WRITE_READ, MTLSizeMake(E->T, 1, 1), 1024);
    pd->conn = NULL;
}

static void flush_write(Enc *E, Pending *pd, Buf st, uint32_t streams) {
    if (!pd->conn) return;
    write_streams(E, st, streams, pd->conn->retain, pd->conn->write, pd->upd);
    pd->conn = NULL;
}

static void new_encoder(Enc *E) {
    if (E->e) [E->e endEncoding];
    E->e = [E->cb computeCommandEncoder];
}

/* ---------------------------------------------------------------- mixers */

static void select_positions(Enc *E, uint32_t b, Buf x, uint32_t T, uint32_t pos);

static void enc_gdp(Enc *E, uint32_t b) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t H = c->gdp_heads, dq = H * c->gdp_dk, dk = c->gdp_steps * H * c->gdp_dk;
    GdpArgs ga = {H, c->gdp_dk, c->gdp_dv, c->gdp_steps, c->gdp_conv, g->channels, c->eps, E->T,
                  g->live, ROWS, (uint32_t)g->slot_floats, (uint32_t)g->conv_floats};
    const Buf cur = A(g, R_CUR), base = {g->state, g->gdp_base[b] * 4, 0};
    const MvPart q8[4] = {{&k->gq, A(g, R_QKV), 0, 0}, {&k->gk, AO(g, R_QKV, dq), 0, 0},
                          {&k->gv, AO(g, R_QKV, dq + dk), 0, 0}, {&k->ggate, A(g, R_GATE), 0, 0}};
    const MvPart f32[2] = {{&k->gdecay, A(g, R_DECAY), 0, 0}, {&k->gbeta, A(g, R_BETA), 0, 0}};
    mvx(E, cur, cur, q8, 4);
    mvx(E, cur, cur, f32, 2);
    bind(E, A(g, R_QKV), 0); bind(E, base, 1); bind(E, W(g, k->conv), 2); bind(E, A(g, R_MIXED), 3); args(E, &ga, sizeof ga, 4);
    threads(E, K_CONV, g->channels);
    bind(E, A(g, R_MIXED), 0); args(E, &ga, sizeof ga, 1);
    grid(E, K_QKNORM, MTLSizeMake(H + c->gdp_steps * H, E->T, 1), 32);
    bind(E, A(g, R_MIXED), 0); bind(E, base, 1); bind(E, A(g, R_DECAY), 2); bind(E, A(g, R_BETA), 3);
    bind(E, W(g, k->a_log), 4); bind(E, W(g, k->dt_bias), 5); bind(E, A(g, R_Y), 6); args(E, &ga, sizeof ga, 7);
    grid(E, K_SCAN, MTLSizeMake(c->gdp_dv / 4, H, 1), 128);
    bind(E, A(g, R_Y), 0); bind(E, A(g, R_GATE), 1); bind(E, W(g, k->o_norm), 2); args(E, &ga, sizeof ga, 3);
    grid(E, K_GOUT, MTLSizeMake(H, E->T, 1), 32);
    mv(E, &k->go, A(g, R_Y), A(g, R_UPD), 0, 0);
}

/* Keys, values and indexer keys of block b for the rows of R_CUR at positions pos..pos+T-1 (and,
 * with_q, the queries into R_Q in the same dispatch). */
static void enc_keys(Enc *E, uint32_t b, uint32_t pos, int with_q) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t hd = c->head_dim, id = c->dsa_dim;
    const Buf cur = A(g, R_CUR);
    const MvPart p[4] = {{&k->ak, KV(g, g->k_off[b] + (size_t)pos * hd, hd), 0, 0},
                         {&k->av, KV(g, g->v_off[b] + (size_t)pos * hd, hd), 0, 0},
                         {&k->ik, A(g, R_TMP), 0, 0}, {&k->aq, A(g, R_Q), 0, 0}};
    mvx(E, cur, cur, p, with_q ? 4 : 3);
    VecArgs la = {id, 1, c->dsa_eps, 0, g->a_ld[R_TMP], id, 0, 0};
    bind(E, A(g, R_TMP), 0); bind(E, W(g, k->ik_norm_w), 1); bind(E, W(g, k->ik_norm_b), 2);
    bind(E, KV(g, g->ik_off[b] + (size_t)pos * id, id), 3); args(E, &la, sizeof la, 4);
    grid(E, K_LNORM, MTLSizeMake(E->T, 1, 1), 128);
}

/* The rows cur (positions pos..pos+T-1, keys cached) over their positions: all, or past top_k the
 * indexer's top_k (every row on the same side: m5_gpu_max_rows); the output projection into R_UPD.
 * have_q: the queries are already in R_Q. */
static void enc_attend(Enc *E, uint32_t b, uint32_t pos, Buf cur, int have_q) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t hd = c->head_dim, id = c->dsa_dim;
    if (!have_q) mv(E, &k->aq, cur, A(g, R_Q), 0, 0);
    const Buf kc = KV(g, g->k_off[b], hd), vc = KV(g, g->v_off[b], hd);
    if (pos + 1 > c->dsa_topk) {
        select_positions(E, b, cur, E->T, pos);
        AttArgs sa = {c->heads, hd, c->dsa_topk, pos, 1.0f / sqrtf((float)hd), 0, id, 0};
        bind(E, A(g, R_Q), 0); bind(E, kc, 1); bind(E, vc, 2); bind(E, A(g, R_O), 3); bind(E, (Buf){g->sel, 0, 0}, 4);
        args(E, &sa, sizeof sa, 5);
        grid(E, K_ATTEND_SEL, MTLSizeMake(c->heads, E->T, 1), 512);
    } else {
        AttArgs aa = {c->heads, hd, pos + 1, pos, 1.0f / sqrtf((float)hd), 0, id, 0};
        bind(E, A(g, R_Q), 0); bind(E, kc, 1); bind(E, vc, 2); bind(E, A(g, R_O), 3); bind(E, A(g, R_TMP), 4);
        args(E, &aa, sizeof aa, 5);
        grid(E, K_ATTEND, MTLSizeMake(c->heads, E->T, 1), 512);
    }
    mv(E, &k->ao, A(g, R_O), A(g, R_UPD), 0, 0);
}

/* ---------------------------------------------------------------- MoE gates
 * A command stops after each MoE router on the shared event (signal base+2i+1, wait base+2i+2 for
 * gate i): the host reads the chosen experts, makes them resident and lets the GPU go on. Gate i's
 * routes are at route slot slot[i] (ROWS * used ids, then ROWS * used weights; its pool slots in
 * table), for rows[i] token rows of pool layer layer[i]. */

typedef struct {
    uint32_t n, layer[M5_MAX_BLOCKS + ROWS], slot[M5_MAX_BLOCKS + ROWS], rows[M5_MAX_BLOCKS + ROWS];
    int pred_layer[M5_MAX_BLOCKS + ROWS];         /* the layer the gate's prediction is for, -1: none */
} Gates;

static size_t route_at(M5Gpu *g, uint32_t slot) { return (size_t)slot * ROWS * g->m->c.used * 2; }

/* The predicted routes of pool layer `layer` (route slot 2*n_moe+ROWS... : after the drafts' slots)
 * from logits in R_PLOG; the next gate carries them to the host. */
static uint32_t pred_slot(const M5Gpu *g, uint32_t layer) { return g->n_moe + ROWS + layer; }

static void enc_predict(Enc *E, const M5Block *next, uint32_t layer) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const size_t at = route_at(g, pred_slot(g, layer));
    RouteArgs ra = {c->experts, c->used, (uint32_t)c->normalize_weights, (uint32_t)c->bias_on_logits, c->routed_scale, {0}};
    bind(E, A(g, R_PLOG), 0); bind(E, W(g, next->router_bias), 1); bind(E, (Buf){g->routes, at * 4, 0}, 2);
    bind(E, (Buf){g->routes, (at + (size_t)ROWS * c->used) * 4, 0}, 3); args(E, &ra, sizeof ra, 4);
    grid(E, K_ROUTE, MTLSizeMake(E->T, 1, 1), c->experts);
}

/* The routes of the E->T rows from the router logits in R_LOGIT_E, then the gate's signal: the host
 * reads the experts while the GPU goes on with the mixer. Returns the gate. */
static uint32_t enc_route(Enc *E, Gates *G, uint32_t layer, uint32_t slot, const M5Block *k, uint64_t base) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const size_t at = route_at(g, slot);
    RouteArgs ra = {c->experts, c->used, (uint32_t)c->normalize_weights, (uint32_t)c->bias_on_logits, c->routed_scale, {0}};
    bind(E, A(g, R_LOGIT_E), 0); bind(E, W(g, k->router_bias), 1); bind(E, (Buf){g->routes, at * 4, 0}, 2);
    bind(E, (Buf){g->routes, (at + (size_t)ROWS * c->used) * 4, 0}, 3); args(E, &ra, sizeof ra, 4);
    grid(E, K_ROUTE, MTLSizeMake(E->T, 1, 1), c->experts);
    const uint32_t i = G->n++;
    G->layer[i] = layer; G->slot[i] = slot; G->rows[i] = E->T;
    G->pred_layer[i] = -1;
    [E->e endEncoding];
    E->e = nil;
    [E->cb encodeSignalEvent:g->event value:base + 2 * i + 1];
    new_encoder(E);
    return i;
}

/* Gate i's wait, then its experts on the latent rows R_LAT: the routed sum, rms-normed, into R_ACC. */
static void enc_experts(Enc *E, const Gates *G, uint32_t i, const M5Block *k, uint64_t base) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const uint32_t U = c->used, T = E->T, slot = G->slot[i];
    const size_t at = route_at(g, slot);
    const Buf ids = {g->routes, at * 4, 0}, wts = {g->routes, (at + (size_t)ROWS * U) * 4, 0};
    [E->e endEncoding];
    E->e = nil;
    [E->cb encodeWaitForEvent:g->event value:base + 2 * i + 2];
    new_encoder(E);
    const Buf table = {g->table, 0, 0};
    ExpArgs xa = {k->ex_w1.rows, k->ex_w1.cols, U, slot * ROWS * U, c->clamp, 1, {0}};
    bind(E, (Buf){g->pool_buf[0], 0, 0}, 0); bind(E, A(g, R_LAT), 1); bind(E, A(g, R_EH), 2);
    bind(E, ids, 3); bind(E, table, 4); args(E, &xa, sizeof xa, 5);
    grid(E, K_EUP, MTLSizeMake(k->ex_w1.rows / 16, T * U, 1), 128);
    ExpArgs ya = {k->ex_w2.rows, k->ex_w2.cols, U, slot * ROWS * U, c->clamp, 0, {0}};
    bind(E, (Buf){g->pool_buf[1], 0, 0}, 0); bind(E, A(g, R_EH), 1); bind(E, A(g, R_EY), 2);
    bind(E, ids, 3); bind(E, table, 4); bind(E, wts, 5); args(E, &ya, sizeof ya, 6);
    grid(E, K_EDOWN, MTLSizeMake(k->ex_w2.rows / 16, T * U, 1), 128);
    VecArgs sa = {c->latent, U, c->eps, 0, 0, 0, 0, 0};
    bind(E, A(g, R_EY), 0); bind(E, W(g, k->lat_norm), 1); bind(E, A(g, R_ACC), 2); args(E, &sa, sizeof sa, 3);
    grid(E, K_ESUM, MTLSizeMake(T, 1, 1), 256);
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* Serves the gates of a committed command (event values from base), waits for it; 0, or -1 with err. */
static int serve(M5Gpu *g, id<MTLCommandBuffer> cb, const Gates *G, uint64_t base, char *err, size_t cap) {
    const uint32_t U = g->m->c.used;
    uint32_t pinned[(M5_MAX_BLOCKS + ROWS) * 16 * ROWS];
    size_t n_pinned = 0;
    int bad = 0;
    const int32_t *routes = g->routes.contents;
    uint32_t *table = g->table.contents;
    for (uint32_t i = 0; i < G->n && !bad; i++) {
        const uint64_t ready = base + 2 * i + 1, t0 = now_ns();
        while (g->event.signaledValue < ready) {
            if (cb.status >= MTLCommandBufferStatusCompleted || now_ns() - t0 > 4000000000ull) { bad = 1; break; }
        }
        if (bad) break;
        const size_t n = (size_t)G->rows[i] * U;
        uint32_t *slots = table + (size_t)G->slot[i] * ROWS * U;
        if (m5_pool_acquire(g->pool, G->layer[i], routes + route_at(g, G->slot[i]), n, slots)) { bad = 2; break; }
        memcpy(pinned + n_pinned, slots, n * sizeof(uint32_t));
        n_pinned += n;
        g->event.signaledValue = base + 2 * i + 2;
        if (G->pred_layer[i] >= 0 && g->prefetch)
            prefetch_post(g, (uint32_t)G->pred_layer[i], routes + route_at(g, pred_slot(g, (uint32_t)G->pred_layer[i])), (uint32_t)n);
    }
    if (bad && g->event.signaledValue < base + 2 * G->n + 2) g->event.signaledValue = base + 2 * G->n + 2;   /* let the GPU finish */
    [cb waitUntilCompleted];
    m5_pool_release(g->pool, pinned, n_pinned);
    if (bad) return fail(err, cap, bad == 1 ? "m5 gpu: router event never came" : "m5 gpu: expert pool read failed");
    if (cb.error) return fail(err, cap, "m5 gpu: %s", cb.error.localizedDescription.UTF8String);
    g->last_seconds = cb.GPUEndTime - cb.GPUStartTime;
    return 0;
}

/* Ends E's encoding and commits it; the command's gates take the event values after base. */
static void commit_cmd(M5Gpu *g, Enc *E, const Gates *G, uint64_t base) {
    [E->e endEncoding];
    [E->cb commit];
    g->event_value = base + 2 * G->n + 2;
}

static int run_gated(M5Gpu *g, Enc *E, const Gates *G, uint64_t base, char *err, size_t cap) {
    commit_cmd(g, E, G, base);
    return serve(g, E->cb, G, base, err, cap);
}

/* ---------------------------------------------------------------- decode step */

uint32_t m5_gpu_max_rows(const M5Gpu *g) {
    uint32_t n = g->n_ctx - g->pos < ROWS ? g->n_ctx - g->pos : ROWS;
    const uint32_t topk = g->m->c.dsa_topk;          /* a step is all dense or all sparse attention */
    if (g->pos < topk && g->pos + n > topk) n = topk - g->pos;
    return n;
}

/* ids_host (ints): 0.. the tokens of a step or a draft's pairs; 16.. a step's greedy picks;
 * IDS_STEP.. the tokens of a step that follows a draft: its token, then the drafts (IDS_DRAFT..). */
enum { IDS_GREEDY = 16, IDS_STEP = 48, IDS_DRAFT = 49 };

/* Encodes a decode step of E->T rows whose tokens are at int tok_at of ids_host (gates into G from
 * event value base). */
static void encode_step(M5Gpu *g, Enc *E_, Gates *G_, uint64_t base, uint32_t tok_at, int trace) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    Enc E = *E_;
    Gates G = *G_;
    const uint32_t T = E.T;
    {
        const uint32_t D = c->hidden, S = c->streams;
        VecArgs ea = {D, S, 0, 0, 0, 0, 0, 0};
        bind(&E, W(g, m->embed.data), 0); bind(&E, (Buf){g->ids_host, tok_at * 4, 0}, 1); bind(&E, A(g, R_STREAMS), 2);
        args(&E, &ea, sizeof ea, 3);
        threads2(&E, K_EMBED, D, T);
        const Buf st = A(g, R_STREAMS);
        Pending pd = {NULL, A(g, R_UPD)};   /* a block's stream write is taken by the next read */
        for (uint32_t b = 0; b < c->blocks; b++) {
            const M5Block *k = &m->b[b];
            uint32_t gate = 0;
            if (c->ffn[b] == 'E') {                   /* the router reads the streams of before the mixer */
                read_after(&E, &pd, st, S, k->attn_conn.read, k->attn_norm, A(g, R_CUR), k->sc_read, k->sc_norm, A(g, R_SHORT));
                const int nb = g->prefetch ? g->next_moe[b] : -1;
                if (nb >= 0) {                        /* the next MoE block's router on these streams */
                    const M5Block *kn = &m->b[nb];
                    read_norm(&E, st, S, kn->sc_read, kn->sc_norm, A(g, R_PX), NULL, NULL, A(g, R_PX));
                    const MvPart p[2] = {{&k->router, A(g, R_LOGIT_E), 0, 0}, {&kn->router, A(g, R_PLOG), 0, 1}};
                    mvx(&E, A(g, R_SHORT), A(g, R_PX), p, 2);
                    enc_predict(&E, kn, g->moe_index[nb]);
                } else {
                    mv(&E, &k->router, A(g, R_SHORT), A(g, R_LOGIT_E), 0, 0);
                }
                gate = enc_route(&E, &G, g->moe_index[b], g->moe_index[b], k, base);
                if (nb >= 0) G.pred_layer[gate] = (int)g->moe_index[nb];
            } else {
                read_after(&E, &pd, st, S, k->attn_conn.read, k->attn_norm, A(g, R_CUR), NULL, NULL, A(g, R_CUR));
            }
            if (c->mixer[b] == 'M') enc_gdp(&E, b);
            else { enc_keys(&E, b, g->pos, 1); enc_attend(&E, b, g->pos, A(g, R_CUR), 1); }
            pd.conn = &k->attn_conn;
            if (c->ffn[b]) read_after(&E, &pd, st, S, k->ffn_conn.read, k->ffn_norm, A(g, R_CUR), NULL, NULL, A(g, R_CUR));
            if (c->ffn[b] == '-') {
                mv(&E, &k->w1, A(g, R_CUR), A(g, R_H), 1, 0);
                mv(&E, &k->w2, A(g, R_H), A(g, R_UPD), 0, 0);
            } else if (c->ffn[b] == 'E') {
                const MvPart p[2] = {{&k->sh_w1, A(g, R_H), 1, 0}, {&k->lat_down, A(g, R_LAT), 0, 1}};
                mvx(&E, A(g, R_CUR), A(g, R_SHORT), p, 2);
                mv(&E, &k->sh_w2, A(g, R_H), A(g, R_UPD), 0, 0);
                enc_experts(&E, &G, gate, k, base);
                mv(&E, &k->lat_up, A(g, R_ACC), A(g, R_UPD), 0, 1);
            }
            if (c->ffn[b]) pd.conn = &k->ffn_conn;
            if (trace) {
                flush_write(&E, &pd, st, S);
                [E.e endEncoding];
                id<MTLBlitCommandEncoder> bl = [E.cb blitCommandEncoder];
                [bl copyFromBuffer:g->act sourceOffset:g->a_off[R_STREAMS] * 4 toBuffer:g->act
                 destinationOffset:(g->a_off[R_TRACE] + (size_t)b * S * D) * 4 size:(size_t)S * D * 4];
                [bl endEncoding];
                E.e = [E.cb computeCommandEncoder];
            }
        }
        /* the final hidden of each row (the MTP layer reads it too), the head, the greedy picks */
        read_after(&E, &pd, st, S, m->output_read, m->output_norm, A(g, R_HFIN), NULL, NULL, A(g, R_HFIN));
        mv(&E, &m->output, A(g, R_HFIN), A(g, R_LOGITS), 0, 0);
        VecArgs aa = {c->vocab, 0, 0, 0, g->a_ld[R_LOGITS], 0, 0, 0};
        bind(&E, A(g, R_LOGITS), 0); bind(&E, (Buf){g->ids_host, IDS_GREEDY * 4, 0}, 1); args(&E, &aa, sizeof aa, 2);
        grid(&E, K_ARGMAX, MTLSizeMake(T, 1, 1), 1024);
    }
    *E_ = E;
    *G_ = G;
}

/* After a step's command: its rows' logits, the trace, the greedy picks; the position moves on. */
static void finish_step(M5Gpu *g, uint32_t T, float *logits, float *trace, int32_t *greedy) {
    const M5Config *c = &g->m->c;
    const uint32_t D = c->hidden, S = c->streams;
    {
        const float *act = g->act.contents;
        for (uint32_t t = 0; logits && t < T; t++)
            memcpy(logits + (size_t)t * c->vocab, act + g->a_off[R_LOGITS] + (size_t)t * g->a_ld[R_LOGITS], (size_t)c->vocab * sizeof(float));
        if (trace) memcpy(trace, act + g->a_off[R_TRACE], (size_t)c->blocks * S * D * sizeof(float));
        if (greedy) memcpy(greedy, (const int32_t *)g->ids_host.contents + IDS_GREEDY, T * sizeof(int32_t));
        g->pos += T;
        g->step_rows = g->h_rows = T;
    }
}

static int step(M5Gpu *g, const int32_t *tokens, uint32_t T, float *logits, float *trace, int32_t *greedy,
                char *err, size_t cap) {
    if (!T || T > m5_gpu_max_rows(g)) return fail(err, cap, "m5 gpu: %u rows do not fit at position %u", T, g->pos);
    @autoreleasepool {
        memcpy(g->ids_host.contents, tokens, T * sizeof(int32_t));
        Enc E = {g, [g->queue commandBuffer], nil, T};
        new_encoder(&E);
        const uint64_t base = g->event_value;
        Gates G = {0};
        encode_step(g, &E, &G, base, 0, trace != NULL);
        if (run_gated(g, &E, &G, base, err, cap)) return -1;
        finish_step(g, T, logits, trace, greedy);
        return 0;
    }
}

int m5_gpu_token(M5Gpu *g, int32_t token, float *logits, float *trace, int32_t *greedy, char *err, size_t cap) {
    return step(g, &token, 1, logits, trace, greedy, err, cap);
}

int m5_gpu_tokens(M5Gpu *g, const int32_t *tokens, uint32_t T, float *logits, int32_t *greedy, char *err, size_t cap) {
    return step(g, tokens, T, logits, NULL, greedy, err, cap);
}

/* ---------------------------------------------------------------- MTP drafts
 * The MTP layer (one stream): x = linear(concat(rms(embed(next)) * norm_e, rms(h) * norm_h)), then
 * attention and the shortcut MoE as in a trunk block, then rms(x) * norm and the output head. Its
 * own key cache holds at index i the pair (hidden of position i, token i+1). */

static Buf row_of(Buf b, uint32_t r) {
    b.off += (size_t)r * b.ld * sizeof(float);
    return b;
}

/* out = rms(in) * norm for the E->T rows (one stream: read weight 1) */
static void rms1(Enc *E, Buf in, const float *norm, Buf out) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, 1, g->m->c.eps, 0, in.ld, out.ld, 0, 0};
    const Buf one = {g->one, 0, 0};
    bind(E, in, 0); bind(E, one, 1); bind(E, W(g, norm), 2); bind(E, out, 3);
    bind(E, one, 4); bind(E, W(g, norm), 5); bind(E, out, 6); args(E, &a, sizeof a, 7);
    grid(E, K_READ, MTLSizeMake(E->T, 1, 1), 1024);
}

/* x += upd for the E->T rows (one stream: retain 1, write 1) */
static void add1(Enc *E, Buf x, Buf upd) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, 1, 0, 0, x.ld, upd.ld, 0, 0};
    const Buf one = {g->one, 0, 0};
    bind(E, x, 0); bind(E, one, 1); bind(E, one, 2); bind(E, upd, 3); args(E, &a, sizeof a, 4);
    threads2(E, K_WRITE, g->m->c.hidden, E->T);
}

void m5_gpu_draft_logits(const M5Gpu *g, float *out) {
    memcpy(out, (const float *)g->act.contents + g->a_off[R_LOGITS], (size_t)g->m->c.vocab * sizeof(float));
}

static int draft_check(const M5Gpu *g, uint32_t n_pairs, uint32_t depth, char *err, size_t cap) {
    if (!g->m->has_mtp) return fail(err, cap, "m5 gpu: the GGUF has no MTP layer");
    if (!n_pairs || n_pairs > g->h_rows || !depth || depth > ROWS - 1 || g->pos + depth > g->n_ctx + 1)
        return fail(err, cap, "m5 gpu: draft of %u pairs, depth %u at position %u (%u hidden rows)", n_pairs, depth, g->pos, g->h_rows);
    return 0;
}

/* Encodes a draft chain of `depth` (pairs at ids_host 0.., drafts to IDS_DRAFT..). */
static void encode_draft(M5Gpu *g, Enc *E_, Gates *G_, uint64_t base, uint32_t n_pairs, uint32_t depth, uint32_t head_rows) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    const uint32_t b = c->blocks, D = c->hidden;
    const M5Block *k = &m->b[b];
    M5Mat head = m->output;
    if (head_rows && head_rows < head.rows) head.rows = head_rows;
    Enc E = *E_;
    Gates G = *G_;
    {
        for (uint32_t i = 0; i < depth; i++) {
            /* draft 0 first catches up the pairs of the rows kept since the last draft (keys only),
             * then drafts from the last one; draft i > 0 pairs its own output with draft i-1 */
            const uint32_t T = i ? 1 : n_pairs, lr = T - 1, idx = i ? g->pos + i - 1 : g->pos - n_pairs;
            E.T = T;
            VecArgs ea = {D, 1, 0, 0, 0, 0, 0, 0};
            bind(&E, W(g, m->embed.data), 0); bind(&E, (Buf){g->ids_host, i ? (IDS_DRAFT + i - 1) * 4 : 0, 0}, 1);
            bind(&E, A(g, R_MX), 2); args(&E, &ea, sizeof ea, 3);
            threads2(&E, K_EMBED, D, T);
            rms1(&E, A(g, R_MX), m->mtp_norm_e, A(g, R_CAT));
            rms1(&E, i ? A(g, R_MH) : row_of(A(g, R_HFIN), g->h_rows - n_pairs), m->mtp_norm_h, AO(g, R_CAT, D));
            mv(&E, &m->mtp_linear, A(g, R_CAT), A(g, R_MX), 0, 0);
            rms1(&E, A(g, R_MX), k->attn_norm, A(g, R_CUR));
            rms1(&E, A(g, R_MX), k->sc_norm, A(g, R_SHORT));      /* the router reads x of before the attention */
            enc_keys(&E, b, idx, 0);
            E.T = 1;
            const Buf x = row_of(A(g, R_MX), lr), sh = row_of(A(g, R_SHORT), lr);
            mv(&E, &k->router, sh, A(g, R_LOGIT_E), 0, 0);
            const uint32_t gate = enc_route(&E, &G, g->mtp_layer, g->n_moe + i, k, base);
            enc_attend(&E, b, idx + lr, row_of(A(g, R_CUR), lr), 0);
            add1(&E, x, A(g, R_UPD));
            rms1(&E, x, k->ffn_norm, A(g, R_CUR));
            mv(&E, &k->sh_w1, A(g, R_CUR), A(g, R_H), 1, 0);
            mv(&E, &k->sh_w2, A(g, R_H), A(g, R_UPD), 0, 0);
            mv(&E, &k->lat_down, sh, A(g, R_LAT), 0, 0);
            enc_experts(&E, &G, gate, k, base);
            mv(&E, &k->lat_up, A(g, R_ACC), A(g, R_UPD), 0, 1);
            add1(&E, x, A(g, R_UPD));
            rms1(&E, x, m->mtp_norm, A(g, R_MH));                /* also the next draft's hidden */
            mv(&E, &head, A(g, R_MH), A(g, R_LOGITS), 0, 0);
            VecArgs aa = {head.rows, 0, 0, 0, g->a_ld[R_LOGITS], 0, 0, 0};
            bind(&E, A(g, R_LOGITS), 0); bind(&E, (Buf){g->ids_host, (IDS_DRAFT + i) * 4, 0}, 1); args(&E, &aa, sizeof aa, 2);
            grid(&E, K_ARGMAX, MTLSizeMake(1, 1, 1), 1024);
        }
    }
    *E_ = E;
    *G_ = G;
}

int m5_gpu_draft(M5Gpu *g, const int32_t *next, uint32_t n_pairs, uint32_t depth, uint32_t head_rows,
                 int32_t *drafts, char *err, size_t cap) {
    if (draft_check(g, n_pairs, depth, err, cap)) return -1;
    @autoreleasepool {
        int32_t *ids = g->ids_host.contents;
        memcpy(ids, next, n_pairs * sizeof(int32_t));
        Enc E = {g, [g->queue commandBuffer], nil, n_pairs};
        new_encoder(&E);
        const uint64_t base = g->event_value;
        Gates G = {0};
        encode_draft(g, &E, &G, base, n_pairs, depth, head_rows);
        if (run_gated(g, &E, &G, base, err, cap)) return -1;
        memcpy(drafts, ids + IDS_DRAFT, depth * sizeof(int32_t));
        return 0;
    }
}

/* The draft command is committed, then the step's, which reads the drafts where the draft command
 * wrote them: the GPU goes from one to the other while the host serves the gates of both. */
int m5_gpu_spec(M5Gpu *g, const int32_t *pairs, uint32_t n_pairs, uint32_t depth, uint32_t head_rows,
                float *logits, int32_t *drafts, int32_t *greedy, double *draft_s, char *err, size_t cap) {
    if (draft_check(g, n_pairs, depth, err, cap)) return -1;
    if (depth + 1 > m5_gpu_max_rows(g)) return fail(err, cap, "m5 gpu: %u rows do not fit at position %u", depth + 1, g->pos);
    @autoreleasepool {
        int32_t *ids = g->ids_host.contents;
        memcpy(ids, pairs, n_pairs * sizeof(int32_t));
        ids[IDS_STEP] = pairs[n_pairs - 1];
        Enc D = {g, [g->queue commandBuffer], nil, n_pairs};
        new_encoder(&D);
        const uint64_t base_d = g->event_value;
        Gates GD = {0};
        encode_draft(g, &D, &GD, base_d, n_pairs, depth, head_rows);
        commit_cmd(g, &D, &GD, base_d);
        Enc S = {g, [g->queue commandBuffer], nil, depth + 1};
        new_encoder(&S);
        const uint64_t base_s = g->event_value;
        Gates GS = {0};
        encode_step(g, &S, &GS, base_s, IDS_STEP, 0);
        commit_cmd(g, &S, &GS, base_s);
        if (serve(g, D.cb, &GD, base_d, err, cap)) {
            g->event.signaledValue = g->event_value;              /* let the step's command finish too */
            [S.cb waitUntilCompleted];
            return -1;
        }
        if (draft_s) *draft_s = g->last_seconds;
        if (serve(g, S.cb, &GS, base_s, err, cap)) return -1;
        memcpy(drafts, ids + IDS_DRAFT, depth * sizeof(int32_t));
        finish_step(g, depth + 1, logits, NULL, greedy);
        return 0;
    }
}

/* ================================================================== prefill */

static Buf P(M5Gpu *g, size_t floats) { return (Buf){g->pact, floats * sizeof(float), 0}; }

/* Y (+)= act(X W^T) for T token rows; ldx, ldy in floats. */
static void mm(Enc *E, const M5Mat *w, Buf x, uint32_t ldx, Buf y, uint32_t ldy, uint32_t T, uint32_t act, uint32_t accumulate) {
    MmArgs a = {w->rows, w->cols, T, act, accumulate, E->g->m->c.clamp, ldx, ldy};
    bind(E, W(E->g, w->data), 0); bind(E, x, 1); bind(E, y, 2); args(E, &a, sizeof a, 3);
    if (w->type == 8) grid(E, K_MM_Q8, MTLSizeMake((w->rows + 31) / 32, (T + 31) / 32, 1), 128);
    else grid(E, K_MM_F32, MTLSizeMake((w->rows + 3) / 4, T, 1), 128);
}

static void read_t(Enc *E, uint32_t T, const float *r, const float *norm, Buf out, const float *r2, const float *norm2, Buf out2) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, g->m->c.streams, g->m->c.eps, r2 != NULL, 0, 0, 0, 0};
    bind(E, P(g, g->p_streams), 0); bind(E, W(g, r), 1); bind(E, W(g, norm), 2); bind(E, out, 3);
    bind(E, W(g, r2 ? r2 : r), 4); bind(E, W(g, norm2 ? norm2 : norm), 5); bind(E, r2 ? out2 : out, 6);
    args(E, &a, sizeof a, 7);
    grid(E, K_READ_T, MTLSizeMake(T, 1, 1), 1024);
}

static void write_t(Enc *E, uint32_t T, const M5Conn *c) {
    M5Gpu *g = E->g;
    VecArgs a = {g->m->c.hidden, g->m->c.streams, 0, 0, 0, 0, 0, 0};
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
    GdpArgs ga = {H, c->gdp_dk, c->gdp_dv, c->gdp_steps, c->gdp_conv, C, c->eps, T, 0, 0, 0, 0};
    Buf cur = P(g, g->p_cur);
    mm(E, &k->gq, cur, D, P(g, g->p_qkv), C, T, 0, 0);
    mm(E, &k->gk, cur, D, P(g, g->p_qkv + dq), C, T, 0, 0);
    mm(E, &k->gv, cur, D, P(g, g->p_qkv + dq + dk), C, T, 0, 0);
    mm(E, &k->gdecay, cur, D, P(g, g->p_decay), H, T, 0, 0);
    mm(E, &k->gbeta, cur, D, P(g, g->p_beta), c->gdp_steps * H, T, 0, 0);
    mm(E, &k->ggate, cur, D, P(g, g->p_gate), H * c->gdp_dv, T, 0, 0);
    bind(E, P(g, g->p_qkv), 0); bind(E, conv_live(g, b), 1); bind(E, W(g, k->conv), 2);
    bind(E, P(g, g->p_mixed), 3); args(E, &ga, sizeof ga, 4);
    threads(E, K_CONV_T, C);
    bind(E, P(g, g->p_mixed), 0); args(E, &ga, sizeof ga, 1);
    grid(E, K_QKNORM_T, MTLSizeMake(H + c->gdp_steps * H, T, 1), 32);
    bind(E, P(g, g->p_mixed), 0); bind(E, state_live(g, b), 1); bind(E, P(g, g->p_decay), 2);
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
    mm(E, &k->ak, cur, D, (Buf){g->kv, (g->k_off[b] + (size_t)g->pos * hd) * 4, 0}, hd, T, 0, 0);
    mm(E, &k->av, cur, D, (Buf){g->kv, (g->v_off[b] + (size_t)g->pos * hd) * 4, 0}, hd, T, 0, 0);
    mm(E, &k->ik, cur, D, P(g, g->p_tmp), c->dsa_dim, T, 0, 0);
    VecArgs la = {c->dsa_dim, 1, c->dsa_eps, 0, 0, 0, 0, 0};
    bind(E, P(g, g->p_tmp), 0); bind(E, W(g, k->ik_norm_w), 1); bind(E, W(g, k->ik_norm_b), 2);
    bind(E, (Buf){g->kv, (g->ik_off[b] + (size_t)g->pos * c->dsa_dim) * 4, 0}, 3); args(E, &la, sizeof la, 4);
    grid(E, K_LNORM_T, MTLSizeMake(T, 1, 1), 128);
    if (g->pos + 1 > c->dsa_topk) {               /* the whole command is past top_k (prefill splits there) */
        select_positions(E, b, cur, T, g->pos);
        AttArgs sa = {c->heads, hd, c->dsa_topk, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
        bind(E, P(g, g->p_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4, 0}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4, 0}, 2);
        bind(E, P(g, g->p_o), 3); bind(E, (Buf){g->sel, 0, 0}, 4); args(E, &sa, sizeof sa, 5);
        grid(E, K_ATTEND_SEL, MTLSizeMake(c->heads, T, 1), 512);
    } else {
        AttArgs aa = {c->heads, hd, 0, g->pos, 1.0f / sqrtf((float)hd), 0, c->dsa_dim, 0};
        bind(E, P(g, g->p_q), 0); bind(E, (Buf){g->kv, g->k_off[b] * 4, 0}, 1); bind(E, (Buf){g->kv, g->v_off[b] * 4, 0}, 2);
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
 * made resident, the pairs sorted by expert, and tiles of up to 32 pairs of one expert (slot, first
 * pair, count) with the grids of m5_expert_mm. */
static int group_layer(M5Gpu *g, uint32_t l, uint32_t T, uint32_t *slots_out, size_t *n_slots) {
    const M5Config *c = &g->m->c;
    const uint32_t U = c->used, n = T * U;
    const int32_t *ids = (const int32_t *)g->proutes.contents + (size_t)l * g->tmax * U * 2;
    uint32_t *key = malloc(n * sizeof(uint32_t)), *uniq_slot = malloc(n * sizeof(uint32_t));
    int32_t *uniq = malloc(n * sizeof(int32_t));
    if (!key || !uniq || !uniq_slot) { free(key); free(uniq); free(uniq_slot); return -1; }
    for (uint32_t i = 0; i < n; i++) key[i] = (uint32_t)ids[i] << 16 | i;    /* expert, then pair */
    qsort(key, n, sizeof *key, cmp_u32);
    uint32_t nu = 0;
    for (uint32_t i = 0; i < n; i++)
        if (!i || key[i] >> 16 != key[i - 1] >> 16) uniq[nu++] = (int32_t)(key[i] >> 16);
    if (m5_pool_acquire(g->pool, l, uniq, nu, uniq_slot)) { free(key); free(uniq); free(uniq_slot); return -1; }
    uint32_t *groups = (uint32_t *)g->pgroups.contents + (size_t)l * g->tmax * U * 3;
    uint32_t *pairs = (uint32_t *)g->ppairs.contents + (size_t)l * g->tmax * U;
    uint32_t gi = 0, nt = 0;
    for (uint32_t i = 0; i < n; i++) {
        const int start = !i || key[i] >> 16 != key[i - 1] >> 16;
        if (start) gi++;
        if (start || groups[(nt - 1) * 3 + 2] == 32) {
            groups[nt * 3] = uniq_slot[gi - 1];
            groups[nt * 3 + 1] = i;
            groups[nt * 3 + 2] = 0;
            nt++;
        }
        groups[(nt - 1) * 3 + 2]++;
        pairs[i] = key[i] & 0xffffu;
    }
    uint32_t *grid3 = (uint32_t *)g->pgrid.contents + (size_t)l * 6;
    const M5Block *k = NULL;
    for (uint32_t b = 0; b < c->blocks; b++) if (c->ffn[b] == 'E' && g->moe_index[b] == l) k = &g->m->b[b];
    grid3[0] = k->ex_w1.rows / 32; grid3[1] = nt; grid3[2] = 1;
    grid3[3] = k->ex_w2.rows / 32; grid3[4] = nt; grid3[5] = 1;
    memcpy(slots_out, uniq_slot, nu * sizeof(uint32_t));
    *n_slots = nu;
    free(key); free(uniq); free(uniq_slot);
    return 0;
}

/* The MTP keys of a prefill command's T rows (positions s..s+T-1, s = g->pos): pair j = (hidden of
 * position s+j-1, token s+j) at index s+j-1; row 0 pairs with the hidden kept from before (R_HFIN),
 * if any. */
static void mtp_fill(Enc *E, uint32_t T) {
    M5Gpu *g = E->g;
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    const uint32_t D = c->hidden, b = c->blocks, hd = c->head_dim, id = c->dsa_dim, j0 = g->h_rows ? 0 : 1;
    const M5Block *k = &m->b[b];
    const Buf hf = {g->pact, g->p_hf * 4, D}, emb = {g->pact, g->p_upd * 4, D}, cat = {g->pact, g->p_cat * 4, 2 * D};
    const Buf x = {g->pact, g->p_short * 4, D}, cur = {g->pact, g->p_cur * 4, D}, tmp = {g->pact, g->p_tmp * 4, id};
    E->T = T;                                     /* the row kernels take any T; mv is not used here */
    read_norm(E, (Buf){g->pact, g->p_streams * 4, c->streams * D}, c->streams, m->output_read, m->output_norm, hf, NULL, NULL, hf);
    VecArgs ea = {D, 1, 0, 0, 0, 0, 0, 0};
    bind(E, W(g, m->embed.data), 0); bind(E, (Buf){g->ptok, 0, 0}, 1); bind(E, emb, 2); args(E, &ea, sizeof ea, 3);
    threads2(E, K_EMBED, D, T);
    if (T <= j0) { E->T = 1; return; }
    rms1(E, emb, m->mtp_norm_e, cat);
    Buf cat_h = cat;
    cat_h.off += D * 4;
    if (!j0) { E->T = 1; rms1(E, row_of(A(g, R_HFIN), g->h_rows - 1), m->mtp_norm_h, cat_h); }
    if (T > 1) { E->T = T - 1; rms1(E, hf, m->mtp_norm_h, row_of(cat_h, 1)); }
    const uint32_t n = T - j0, at = g->pos - 1 + j0;
    mm(E, &m->mtp_linear, row_of(cat, j0), 2 * D, row_of(x, j0), D, n, 0, 0);
    E->T = n;
    rms1(E, row_of(x, j0), k->attn_norm, row_of(cur, j0));
    mm(E, &k->ak, row_of(cur, j0), D, KV(g, g->k_off[b] + (size_t)at * hd, hd), hd, n, 0, 0);
    mm(E, &k->av, row_of(cur, j0), D, KV(g, g->v_off[b] + (size_t)at * hd, hd), hd, n, 0, 0);
    mm(E, &k->ik, row_of(cur, j0), D, tmp, id, n, 0, 0);
    VecArgs la = {id, 1, c->dsa_eps, 0, 0, 0, 0, 0};
    bind(E, tmp, 0); bind(E, W(g, k->ik_norm_w), 1); bind(E, W(g, k->ik_norm_b), 2);
    bind(E, KV(g, g->ik_off[b] + (size_t)at * id, id), 3); args(E, &la, sizeof la, 4);
    grid(E, K_LNORM_T, MTLSizeMake(n, 1, 1), 128);
    E->T = 1;
}

static int prefill_chunk(M5Gpu *g, const int32_t *tokens, uint32_t T, int more, float *logits, int32_t *greedy, char *err, size_t cap) {
    const M5Model *m = g->m;
    const M5Config *c = &m->c;
    const uint32_t D = c->hidden, S = c->streams, U = c->used;
    memcpy(g->ptok.contents, tokens, T * sizeof(int32_t));
    Enc E = {g, [g->queue commandBuffer], nil, 1};
    new_encoder(&E);
    VecArgs ea = {D, S, 0, 0, 0, 0, 0, 0};
    bind(&E, W(g, m->embed.data), 0); bind(&E, (Buf){g->ptok, 0, 0}, 1); bind(&E, P(g, g->p_streams), 2);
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
            const size_t at = (size_t)l * g->tmax * U * 8;
            bind(&E, P(g, g->p_logit_e), 0); bind(&E, W(g, k->router_bias), 1);
            bind(&E, (Buf){g->proutes, at, 0}, 2); bind(&E, (Buf){g->proutes, at + (size_t)g->tmax * U * 4, 0}, 3);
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
            const size_t gat = (size_t)l * g->tmax * U * 3 * 4, pat = (size_t)l * g->tmax * U * 4, rat = (size_t)l * g->tmax * U * 8;
            const Buf wts = {g->proutes, rat + (size_t)g->tmax * U * 4, 0};
            GroupArgs ua = {k->ex_w1.rows, k->ex_w1.cols, 0, U, c->clamp, 1, {0}};
            bind(&E, (Buf){g->pool_buf[0], 0, 0}, 0); bind(&E, P(g, g->p_lat), 1); bind(&E, P(g, g->p_eh), 2);
            bind(&E, (Buf){g->pgroups, gat, 0}, 3); bind(&E, (Buf){g->ppairs, pat, 0}, 4); bind(&E, wts, 5);
            args(&E, &ua, sizeof ua, 6);
            [E.e setComputePipelineState:g->pso[K_EMM]];
            [E.e dispatchThreadgroupsWithIndirectBuffer:g->pgrid indirectBufferOffset:(size_t)l * 24 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            GroupArgs da = {k->ex_w2.rows, k->ex_w2.cols, 0, U, c->clamp, 0, {0}};
            bind(&E, (Buf){g->pool_buf[1], 0, 0}, 0); bind(&E, P(g, g->p_eh), 1); bind(&E, P(g, g->p_ey), 2);
            bind(&E, (Buf){g->pgroups, gat, 0}, 3); bind(&E, (Buf){g->ppairs, pat, 0}, 4); bind(&E, wts, 5);
            args(&E, &da, sizeof da, 6);
            [E.e dispatchThreadgroupsWithIndirectBuffer:g->pgrid indirectBufferOffset:(size_t)l * 24 + 12 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            VecArgs sa = {Lt, U, c->eps, 0, 0, 0, 0, 0};
            bind(&E, P(g, g->p_ey), 0); bind(&E, W(g, k->lat_norm), 1); bind(&E, P(g, g->p_acc), 2); args(&E, &sa, sizeof sa, 3);
            grid(&E, K_ESUM_T, MTLSizeMake(T, 1, 1), 256);
            mm(&E, &k->lat_up, P(g, g->p_acc), Lt, P(g, g->p_upd), D, T, 0, 1);
        }
        if (c->ffn[b]) write_t(&E, T, &k->ffn_conn);
    }
    if (m->has_mtp) mtp_fill(&E, T);
    /* the head on the last token only */
    {
        VecArgs a = {D, S, c->eps, 0, 0, 0, 0, 0};
        Buf st = P(g, g->p_streams + (size_t)(T - 1) * S * D);
        bind(&E, st, 0); bind(&E, W(g, m->output_read), 1); bind(&E, W(g, m->output_norm), 2); bind(&E, A(g, R_HFIN), 3);
        bind(&E, W(g, m->output_read), 4); bind(&E, W(g, m->output_norm), 5); bind(&E, A(g, R_HFIN), 6);
        args(&E, &a, sizeof a, 7);
        grid(&E, K_READ, MTLSizeMake(1, 1, 1), 1024);
        mv(&E, &m->output, A(g, R_HFIN), A(g, R_LOGITS), 0, 0);
        VecArgs aa = {c->vocab, 0, 0, 0, 0, 0, 0, 0};
        bind(&E, A(g, R_LOGITS), 0); bind(&E, (Buf){g->ids_host, 64, 0}, 1); args(&E, &aa, sizeof aa, 2);
        grid(&E, K_ARGMAX, MTLSizeMake(1, 1, 1), 1024);
    }
    [E.e endEncoding];
    [E.cb commit];
    /* A command followed by more of the prompt sends its experts first to evict (m5_pool.h). The
     * prompt's last keeps them, for the decode that follows (it needs every layer; keeping the early
     * layers' experts, as the cyclic order does, cost the decode after a long prompt 15-30%). */
    const int cyclic = more;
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
        if (cyclic) m5_pool_release_first(g->pool, prev, n_prev); else m5_pool_release(g->pool, prev, n_prev);
        if (group_layer(g, l, T, held, &n_held)) { bad = 2; break; }
        uint32_t *t = prev; prev = held; held = t;
        n_prev = n_held;
        g->event.signaledValue = base + 2 * l + 2;
    }
    if (bad) g->event.signaledValue = base + 2 * g->n_moe + 2;
    [E.cb waitUntilCompleted];
    if (prev && cyclic) m5_pool_release_first(g->pool, prev, n_prev);
    else if (prev) m5_pool_release(g->pool, prev, n_prev);
    free(held); free(prev);
    g->event_value = base + 2 * g->n_moe + 2;
    if (bad) return fail(err, cap, bad == 1 ? "m5 gpu: router event never came" : "m5 gpu: expert pool failed");
    if (E.cb.error) return fail(err, cap, "m5 gpu: %s", E.cb.error.localizedDescription.UTF8String);
    g->last_seconds = E.cb.GPUEndTime - E.cb.GPUStartTime;
    if (logits) memcpy(logits, (const float *)g->act.contents + g->a_off[R_LOGITS], (size_t)c->vocab * sizeof(float));
    if (greedy) *greedy = ((const int32_t *)g->ids_host.contents)[16];
    g->step_rows = 0;
    g->h_rows = 1;                                /* R_HFIN row 0: the hidden of the last row */
    g->pos += T;
    return 0;
}

enum { TAIL = 128 };

int m5_gpu_prefill(M5Gpu *g, const int32_t *tokens, uint32_t n, float *logits, int32_t *greedy, char *err, size_t cap) {
    const M5Config *c = &g->m->c;
    if (g->pos + n > g->n_ctx) return fail(err, cap, "m5 gpu: context full (%u)", g->n_ctx);
    @autoreleasepool {
        double gpu = 0;
        for (uint32_t done = 0; done < n;) {
            uint32_t T = n - done < g->tmax ? n - done : g->tmax;
            /* a command is all dense or all sparse attention: split at position top_k */
            if (g->pos < c->dsa_topk && g->pos + T > c->dsa_topk) T = c->dsa_topk - g->pos;
            /* the prompt's last 128 tokens in a command of their own, which keeps its experts: the
             * pool then holds those of the last tokens in every layer, as the decode wants */
            if (!g->prefill_more && done + T == n && T > TAIL) T -= TAIL;
            const int last = done + T == n;
            if (prefill_chunk(g, tokens + done, T, !last || g->prefill_more, last ? logits : NULL, last ? greedy : NULL, err, cap)) return -1;
            gpu += g->last_seconds;
            done += T;
        }
        g->last_seconds = gpu;                     /* the whole prompt's GPU time */
    }
    return 0;
}

/* The indexer for T token rows of x (positions pos..pos+T-1, keys already in the cache): their
 * scores over every earlier position, then the top_k of each into sel. Uses the prefill regions
 * p_xn, p_qi, p_iw (T <= tmax). */
static void select_positions(Enc *E, uint32_t b, Buf x, uint32_t T, uint32_t pos) {
    M5Gpu *g = E->g;
    const M5Config *c = &g->m->c;
    const M5Block *k = &g->m->b[b];
    const uint32_t D = c->hidden, ih = c->dsa_heads, id = c->dsa_dim;
    VecArgs la = {D, 1, c->dsa_eps, 0, 0, 0, 0, 0};
    bind(E, x, 0); bind(E, W(g, k->iq_norm_w), 1); bind(E, W(g, k->iq_norm_b), 2); bind(E, P(g, g->p_xn), 3);
    args(E, &la, sizeof la, 4);
    grid(E, K_LNORM_T, MTLSizeMake(T, 1, 1), 1024);
    mm(E, &k->iq, P(g, g->p_xn), D, P(g, g->p_qi), ih * id, T, 0, 0);
    mm(E, &k->iw, x, D, P(g, g->p_iw), ih, T, 0, 0);
    IdxArgs ia = {ih, id, T, pos, 1.0f / sqrtf((float)(id * ih)), c->dsa_topk, g->n_ctx, 0};
    bind(E, P(g, g->p_qi), 0); bind(E, P(g, g->p_iw), 1); bind(E, (Buf){g->kv, g->ik_off[b] * 4, 0}, 2);
    bind(E, (Buf){g->scores, 0, 0}, 3); args(E, &ia, sizeof ia, 4);
    [E->e setComputePipelineState:g->pso[K_IDX_SCORES]];
    [E->e dispatchThreads:MTLSizeMake(pos + T, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    bind(E, (Buf){g->scores, 0, 0}, 0); bind(E, (Buf){g->sel, 0, 0}, 1); args(E, &ia, sizeof ia, 2);
    grid(E, K_TOPK, MTLSizeMake(T, 1, 1), 1024);
}
