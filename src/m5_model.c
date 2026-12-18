/* Loading the Mistral 5 Nano GGUF: the configuration from the metadata and every tensor found by
 * name and checked against it (principle 5). Matrices and vectors stay in the read-only mapping. */
#include "m5_model.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

typedef struct { const Gguf *g; char *err; size_t cap; int bad; } Meta;

static uint32_t u32(Meta *M, const char *key) {
    char k[96];
    uint32_t v = 0;
    snprintf(k, sizeof k, "nemochonk.%s", key);
    if (!M->bad && !gguf_u32(M->g, k, &v)) M->bad = fail(M->err, M->cap, "m5: missing %s", k);
    return v;
}

static float f32(Meta *M, const char *key) {
    char k[96];
    float v = 0;
    snprintf(k, sizeof k, "nemochonk.%s", key);
    if (!M->bad && !gguf_f32(M->g, k, &v)) M->bad = fail(M->err, M->cap, "m5: missing %s", k);
    return v;
}

static int flag(Meta *M, const char *key) {
    char k[96];
    snprintf(k, sizeof k, "nemochonk.%s", key);
    for (size_t i = 0; i < M->g->metadata_count; i++)
        if (!strcmp(M->g->metadata[i].name, k) && M->g->metadata[i].type == 7)
            return ((const uint8_t *)M->g->header)[M->g->metadata[i].offset] != 0;
    if (!M->bad) M->bad = fail(M->err, M->cap, "m5: missing %s", k);
    return 0;
}

int m5_config_read(const Gguf *g, M5Config *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c);
    if (strcmp(g->architecture, "nemochonk")) return fail(err, cap, "m5: architecture %s", g->architecture);
    Meta M = {g, err, cap, 0};
    c->hidden = u32(&M, "embedding_length");
    c->blocks = u32(&M, "block_count");
    c->vocab = u32(&M, "vocab_size");
    c->ctx = u32(&M, "context_length");
    c->eps = f32(&M, "rms_eps");
    c->clamp = f32(&M, "squared_relu_clamp");
    c->heads = u32(&M, "attention.head_count");
    c->kv_heads = u32(&M, "attention.head_count_kv");
    c->head_dim = u32(&M, "attention.head_dim");
    c->ffn_hidden = u32(&M, "feed_forward_length");
    c->gdp_heads = u32(&M, "gdp.head_count");
    c->gdp_dk = u32(&M, "gdp.key_dim");
    c->gdp_dv = u32(&M, "gdp.value_dim");
    c->gdp_conv = u32(&M, "gdp.conv_kernel");
    c->gdp_steps = u32(&M, "gdp.householder");
    c->dsa_topk = u32(&M, "dsa.top_k");
    c->dsa_heads = u32(&M, "dsa.head_count");
    c->dsa_dim = u32(&M, "dsa.head_dim");
    c->dsa_eps = f32(&M, "dsa.norm_eps");
    c->experts = u32(&M, "moe.expert_count");
    c->used = u32(&M, "moe.expert_used_count");
    c->routed_scale = f32(&M, "moe.routed_scale");
    c->expert_hidden = u32(&M, "moe.expert_hidden");
    c->latent = u32(&M, "moe.latent_dim");
    c->normalize_weights = flag(&M, "moe.normalize_weights");
    c->bias_on_logits = flag(&M, "moe.bias_on_logits");
    c->streams = u32(&M, "wide.streams");
    if (M.bad) return -1;
    size_t n;
    const char *p = gguf_text(g, "nemochonk.block_pattern", &n);
    if (!p) return fail(err, cap, "m5: missing block_pattern");
    uint32_t b = 0;
    for (size_t i = 0; i < n; b++) {                     /* blocks are [M*][-E]? */
        if (b >= M5_MAX_BLOCKS || (p[i] != 'M' && p[i] != '*')) return fail(err, cap, "m5: bad block pattern");
        c->mixer[b] = p[i++];
        if (i < n && (p[i] == '-' || p[i] == 'E')) c->ffn[b] = p[i++];
    }
    if (b != c->blocks) return fail(err, cap, "m5: pattern has %u blocks, block_count %u", b, c->blocks);
    if (c->streams > M5_MAX_STREAMS || c->kv_heads != 1 || c->gdp_dk % 32 || c->latent % 32 ||
        c->expert_hidden % 32 || c->hidden % 32 || c->used > 16)
        return fail(err, cap, "m5: unsupported shape");
    return 0;
}

static const GgufTensor *find(const Gguf *g, const char *name) {
    for (size_t i = 0; i < g->tensor_count; i++)
        if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

typedef struct { M5Model *m; char *err; size_t cap; int bad; char name[128]; } Loader;

static const GgufTensor *need(Loader *L, uint32_t rank, size_t d0, size_t d1, size_t d2) {
    if (L->bad) return NULL;
    const GgufTensor *t = find(&L->m->g, L->name);
    size_t want[3] = {d0, d1, d2};
    if (!t) { L->bad = fail(L->err, L->cap, "m5: missing tensor %s", L->name); return NULL; }
    if (t->rank != rank) { L->bad = fail(L->err, L->cap, "m5: %s: rank %u, expected %u", L->name, t->rank, rank); return NULL; }
    for (uint32_t d = 0; d < rank; d++)
        if (t->shape[d] != want[d]) {
            L->bad = fail(L->err, L->cap, "m5: %s: dim %u is %zu, expected %zu", L->name, d, t->shape[d], want[d]);
            return NULL;
        }
    return t;
}

static M5Mat mat(Loader *L, uint32_t rows, uint32_t cols, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(L->name, sizeof L->name, fmt, ap);
    va_end(ap);
    const GgufTensor *t = need(L, 2, cols, rows, 0);
    if (!t) return (M5Mat){0};
    if (t->type != 8 && t->type != 0) { L->bad = fail(L->err, L->cap, "m5: %s: type %u", L->name, t->type); return (M5Mat){0}; }
    return (M5Mat){L->m->map + t->file_offset, t->type, rows, cols};
}

static const float *vec(Loader *L, uint32_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(L->name, sizeof L->name, fmt, ap);
    va_end(ap);
    const GgufTensor *t = need(L, 1, n, 0, 0);
    if (!t) return NULL;
    if (t->type != 0) { L->bad = fail(L->err, L->cap, "m5: %s: type %u", L->name, t->type); return NULL; }
    return (const float *)(L->m->map + t->file_offset);
}

static const float *conv(Loader *L, uint32_t channels, uint32_t taps, const char *p) {
    snprintf(L->name, sizeof L->name, "%s.gdp.conv.weight", p);
    const GgufTensor *t = need(L, 2, taps, channels, 0);
    if (t && t->type != 0) L->bad = fail(L->err, L->cap, "m5: %s: type %u", L->name, t->type);
    return t && !L->bad ? (const float *)(L->m->map + t->file_offset) : NULL;
}

static M5Experts experts(Loader *L, const char *p, const char *which, uint32_t rows, uint32_t cols) {
    snprintf(L->name, sizeof L->name, "%s.experts.%s.weight", p, which);
    const GgufTensor *t = need(L, 3, cols, rows, L->m->c.experts);
    if (!t) return (M5Experts){0};
    if (t->type != 39) { L->bad = fail(L->err, L->cap, "m5: %s: type %u, expected MXFP4", L->name, t->type); return (M5Experts){0}; }
    return (M5Experts){L->m->map + t->file_offset, L->m->c.experts, rows, cols};
}

static M5Conn connection(Loader *L, const char *p, const char *name) {
    uint32_t S = L->m->c.streams;
    return (M5Conn){vec(L, S, "%s.%s.read", p, name), vec(L, S, "%s.%s.write", p, name),
                    vec(L, S, "%s.%s.retain", p, name)};
}

/* Block b (its tensors under prefix p: "blk.N", or "mtp" for the MTP layer, which has one stream and
 * so no stream connections). */
static void load_block(Loader *L, uint32_t b, const char *p, int streams) {
    const M5Config *c = &L->m->c;
    M5Block *k = &L->m->b[b];
    uint32_t D = c->hidden, H = c->gdp_heads, R = c->gdp_steps;
    k->attn_norm = vec(L, D, "%s.attn_norm.weight", p);
    if (streams) k->attn_conn = connection(L, p, "attention_conn");
    if (c->mixer[b] == 'M') {
        k->gq = mat(L, H * c->gdp_dk, D, "%s.gdp.q.weight", p);
        k->gk = mat(L, R * H * c->gdp_dk, D, "%s.gdp.k.weight", p);
        k->gv = mat(L, R * H * c->gdp_dv, D, "%s.gdp.v.weight", p);
        k->gbeta = mat(L, R * H, D, "%s.gdp.beta.weight", p);
        k->gdecay = mat(L, H, D, "%s.gdp.decay.weight", p);
        k->ggate = mat(L, H * c->gdp_dv, D, "%s.gdp.gate.weight", p);
        k->go = mat(L, D, H * c->gdp_dv, "%s.gdp.o.weight", p);
        k->conv = conv(L, H * c->gdp_dk + R * H * (c->gdp_dk + c->gdp_dv), c->gdp_conv, p);
        k->a_log = vec(L, H, "%s.gdp.a_log", p);
        k->dt_bias = vec(L, H, "%s.gdp.dt_bias", p);
        k->o_norm = vec(L, H * c->gdp_dv, "%s.gdp.o_norm.weight", p);
    } else {
        uint32_t hd = c->head_dim, ih = c->dsa_heads, id = c->dsa_dim;
        k->aq = mat(L, c->heads * hd, D, "%s.attn.q.weight", p);
        k->ak = mat(L, c->kv_heads * hd, D, "%s.attn.k.weight", p);
        k->av = mat(L, c->kv_heads * hd, D, "%s.attn.v.weight", p);
        k->ao = mat(L, D, c->heads * hd, "%s.attn.o.weight", p);
        k->iq_norm_w = vec(L, D, "%s.idx.q_norm.weight", p);
        k->iq_norm_b = vec(L, D, "%s.idx.q_norm.bias", p);
        k->iq = mat(L, ih * id, D, "%s.idx.q.weight", p);
        k->ik = mat(L, id, D, "%s.idx.k.weight", p);
        k->ik_norm_w = vec(L, id, "%s.idx.k_norm.weight", p);
        k->ik_norm_b = vec(L, id, "%s.idx.k_norm.bias", p);
        k->iw = mat(L, ih, D, "%s.idx.w.weight", p);
    }
    if (!c->ffn[b]) return;
    k->ffn_norm = vec(L, D, "%s.ffn_norm.weight", p);
    if (streams) k->ffn_conn = connection(L, p, "ffn_conn");
    if (c->ffn[b] == '-') {
        k->w1 = mat(L, c->ffn_hidden, D, "%s.ffn.w1.weight", p);
        k->w2 = mat(L, D, c->ffn_hidden, "%s.ffn.w2.weight", p);
        return;
    }
    uint32_t E = c->experts, Lt = c->latent, F = c->expert_hidden;
    if (streams) k->sc_read = vec(L, c->streams, "%s.shortcut.read", p);
    k->sc_norm = vec(L, D, "%s.shortcut_norm.weight", p);
    k->router = mat(L, E, D, "%s.router.weight", p);
    k->router_bias = vec(L, E, "%s.router.bias", p);
    k->lat_down = mat(L, Lt, D, "%s.latent.down.weight", p);
    k->lat_up = mat(L, D, Lt, "%s.latent.up.weight", p);
    k->lat_norm = vec(L, Lt, "%s.latent.norm.weight", p);
    k->sh_w1 = mat(L, F, D, "%s.shared.w1.weight", p);
    k->sh_w2 = mat(L, D, F, "%s.shared.w2.weight", p);
    k->ex_w1 = experts(L, p, "w1", F, Lt);
    k->ex_w2 = experts(L, p, "w2", Lt, F);
}

int m5_model_open(const char *path, M5Model *m, char *err, size_t cap) {
    memset(m, 0, sizeof *m);
    gguf_open(path, &m->g);
    if (m5_config_read(&m->g, &m->c, err, cap)) { gguf_close(&m->g); return -1; }
    m->map_size = m->g.file_size;
    void *map = mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, m->g.fd, 0);
    if (map == MAP_FAILED) { gguf_close(&m->g); return fail(err, cap, "m5: cannot map %s", path); }
    m->map = map;
    /* tests only: a smaller indexer top_k exercises the sparse attention on short prompts */
    const char *topk = getenv("PICOFORGE_M5_TOPK");
    if (topk && atoi(topk) > 0) m->c.dsa_topk = (uint32_t)atoi(topk);
    const M5Config *c = &m->c;
    Loader L = {m, err, cap, 0, {0}};
    m->embed = mat(&L, c->vocab, c->hidden, "token_embd.weight");
    m->output = mat(&L, c->vocab, c->hidden, "output.weight");
    m->output_norm = vec(&L, c->hidden, "output_norm.weight");
    m->output_read = vec(&L, c->streams, "output_read");
    for (uint32_t b = 0; b < c->blocks && !L.bad; b++) {
        char p[16];
        snprintf(p, sizeof p, "blk.%u", b);
        load_block(&L, b, p, 1);
    }
    /* the MTP layer (draft head of speculative decoding), in block slot c->blocks */
    if (!L.bad && find(&m->g, "mtp.linear.weight") && c->blocks < M5_MAX_BLOCKS) {
        m->c.mixer[c->blocks] = '*';
        m->c.ffn[c->blocks] = 'E';
        load_block(&L, c->blocks, "mtp", 0);
        m->mtp_linear = mat(&L, c->hidden, 2 * c->hidden, "mtp.linear.weight");
        m->mtp_norm_e = vec(&L, c->hidden, "mtp.norm_e.weight");
        m->mtp_norm_h = vec(&L, c->hidden, "mtp.norm_h.weight");
        m->mtp_norm = vec(&L, c->hidden, "mtp.norm.weight");
        m->has_mtp = !L.bad;
    }
    if (L.bad) { m5_model_close(m); return -1; }
    return 0;
}

void m5_model_close(M5Model *m) {
    if (m->map) munmap((void *)m->map, m->map_size);
    gguf_close(&m->g);
    memset(m, 0, sizeof *m);
}
