/* Loading the Inkling 2 GGUF: every tensor found by name and checked against the config shapes
 * (principle 5). Large matrices stay in the read-only file mapping; small BF16 vectors are
 * widened to float32 once. The caches of the decoding state are sized from the schedule. */
#include "ink2_model.h"
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static const GgufTensor *find(const Ink2Model *m, const char *name) {
    for (size_t i = 0; i < m->g.tensor_count; i++)
        if (!strcmp(m->g.tensors[i].name, name)) return &m->g.tensors[i];
    return NULL;
}

typedef struct { Ink2Model *m; char *err; size_t cap; int bad; } Loader;

static const GgufTensor *need(Loader *L, const char *name, uint32_t rank, size_t d0, size_t d1, size_t d2) {
    if (L->bad) return NULL;
    const GgufTensor *t = find(L->m, name);
    size_t want[3] = {d0, d1, d2};
    if (!t) { L->bad = fail(L->err, L->cap, "ink2: missing tensor %s", name); return NULL; }
    if (t->rank != rank) { L->bad = fail(L->err, L->cap, "ink2: %s: rank %u, expected %u", name, t->rank, rank); return NULL; }
    for (uint32_t d = 0; d < rank; d++)
        if (t->shape[d] != want[d]) {
            L->bad = fail(L->err, L->cap, "ink2: %s: dim %u is %zu, expected %zu", name, d, t->shape[d], want[d]);
            return NULL;
        }
    return t;
}

/* A [rows, cols] BF16/F32 matrix (GGUF dims cols, rows). */
static Ink2Mat mat(Loader *L, const char *name, uint32_t rows, uint32_t cols) {
    const GgufTensor *t = need(L, name, 2, cols, rows, 0);
    if (!t) return (Ink2Mat){0};
    if (t->type != 30 && t->type != 0) { L->bad = fail(L->err, L->cap, "ink2: %s: type %u", name, t->type); return (Ink2Mat){0}; }
    return (Ink2Mat){L->m->map + t->file_offset, t->type, rows, cols};
}

/* n float32 values (BF16 widened into an owned copy, F32 borrowed from the mapping). dims: GGUF order. */
static const float *vec(Loader *L, const char *name, uint32_t rank, size_t d0, size_t d1, size_t d2) {
    const GgufTensor *t = need(L, name, rank, d0, d1, d2);
    if (!t) return NULL;
    size_t n = d0 * (rank > 1 ? d1 : 1) * (rank > 2 ? d2 : 1);
    if (t->type == 0) return (const float *)(L->m->map + t->file_offset);
    if (t->type != 30) { L->bad = fail(L->err, L->cap, "ink2: %s: type %u", name, t->type); return NULL; }
    float *out = malloc(n * sizeof *out);
    float **list = realloc(L->m->owned, (L->m->n_owned + 1) * sizeof *list);
    if (!out || !list) { free(out); L->bad = fail(L->err, L->cap, "ink2: out of memory"); return NULL; }
    L->m->owned = list;
    list[L->m->n_owned++] = out;
    const uint16_t *src = (const uint16_t *)(L->m->map + t->file_offset);
    for (size_t i = 0; i < n; i++) out[i] = ink2_bf16(src[i]);
    return out;
}

static Ink2Experts experts(Loader *L, const char *base, uint32_t rows, uint32_t cols, uint32_t format) {
    char name[128];
    snprintf(name, sizeof name, "%s.weight", base);
    const GgufTensor *t = need(L, name, 3, cols, rows, L->m->c.experts);
    if (!t) return (Ink2Experts){0};
    if (t->type != format) { L->bad = fail(L->err, L->cap, "ink2: %s: type %u, config says %u", name, t->type, format); return (Ink2Experts){0}; }
    const float *factor = NULL;
    if (format == INK2_NVFP4) {
        snprintf(name, sizeof name, "%s.scale", base);
        const GgufTensor *f = need(L, name, 1, L->m->c.experts, 0, 0);
        if (f && f->type != 0) L->bad = fail(L->err, L->cap, "ink2: %s must be F32", name);
        if (f) factor = (const float *)(L->m->map + f->file_offset);
    }
    return (Ink2Experts){L->m->map + t->file_offset, factor, format, L->m->c.experts, rows, cols};
}

static void load_layer(Loader *L, uint32_t i) {
    const Ink2Config *c = &L->m->c;
    Ink2Layer *y = &L->m->layer[i];
    int full = c->full[i], loop = i >= c->loop_start && i < c->loop_end;
    uint32_t heads = full ? c->heads : c->heads_swa, kvh = full ? c->kv_heads : c->kv_heads_swa;
    uint32_t hd = full ? c->head_dim : c->head_dim_swa, H = c->hidden, extent = full ? c->rel_extent : c->window;
    char n[128];
#define NAME(suffix) (snprintf(n, sizeof n, "blk.%u." suffix, i), n)
    y->q = mat(L, NAME("attn_q.weight"), heads * hd, H);
    y->k = mat(L, NAME("attn_k.weight"), kvh * hd, H);
    y->v = mat(L, NAME("attn_v.weight"), kvh * hd, H);
    y->o = mat(L, NAME("attn_output.weight"), H, heads * hd);
    y->gate = mat(L, NAME("attn_gate.weight"), heads * hd, H);
    y->rel = mat(L, NAME("attn_rel.weight"), heads * c->rel_dim, H);
    y->sink = mat(L, NAME("attn_sink_proj.weight"), heads, H);
    y->router = mat(L, NAME("ffn_gate_inp.weight"), c->experts, H);
    y->q_clip = vec(L, NAME("attn_q_clip.weight"), 2, hd, heads, 0);
    y->rel_clip = vec(L, NAME("attn_rel_clip.weight"), 2, c->rel_dim, heads, 0);
    y->rel_bias = vec(L, NAME("attn_rel_bias.weight"), 2, extent, c->rel_dim, 0);
    y->post_attn_conv = vec(L, NAME("attn_post_conv.weight"), 2, c->conv_taps, H, 0);
    y->post_ffn_conv = vec(L, NAME("ffn_post_conv.weight"), 2, c->conv_taps, H, 0);
    y->ffn_norm = vec(L, NAME("ffn_norm.weight"), 1, H, 0, 0);
    y->router_bias = vec(L, NAME("exp_probs_b.bias"), 1, c->experts, 0, 0);
    y->ffn_query = vec(L, NAME("ffn_res_query.weight"), 1, H, 0, 0);
    if (i > 0) y->attn_query = full ? vec(L, NAME("attn_res_query.weight"), 2, H, 3, 0)
                                    : vec(L, NAME("attn_res_query.weight"), 1, H, 0, 0);
    if (full) {
        y->q_norm = vec(L, NAME("attn_q_inp_norm.weight"), 1, H, 0, 0);
        y->k_norm = vec(L, NAME("attn_k_inp_norm.weight"), 1, H, 0, 0);
        y->v_norm = vec(L, NAME("attn_v_inp_norm.weight"), 1, H, 0, 0);
        y->k_static = vec(L, NAME("attn_k_conv_static.weight"), 2, kvh * hd, c->conv_taps, 0);
        y->v_static = vec(L, NAME("attn_v_conv_static.weight"), 2, kvh * hd, c->conv_taps, 0);
        y->k_conv_proj = mat(L, NAME("attn_k_conv_proj.weight"), kvh * c->conv_taps, H);
        y->v_conv_proj = mat(L, NAME("attn_v_conv_proj.weight"), kvh * c->conv_taps, H);
    } else {
        y->attn_norm = vec(L, NAME("attn_norm.weight"), 1, H, 0, 0);
        y->k_conv = vec(L, NAME("attn_k_conv.weight"), 2, c->conv_taps, kvh * hd, 0);
        y->v_conv = vec(L, NAME("attn_v_conv.weight"), 2, c->conv_taps, kvh * hd, 0);
    }
    if (loop) {
        static const char *const which[INK2_CTRL_COUNT] = {"q", "k", "v", "ffn"};
        for (int k = 0; k < INK2_CTRL_COUNT; k++) {
            snprintf(n, sizeof n, "blk.%u.loop_%s_ctrl_down.weight", i, which[k]);
            y->ctrl_down[k] = mat(L, n, c->loop_rank, 2 * H);
            snprintf(n, sizeof n, "blk.%u.loop_%s_ctrl_forget.weight", i, which[k]);
            y->ctrl_forget[k] = mat(L, n, H, c->loop_rank);
            snprintf(n, sizeof n, "blk.%u.loop_%s_ctrl_gain.weight", i, which[k]);
            y->ctrl_gain[k] = mat(L, n, H, c->loop_rank);
        }
    }
    snprintf(n, sizeof n, "blk.%u.ffn_gate_up_exps", i);
    y->gate_up = experts(L, n, 2 * c->ffn, H, c->expert_format[i]);
    snprintf(n, sizeof n, "blk.%u.ffn_down_exps", i);
    y->down = experts(L, n, H, c->ffn, c->expert_format[i]);
#undef NAME
}

int ink2_model_open(const char *path, Ink2Model *m, char *err, size_t cap) {
    memset(m, 0, sizeof *m);
    gguf_open(path, &m->g);
    if (ink2_config_read(&m->g, &m->c, err, cap)) { gguf_close(&m->g); return -1; }
    m->map_size = m->g.file_size;
    void *map = mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, m->g.fd, 0);
    if (map == MAP_FAILED) { gguf_close(&m->g); return fail(err, cap, "ink2: cannot map %s", path); }
    m->map = map;
    const Ink2Config *c = &m->c;
    Loader L = {m, err, cap, 0};
    m->embed = mat(&L, "token_embd.weight", c->vocab, c->hidden);
    m->output = mat(&L, "output.weight", c->vocab_unpadded, c->hidden);
    m->embed_norm = vec(&L, "token_embd_norm.weight", 1, c->hidden, 0, 0);
    m->output_norm = vec(&L, "output_norm.weight", 1, c->hidden, 0, 0);
    m->output_query = vec(&L, "output_res_query.weight", 1, c->hidden, 0, 0);
    m->msg_query = vec(&L, "loop_msg_query.weight", 3, c->hidden, 4, c->loop_end - c->loop_start);
    for (uint32_t i = 0; i < c->layers && !L.bad; i++) load_layer(&L, i);
    m->n_steps = loop_schedule(c->layers, c->loop_start, c->loop_end, c->loop_passes, NULL, 0);
    m->steps = calloc(m->n_steps ? m->n_steps : 1, sizeof *m->steps);
    if (!L.bad && (!m->n_steps || !m->steps)) L.bad = fail(err, cap, "ink2: schedule");
    if (!L.bad) loop_schedule(c->layers, c->loop_start, c->loop_end, c->loop_passes, m->steps, m->n_steps);
    if (L.bad) { ink2_model_close(m); return -1; }
    return 0;
}

void ink2_model_close(Ink2Model *m) {
    for (size_t i = 0; i < m->n_owned; i++) free(m->owned[i]);
    free(m->owned);
    free(m->steps);
    if (m->map) munmap((void *)m->map, m->map_size);
    gguf_close(&m->g);
    memset(m, 0, sizeof *m);
}

/* Floats of per-token scratch for a context of n_ctx positions (ink2_cpu.c lays them out). */
size_t ink2_scratch_floats(const Ink2Config *c, uint32_t n_ctx);

int ink2_state_init(Ink2State *s, const Ink2Model *m, uint32_t n_ctx) {
    memset(s, 0, sizeof *s);
    s->n_ctx = n_ctx;
    size_t slots = m->n_steps;
    s->k = calloc(slots, sizeof *s->k);
    s->v = calloc(slots, sizeof *s->v);
    for (int j = 0; j < 4; j++) s->conv[j] = calloc(slots, sizeof *s->conv[j]);
    s->scratch = calloc(ink2_scratch_floats(&m->c, n_ctx), sizeof *s->scratch);
    if (!s->k || !s->v || !s->conv[0] || !s->conv[1] || !s->conv[2] || !s->conv[3] || !s->scratch) return -1;
    const Ink2Config *c = &m->c;
    for (size_t st = 0; st < m->n_steps; st++) {
        uint32_t i = m->steps[st].layer, slot = m->steps[st].slot;
        int full = c->full[i];
        size_t kv = (size_t)(full ? c->kv_heads * c->head_dim : c->kv_heads_swa * c->head_dim_swa);
        size_t capacity = full ? n_ctx : (c->window < n_ctx ? c->window : n_ctx);
        s->k[slot] = calloc(capacity * kv, sizeof(float));
        s->v[slot] = calloc(capacity * kv, sizeof(float));
        s->conv[0][slot] = calloc((c->conv_taps - 1) * kv, sizeof(float));
        s->conv[1][slot] = calloc((c->conv_taps - 1) * kv, sizeof(float));
        s->conv[2][slot] = calloc((c->conv_taps - 1) * (size_t)c->hidden, sizeof(float));
        s->conv[3][slot] = calloc((c->conv_taps - 1) * (size_t)c->hidden, sizeof(float));
        if (!s->k[slot] || !s->v[slot] || !s->conv[0][slot] || !s->conv[1][slot] || !s->conv[2][slot] || !s->conv[3][slot])
            return -1;
    }
    return 0;
}

void ink2_state_free(Ink2State *s, const Ink2Model *m) {
    for (size_t slot = 0; s->k && slot < m->n_steps; slot++) {
        free(s->k[slot]); free(s->v[slot]);
        for (int j = 0; j < 4; j++) if (s->conv[j]) free(s->conv[j][slot]);
    }
    free(s->k); free(s->v);
    for (int j = 0; j < 4; j++) free(s->conv[j]);
    free(s->scratch);
    memset(s, 0, sizeof *s);
}
