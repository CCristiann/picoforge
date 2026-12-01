/* Opening the DSpark GGUF: metadata, then every tensor's name, type and shape (principle 5). */
#include "ink2_dspark.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define KEY "inkling2_dspark."

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static int read_config(const Gguf *g, Ink2DsparkConfig *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c);
    if (strcmp(g->architecture, "inkling2_dspark")) return fail(err, cap, "dspark: architecture %s", g->architecture);
    struct { const char *key; uint32_t *dst; } ints[] = {
        {KEY "block_count", &c->layers}, {KEY "embedding_length", &c->hidden}, {KEY "attention.head_count", &c->heads},
        {KEY "attention.head_count_kv", &c->kv_heads}, {KEY "attention.key_length", &c->head_dim}, {KEY "feed_forward_length", &c->ffn},
        {KEY "attention.sliding_window", &c->window}, {KEY "draft.block_size", &c->block}, {KEY "draft.markov_rank", &c->rank},
        {KEY "vocab_size", &c->vocab}};
    struct { const char *key; float *dst; } floats[] = {
        {KEY "attention.layer_norm_rms_epsilon", &c->eps}, {KEY "rope.freq_base", &c->rope_base}};
    for (size_t i = 0; i < sizeof ints / sizeof *ints; i++) {
        if (!gguf_u32(g, ints[i].key, ints[i].dst)) return fail(err, cap, "dspark: missing or non-uint32 metadata %s", ints[i].key);
        if (!*ints[i].dst) return fail(err, cap, "dspark: %s is 0", ints[i].key);
    }
    for (size_t i = 0; i < sizeof floats / sizeof *floats; i++)
        if (!gguf_f32(g, floats[i].key, floats[i].dst)) return fail(err, cap, "dspark: missing or non-float32 metadata %s", floats[i].key);
    uint32_t local[INK2_DSPARK_LAYERS];
    long n = gguf_u32s(g, KEY "attention.local_layers", local, INK2_DSPARK_LAYERS);
    if (c->layers > INK2_DSPARK_LAYERS || n < 0) return fail(err, cap, "dspark: %u layers, or bad local layers", c->layers);
    for (long i = 0; i < n; i++) {
        if (local[i] >= c->layers) return fail(err, cap, "dspark: local layer %u out of range", local[i]);
        c->local[local[i]] = 1;
    }
    if (gguf_u32s(g, KEY "draft.target_visits", c->visits, INK2_DSPARK_VISITS) != INK2_DSPARK_VISITS)
        return fail(err, cap, "dspark: %d target visits expected", INK2_DSPARK_VISITS);
    if (c->block < 2 || c->block > INK2_DSPARK_BLOCK) return fail(err, cap, "dspark: blocks of %u tokens", c->block);
    if (c->heads % c->kv_heads || c->head_dim % 2) return fail(err, cap, "dspark: %u heads of %u for %u key/value heads",
                                                              c->heads, c->head_dim, c->kv_heads);
    return 0;
}

typedef struct { const Gguf *g; char *err; size_t cap; size_t found; int bad; } Check;

/* A BF16 tensor of `rows` x `cols` (cols 0: a vector of `rows`); GGUF dims are innermost first. */
static void want(Check *k, uint32_t rows, uint32_t cols, const char *fmt, ...) {
    if (k->bad) return;
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    for (size_t i = 0; i < k->g->tensor_count; i++) {
        const GgufTensor *t = &k->g->tensors[i];
        if (strcmp(t->name, name)) continue;
        if (t->type != 30 || t->rank != (cols ? 2u : 1u) || t->shape[0] != (cols ? cols : rows) || (cols && t->shape[1] != rows)) {
            k->bad = fail(k->err, k->cap, "dspark: %s: type %u or shape does not match the metadata", name, t->type);
            return;
        }
        k->found++;
        return;
    }
    k->bad = fail(k->err, k->cap, "dspark: missing tensor %s", name);
}

static int check_tensors(const Gguf *g, const Ink2DsparkConfig *c, char *err, size_t cap) {
    Check k = {g, err, cap, 0, 0};
    uint32_t H = c->hidden, A = c->heads * c->head_dim, KV = c->kv_heads * c->head_dim, R = c->rank;
    want(&k, INK2_DSPARK_VISITS, INK2_DSPARK_VISITS, "fuse_weight");
    want(&k, H, 0, "mask_embed");
    want(&k, H, 0, "norm.weight");
    want(&k, H, 0, "markov_head.dflare_norm.weight");
    want(&k, c->vocab, R, "markov_head.markov_w1.weight");
    want(&k, 3 * R, 2 * R + 2 * H, "markov_head.rnn_proj.weight");
    want(&k, 3 * R, 0, "markov_head.rnn_proj.bias");
    want(&k, H, R, "markov_head.hidden_out.weight");
    want(&k, H, 0, "markov_head.hidden_out.bias");
    static const char *const norms[] = {"dflare_norm", "input_layernorm", "post_attention_layernorm"};
    static const char *const heads[] = {"q_norm", "k_norm", "k_norm_ctx"};
    static const char *const kv[] = {"k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"};
    for (uint32_t i = 0; i < c->layers; i++) {
        for (int j = 0; j < 3; j++) want(&k, H, 0, "layers.%u.%s.weight", i, norms[j]);
        for (int j = 0; j < 3; j++) want(&k, c->head_dim, 0, "layers.%u.self_attn.%s.weight", i, heads[j]);
        for (int j = 0; j < 4; j++) want(&k, KV, H, "layers.%u.self_attn.%s.weight", i, kv[j]);
        want(&k, A, H, "layers.%u.self_attn.q_proj.weight", i);
        want(&k, H, A, "layers.%u.self_attn.o_proj.weight", i);
        want(&k, c->ffn, H, "layers.%u.mlp.gate_proj.weight", i);
        want(&k, c->ffn, H, "layers.%u.mlp.up_proj.weight", i);
        want(&k, H, c->ffn, "layers.%u.mlp.down_proj.weight", i);
    }
    if (!k.bad && k.found != g->tensor_count)
        k.bad = fail(err, cap, "dspark: %zu tensors, the metadata describes %zu", g->tensor_count, k.found);
    return k.bad;
}

static int check_target(const Ink2DsparkConfig *c, const Ink2Config *t, size_t steps, const uint8_t *first, char *err, size_t cap) {
    /* fuse_weight has one row per layer and a last one for the Markov head, and one column per visit */
    if (c->layers + 1 != INK2_DSPARK_VISITS) return fail(err, cap, "dspark: %u layers do not fit the fuse weights", c->layers);
    if (c->hidden != t->hidden || c->vocab != t->vocab)
        return fail(err, cap, "dspark: made for a model of width %u and %u tokens, this one has %u and %u",
                    c->hidden, c->vocab, t->hidden, t->vocab);
    for (int i = 0; i < INK2_DSPARK_VISITS; i++) {
        uint32_t v = c->visits[i];
        if (!v || v > steps || (v < steps && first[v]))
            return fail(err, cap, "dspark: visit %u is not the output of an application of this model", v);
    }
    return 0;
}

int ink2_dspark_open(const char *path, const Ink2Config *target, size_t steps, const uint8_t *first_of_pass,
                     Ink2Dspark *d, char *err, size_t errcap) {
    memset(d, 0, sizeof *d);
    gguf_open(path, &d->g);
    if (read_config(&d->g, &d->c, err, errcap) || check_tensors(&d->g, &d->c, err, errcap) ||
        check_target(&d->c, target, steps, first_of_pass, err, errcap)) {
        ink2_dspark_close(d);
        return -1;
    }
    return 0;
}

void ink2_dspark_close(Ink2Dspark *d) {
    gguf_close(&d->g);
    memset(d, 0, sizeof *d);
}
