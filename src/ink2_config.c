/* Inkling 2 metadata -> Ink2Config. Values borrow nothing: everything is copied out of the header
 * mapping, so the config outlives the Gguf it came from. */
#include "ink2_config.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define KEY "inkling2_loop."

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static uint64_t le(const unsigned char *p, int width) {
    uint64_t v = 0;
    for (int i = width - 1; i >= 0; i--) v = v << 8 | p[i];
    return v;
}

/* The value bytes of `name` if it exists with GGUF type `type`. */
static const unsigned char *value(const Gguf *g, const char *name, uint32_t type, size_t *bytes) {
    for (size_t i = 0; i < g->metadata_count; i++) {
        const GgufMetadata *m = &g->metadata[i];
        if (strcmp(m->name, name)) continue;
        if (m->type != type || m->offset + m->bytes > g->header_size) return NULL;
        *bytes = m->bytes;
        return (const unsigned char *)g->header + m->offset;
    }
    return NULL;
}

static int u32(const Gguf *g, const char *key, uint32_t *out, char *err, size_t cap) {
    char name[96];
    snprintf(name, sizeof name, KEY "%s", key);
    size_t n;
    const unsigned char *p = value(g, name, 4, &n);
    if (!p || n != 4) return fail(err, cap, "ink2: missing or non-uint32 metadata %s", name);
    *out = (uint32_t)le(p, 4);
    return 0;
}

static int f32(const Gguf *g, const char *key, float *out, char *err, size_t cap) {
    char name[96];
    snprintf(name, sizeof name, KEY "%s", key);
    size_t n;
    const unsigned char *p = value(g, name, 6, &n);
    if (!p || n != 4) return fail(err, cap, "ink2: missing or non-float32 metadata %s", name);
    uint32_t bits = (uint32_t)le(p, 4);
    memcpy(out, &bits, 4);
    return 0;
}

/* A uint32 array: element type 4, count, then the values. Returns its length or -1. */
static long u32_array(const Gguf *g, const char *key, uint32_t *out, size_t cap_n, char *err, size_t cap) {
    char name[96];
    snprintf(name, sizeof name, KEY "%s", key);
    size_t n;
    const unsigned char *p = value(g, name, 9, &n);
    if (!p || n < 12 || le(p, 4) != 4) return fail(err, cap, "ink2: missing or non-uint32-array metadata %s", name);
    uint64_t count = le(p + 4, 8);
    if (count > cap_n || n != 12 + count * 4) return fail(err, cap, "ink2: %s: bad array length", name);
    for (uint64_t i = 0; i < count; i++) out[i] = (uint32_t)le(p + 12 + 4 * i, 4);
    return (long)count;
}

int ink2_config_validate(const Ink2Config *c, char *err, size_t cap) {
    if (!c->layers || c->layers > INK2_MAX_LAYERS) return fail(err, cap, "ink2: %u layers", c->layers);
    if (!c->block || c->loop_passes < 1 || c->loop_start == 0 || c->loop_start >= c->loop_end ||
        c->loop_end > c->layers || c->loop_start % c->block || c->loop_end % c->block)
        return fail(err, cap, "ink2: loop %u..%u x%u does not fit %u layers in blocks of %u",
                    c->loop_start, c->loop_end, c->loop_passes, c->layers, c->block);
    if (!c->kv_heads || c->heads % c->kv_heads || !c->kv_heads_swa || c->heads_swa % c->kv_heads_swa)
        return fail(err, cap, "ink2: query heads must be a multiple of key/value heads");
    if (!c->top_k || c->top_k > c->experts) return fail(err, cap, "ink2: top-%u of %u experts", c->top_k, c->experts);
    /* NVFP4 rows are 64-value blocks, MXFP8 rows 32: the expert inputs are hidden and ffn wide */
    if (!c->hidden || c->hidden % 64 || !c->ffn || c->ffn % 64)
        return fail(err, cap, "ink2: hidden %u / ffn %u not multiples of 64", c->hidden, c->ffn);
    if (c->conv_taps < 2) return fail(err, cap, "ink2: short convolutions need at least 2 taps");
    if (!c->window || !c->rel_dim || !c->rel_extent || !c->head_dim || !c->head_dim_swa ||
        !c->loop_rank || !c->log_floor)
        return fail(err, cap, "ink2: zero attention dimension");
    if (!c->vocab_unpadded || c->vocab_unpadded > c->vocab) return fail(err, cap, "ink2: vocab sizes");
    for (uint32_t i = 0; i < c->layers; i++)
        if (c->expert_format[i] != INK2_NVFP4 && c->expert_format[i] != INK2_MXFP8)
            return fail(err, cap, "ink2: layer %u: expert format %u", i, c->expert_format[i]);
    return 0;
}

int ink2_config_read(const Gguf *g, Ink2Config *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c);
    if (strcmp(g->architecture, "inkling2_loop")) return fail(err, cap, "ink2: architecture %s", g->architecture);
    struct { const char *key; uint32_t *dst; } ints[] = {
        {"block_count", &c->layers}, {"embedding_length", &c->hidden}, {"vocab_size", &c->vocab},
        {"vocab_size_unpadded", &c->vocab_unpadded}, {"context_length", &c->context},
        {"attention.head_count", &c->heads}, {"attention.head_count_kv", &c->kv_heads},
        {"attention.key_length", &c->head_dim}, {"attention.head_count_swa", &c->heads_swa},
        {"attention.head_count_kv_swa", &c->kv_heads_swa}, {"attention.key_length_swa", &c->head_dim_swa},
        {"attention.sliding_window", &c->window}, {"attention.relative_dim", &c->rel_dim},
        {"attention.relative_extent", &c->rel_extent}, {"attention.log_scale_floor", &c->log_floor},
        {"shortconv.kernel", &c->conv_taps}, {"attn_res.block_size", &c->block},
        {"expert_count", &c->experts}, {"expert_used_count", &c->top_k}, {"expert_feed_forward_length", &c->ffn},
        {"loop.start", &c->loop_start}, {"loop.end", &c->loop_end}, {"loop.count", &c->loop_passes},
        {"loop.gate_rank", &c->loop_rank},
    };
    for (size_t i = 0; i < sizeof ints / sizeof *ints; i++)
        if (u32(g, ints[i].key, ints[i].dst, err, cap)) return -1;
    struct { const char *key; float *dst; } floats[] = {
        {"attention.layer_norm_rms_epsilon", &c->eps}, {"attention.qk_clip", &c->qk_clip},
        {"attention.relative_clip", &c->rel_clip}, {"attention.log_scale_alpha", &c->log_alpha},
        {"expert_weights_scale", &c->route_scale}, {"ffn.gate_softcap", &c->gate_softcap},
        {"ffn.up_softcap", &c->up_softcap}, {"final_logit_softcapping", &c->logit_softcap},
    };
    for (size_t i = 0; i < sizeof floats / sizeof *floats; i++)
        if (f32(g, floats[i].key, floats[i].dst, err, cap)) return -1;
    if (c->layers == 0 || c->layers > INK2_MAX_LAYERS) return fail(err, cap, "ink2: %u layers", c->layers);
    uint32_t full[INK2_MAX_LAYERS];
    long n_full = u32_array(g, "attention.full_layers", full, INK2_MAX_LAYERS, err, cap);
    if (n_full < 0) return -1;
    for (long i = 0; i < n_full; i++) {
        if (full[i] >= c->layers) return fail(err, cap, "ink2: full layer %u out of range", full[i]);
        c->full[full[i]] = 1;
    }
    long n_fmt = u32_array(g, "expert_formats", c->expert_format, INK2_MAX_LAYERS, err, cap);
    if (n_fmt < 0) return -1;
    if ((uint32_t)n_fmt != c->layers) return fail(err, cap, "ink2: %ld expert formats for %u layers", n_fmt, c->layers);
    return ink2_config_validate(c, err, cap);
}
