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
        {KEY "block_count", &c->layers}, {KEY "embedding_length", &c->hidden}, {KEY "vocab_size", &c->vocab},
        {KEY "vocab_size_unpadded", &c->vocab_unpadded}, {KEY "context_length", &c->context},
        {KEY "attention.head_count", &c->heads}, {KEY "attention.head_count_kv", &c->kv_heads},
        {KEY "attention.key_length", &c->head_dim}, {KEY "attention.head_count_swa", &c->heads_swa},
        {KEY "attention.head_count_kv_swa", &c->kv_heads_swa}, {KEY "attention.key_length_swa", &c->head_dim_swa},
        {KEY "attention.sliding_window", &c->window}, {KEY "attention.relative_dim", &c->rel_dim},
        {KEY "attention.relative_extent", &c->rel_extent}, {KEY "attention.log_scale_floor", &c->log_floor},
        {KEY "shortconv.kernel", &c->conv_taps}, {KEY "attn_res.block_size", &c->block},
        {KEY "expert_count", &c->experts}, {KEY "expert_used_count", &c->top_k}, {KEY "expert_feed_forward_length", &c->ffn},
        {KEY "loop.start", &c->loop_start}, {KEY "loop.end", &c->loop_end}, {KEY "loop.count", &c->loop_passes},
        {KEY "loop.gate_rank", &c->loop_rank},
    };
    for (size_t i = 0; i < sizeof ints / sizeof *ints; i++)
        if (!gguf_u32(g, ints[i].key, ints[i].dst)) return fail(err, cap, "ink2: missing or non-uint32 metadata %s", ints[i].key);
    struct { const char *key; float *dst; } floats[] = {
        {KEY "attention.layer_norm_rms_epsilon", &c->eps}, {KEY "attention.qk_clip", &c->qk_clip},
        {KEY "attention.relative_clip", &c->rel_clip}, {KEY "attention.log_scale_alpha", &c->log_alpha},
        {KEY "expert_weights_scale", &c->route_scale}, {KEY "ffn.gate_softcap", &c->gate_softcap},
        {KEY "ffn.up_softcap", &c->up_softcap}, {KEY "final_logit_softcapping", &c->logit_softcap},
    };
    for (size_t i = 0; i < sizeof floats / sizeof *floats; i++)
        if (!gguf_f32(g, floats[i].key, floats[i].dst)) return fail(err, cap, "ink2: missing or non-float32 metadata %s", floats[i].key);
    if (c->layers == 0 || c->layers > INK2_MAX_LAYERS) return fail(err, cap, "ink2: %u layers", c->layers);
    uint32_t full[INK2_MAX_LAYERS];
    long n_full = gguf_u32s(g, KEY "attention.full_layers", full, INK2_MAX_LAYERS);
    if (n_full < 0) return fail(err, cap, "ink2: missing or bad metadata " KEY "attention.full_layers");
    for (long i = 0; i < n_full; i++) {
        if (full[i] >= c->layers) return fail(err, cap, "ink2: full layer %u out of range", full[i]);
        c->full[full[i]] = 1;
    }
    long n_fmt = gguf_u32s(g, KEY "expert_formats", c->expert_format, INK2_MAX_LAYERS);
    if (n_fmt < 0) return fail(err, cap, "ink2: missing or bad metadata " KEY "expert_formats");
    if ((uint32_t)n_fmt != c->layers) return fail(err, cap, "ink2: %ld expert formats for %u layers", n_fmt, c->layers);
    return ink2_config_validate(c, err, cap);
}
