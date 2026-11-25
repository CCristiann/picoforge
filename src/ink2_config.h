/* Inkling 2 (inkling2_loop) model shape, read from the GGUF metadata and checked once at load
 * (principle 5): every kernel later takes these numbers as parameters, none is hardcoded.
 * Experimental looped-model branch; independent of the qwen4 engine. */
#ifndef PICOFORGE_INK2_CONFIG_H
#define PICOFORGE_INK2_CONFIG_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

#define INK2_MAX_LAYERS 256
#define INK2_NVFP4 40u          /* ggml type id of the NVFP4 expert blocks */
#define INK2_MXFP8 1001u        /* picoforge type id of the MXFP8 expert blocks */

typedef struct {
    uint32_t layers, hidden, vocab, vocab_unpadded, context;
    uint32_t heads, kv_heads, head_dim;              /* full (global) attention layers */
    uint32_t heads_swa, kv_heads_swa, head_dim_swa;  /* sliding-window layers */
    uint32_t window, rel_dim, rel_extent, log_floor, conv_taps, block;
    uint32_t experts, top_k, ffn;
    uint32_t loop_start, loop_end, loop_passes, loop_rank;   /* layers [start, end) run `passes` times */
    float eps, qk_clip, rel_clip, log_alpha, route_scale, gate_softcap, up_softcap, logit_softcap;
    uint8_t full[INK2_MAX_LAYERS];                   /* 1: global attention layer */
    uint32_t expert_format[INK2_MAX_LAYERS];         /* INK2_NVFP4 or INK2_MXFP8 */
} Ink2Config;

/* 0 on success; otherwise a message in err. Reads general.architecture and inkling2_loop.* keys. */
int ink2_config_read(const Gguf *g, Ink2Config *c, char *err, size_t errcap);
/* The structural checks ink2_config_read ends with; exposed so tests can feed bad shapes. */
int ink2_config_validate(const Ink2Config *c, char *err, size_t errcap);

#endif
