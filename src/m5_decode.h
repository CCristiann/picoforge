/* m5_decode.h — Mistral 5 decoding after a prefill, with MTP drafts or without; shared by pf
 * (m5_run.c) and the pf-agent / pf-server backend (pf_m5.c).
 *
 * With drafts, the MTP layer drafts the next k <= draft tokens after each token; one step decodes the
 * token and its drafts, and each draft is kept while it equals the token sampled from the row before
 * it. Every emitted token is sampled from its own row's logits, which equal those of plain decoding
 * bit for bit (m5_gpu_tokens), with one sampler call per token as in plain decoding: the output is
 * the same, greedy or sampled with the same seed. k is chosen per step for the most tokens per GPU
 * millisecond (M5Policy). */
#ifndef PICOFORGE_M5_DECODE_H
#define PICOFORGE_M5_DECODE_H
#include "m5_gpu.h"
#include "qwen4_sample.h"
#include <stdbool.h>

/* Running averages for the choice of k: keep[i] = P(draft i kept | drafts before it kept),
 * draft_ms = GPU time of one draft, scale = measured over expected step time. */
typedef struct { double keep[M5_GPU_ROWS], scale, draft_ms; } M5Policy;

typedef struct {
    M5Gpu *gpu;
    uint32_t vocab, draft, draft_vocab;   /* draft: at most this many per step (0: plain decoding) */
    M5Policy policy;
    float *logits, *rows;                 /* logits: the last prefill row's, filled by the caller */
    /* the last m5_decode */
    double draft_s, verify_s;
    uint64_t steps, drafted, kept, depth_count[M5_GPU_ROWS];
} M5Decoder;

typedef struct {
    bool (*emit)(void *ctx, int32_t id);  /* each token once decided; true: stop after it */
    void (*step)(void *ctx);              /* after each GPU step (may be NULL) */
    void *ctx;
} M5Emit;

/* draft is capped at M5_GPU_ROWS - 1 and set to 0 if the model has no MTP layer; draft_vocab 0:
 * 131072. Dies when out of memory. */
void m5_decoder_init(M5Decoder *, M5Gpu *, const M5Model *, uint32_t draft, uint32_t draft_vocab);
void m5_decoder_free(M5Decoder *);
/* Up to limit tokens into out[] from d->logits; *decoded: how many of them the GPU state took in
 * (all but the last, unless a kept draft was the stop). Stops early on qw4_stopped. Returns the count. */
size_t m5_decode(M5Decoder *, QW4Sampler *, int32_t *out, size_t limit, const M5Emit *, size_t *decoded);
#endif
