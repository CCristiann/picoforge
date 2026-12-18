/* The Mistral 5 Nano forward on Metal (decode, one token per command). Dense weights are copied
 * once into one GPU buffer; the routed experts live in m5_pool (read from the GGUF on a miss).
 * Each MoE block's command stops on a shared event after its router: the host reads the chosen
 * experts, makes them resident and lets the GPU go on. The router reads the streams of before the
 * mixer (the "shortcut"), so the mixer and the shared expert run while the host reads. */
#ifndef PICOFORGE_M5_GPU_H
#define PICOFORGE_M5_GPU_H
#include "m5_model.h"
#include "m5_pool.h"
#include <stdio.h>

typedef struct M5Gpu M5Gpu;

/* pool_slots: experts kept in memory (0: a default from the GPU's working set). kernels: a
 * .metallib, or the .metal source compiled at open. */
int m5_gpu_open(M5Gpu **out, const M5Model *m, const char *kernels, uint32_t n_ctx, uint32_t pool_slots,
                char *err, size_t cap);
void m5_gpu_close(M5Gpu *g);
/* Decodes `token` at the next position. logits (vocab floats) and trace ([blocks, streams, hidden])
 * may be NULL; greedy receives the argmax. Returns 0, or -1 (error text in err). */
int m5_gpu_token(M5Gpu *g, int32_t token, float *logits, float *trace, int32_t *greedy, char *err, size_t cap);
/* Decodes n prompt tokens in commands of up to m5_gpu_chunk (dense products as GEMMs, routed experts grouped
 * so each is read once per command); logits and greedy as for the last token of m5_gpu_token. */
int m5_gpu_prefill(M5Gpu *g, const int32_t *tokens, uint32_t n, float *logits, int32_t *greedy, char *err, size_t cap);
/* Speculative decoding. m5_gpu_tokens decodes T (1..M5_GPU_ROWS, at most m5_gpu_max_rows) tokens
 * at the next positions in one command: per row the arithmetic of m5_gpu_token, so each row's
 * logits (rows of vocab floats, may be NULL) and greedy pick equal those of decoding the tokens one
 * by one. m5_gpu_keep(n) then keeps the first n rows (the recurrent state after row n-1). */
enum { M5_GPU_ROWS = 4 };
int m5_gpu_tokens(M5Gpu *g, const int32_t *tokens, uint32_t T, float *logits, int32_t *greedy, char *err, size_t cap);
uint32_t m5_gpu_max_rows(const M5Gpu *g);
void m5_gpu_keep(M5Gpu *g, uint32_t n);
/* MTP drafts. next[j] (j < n_pairs) is the token after each of the last n_pairs decoded positions
 * (the kept rows of the last step, or the last prompt token): their pairs enter the MTP layer's
 * cache, the last one drafts drafts[0], and each draft drafts the next (depth in all). head_rows:
 * the drafts pick among the first head_rows tokens only (0: all). */
int m5_gpu_draft(M5Gpu *g, const int32_t *next, uint32_t n_pairs, uint32_t depth, uint32_t head_rows,
                 int32_t *drafts, char *err, size_t cap);
void m5_gpu_draft_logits(const M5Gpu *g, float *out);   /* tests: the last draft's logits (vocab floats) */
/* A draft of `depth` then the step of its token (pairs[n_pairs-1]) and drafts: m5_gpu_draft and
 * m5_gpu_tokens in two commands queued together (the step reads the drafts on the GPU). logits and
 * greedy: depth + 1 rows; draft_s (may be NULL): the draft command's GPU time. */
int m5_gpu_spec(M5Gpu *g, const int32_t *pairs, uint32_t n_pairs, uint32_t depth, uint32_t head_rows,
                float *logits, int32_t *drafts, int32_t *greedy, double *draft_s, char *err, size_t cap);
void m5_gpu_reset(M5Gpu *g);
/* The decoding state after the tokens so far (pf-server checkpoints): 0, or -1 (after a failed
 * read the state is empty). */
int m5_gpu_state_write(M5Gpu *g, FILE *f);
int m5_gpu_state_read(M5Gpu *g, FILE *f);
uint32_t m5_gpu_pos(const M5Gpu *g);
uint32_t m5_gpu_chunk(const M5Gpu *g);       /* tokens of one prefill command */
/* Whether the next m5_gpu_prefill calls continue the prompt of the coming ones (callers that prefill
 * a prompt in pieces): only its last piece keeps its experts for the decode. Default 0. */
void m5_gpu_prefill_continues(M5Gpu *g, int more);
M5PoolStats m5_gpu_pool_stats(const M5Gpu *g);
uint32_t m5_gpu_pool_slots(const M5Gpu *g);
double m5_gpu_last_seconds(const M5Gpu *g);   /* GPU time of the last step, draft or prefill call */
#endif
