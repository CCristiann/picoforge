/* Inkling 2 decode on Metal (L3: correctness first, one kernel per operation, one command buffer
 * per token). Same contract as ink2_cpu_token, against which it is tested. */
#ifndef PICOFORGE_INK2_GPU_H
#define PICOFORGE_INK2_GPU_H
#include "ink2_model.h"
#include <stdio.h>

typedef struct Ink2Gpu Ink2Gpu;

/* The model stays owned by the caller and must outlive the Ink2Gpu. 0 on success; an error, before
 * the caches are allocated, if the model and this context do not fit in the GPU budget. */
int ink2_gpu_open(Ink2Gpu **out, const Ink2Model *m, const char *metallib, uint32_t n_ctx, char *err, size_t errcap);
void ink2_gpu_close(Ink2Gpu *g);
/* A new conversation: position 0 and empty short-conv histories (keys/values need no clearing:
 * attention only reads positions written since). */
void ink2_gpu_reset(Ink2Gpu *g);
uint32_t ink2_gpu_position(const Ink2Gpu *g);
uint32_t ink2_gpu_capacity(const Ink2Gpu *g);             /* the context it was opened with */
uint32_t ink2_gpu_chunk(const Ink2Gpu *g);                /* the largest prefill block (PICOFORGE_INK2_CHUNK, default 2048) */
/* The state after the tokens so far (the keys and values later tokens can read, the conv
 * histories), to continue from it later with the same model. The file does not depend on the
 * context or block size; read fails (and leaves an empty cache) if it is damaged or the context too
 * small. The caller checks that the model is the same. 0 on success. */
int ink2_gpu_state_write(Ink2Gpu *g, FILE *f);
int ink2_gpu_state_read(Ink2Gpu *g, FILE *f);
void ink2_gpu_memory(const Ink2Gpu *g, uint64_t *in_use, uint64_t *budget);   /* bytes */
/* `count` tokens from the next position, in blocks of up to PICOFORGE_INK2_CHUNK (default 2048):
 * GEMMs and grouped experts on the Neural Accelerators for a block, the decode kernels for one
 * token. logits and trace (when not NULL) are those of the last token. progress after each block. */
int ink2_gpu_forward(Ink2Gpu *g, const int32_t *tokens, size_t count, float *logits, float *trace,
                     void (*progress)(void *, size_t done, size_t total), void *ctx);
/* `count` tokens (1 to INK2_ROWS, at most the prefill block) from the next position with the decode
 * kernels: the logits of every token [count, vocab_unpadded], the same bits as ink2_gpu_token would
 * give one at a time, and the same caches. trace (when not NULL) is that of the last token. */
enum { INK2_ROWS = 8 };
int ink2_gpu_rows(Ink2Gpu *g, const int32_t *tokens, uint32_t count, float *logits, float *trace);
/* Right after ink2_gpu_rows: keep its first `keep` tokens (0 to count) and take back the others. The
 * state is then, bit for bit, the one after those tokens alone. -1 if the last call was not
 * ink2_gpu_rows, or keep is over its count. */
int ink2_gpu_keep(Ink2Gpu *g, uint32_t keep);
/* From now on every block also keeps, for each of its tokens, the states a drafter reads: for each v
 * of `visits`, the output of layer application v - 1, or, for v = all the applications, the final
 * normed state. ink2_gpu_visits copies them [count, 4, hidden]: of the first `count` tokens of the
 * last block. The logits do not change. -1: no memory, or a v out of range; or, for
 * ink2_gpu_visits, states not kept or a count over the block. */
enum { INK2_GPU_VISITS = 4 };
int ink2_gpu_keep_visits(Ink2Gpu *g, const uint32_t visits[INK2_GPU_VISITS]);
int ink2_gpu_visits(const Ink2Gpu *g, uint32_t count, float *out);
/* Decode one token at the next position: logits [vocab_unpadded]; trace as in ink2_cpu_token. */
int ink2_gpu_token(Ink2Gpu *g, int32_t token, float *logits, float *trace);

#endif
