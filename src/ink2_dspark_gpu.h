/* DSpark on Metal: proposes the next tokens of an Ink2Gpu, which verifies them. */
#ifndef PICOFORGE_INK2_DSPARK_GPU_H
#define PICOFORGE_INK2_DSPARK_GPU_H
#include "ink2_dspark.h"
#include "ink2_gpu.h"

typedef struct Ink2DsparkGpu Ink2DsparkGpu;

/* From now on g keeps the drafter's states of every block. g and d must outlive it. 0, or -1. */
int ink2_dspark_gpu_open(Ink2DsparkGpu **out, Ink2Gpu *g, const Ink2Dspark *d, char *err, size_t errcap);
void ink2_dspark_gpu_close(Ink2DsparkGpu *s);
/* Empties the context: another conversation, or a loaded state. */
void ink2_dspark_gpu_reset(Ink2DsparkGpu *s);
/* Adds the tokens of g's last block to the context (after ink2_gpu_keep, the ones it kept). Call it
 * after every block: ink2_gpu_forward calls progress after each one. If the block does not follow
 * the context, the context starts again from it. */
int ink2_dspark_gpu_context(Ink2DsparkGpu *s);
/* `count` drafts (1 to block - 1) after `anchor`, the token that g will decode next, with their
 * probabilities. -1 if the context does not end at g's position, or on an error. */
int ink2_dspark_gpu_draft(Ink2DsparkGpu *s, int32_t anchor, uint32_t count, int32_t *drafts, float *probs);
double ink2_dspark_gpu_ms(const Ink2DsparkGpu *s);       /* GPU time of the last call that used it */

#endif
