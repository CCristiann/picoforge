/* Speculative decoding for Inkling 2, hidden in the decode step: whoever samples the tokens does not
 * change. A step may also run the drafts that could follow its token. If the caller's next token is
 * the next draft, its logits are ready; if not, the engine takes the drafts back. The logits are
 * those of plain decoding bit for bit (ink2_gpu_rows, ink2_gpu_keep), so the tokens are too, greedy
 * or sampled. */
#ifndef PICOFORGE_INK2_SPEC_H
#define PICOFORGE_INK2_SPEC_H
#include "ink2_dspark_gpu.h"
#include "ink2_model.h"

enum { INK2_SPEC_MAX = INK2_ROWS - 1 };          /* drafts per round */

typedef struct Ink2Spec Ink2Spec;
typedef struct {
    size_t steps, rounds;                        /* tokens stepped; groups of more than one token */
    size_t drafted, verified, accepted;          /* drafts proposed, run by the model, and used */
} Ink2SpecStats;

/* Where the drafts come from: ids[0..count) after `anchor` with their probabilities; returns how
 * many it wrote (0 to count), or -1. Tests replace the drafter with one that knows the answer. */
typedef int (*Ink2DraftFn)(void *ctx, int32_t anchor, uint32_t count, int32_t *ids, float *probs);

/* g's drafter, from MODEL.dspark beside MODEL.gguf. *out is NULL, and 0 is returned, when there is
 * no such file. depth: -1 = the number of drafts that pays, from the measured times, possibly none;
 * 0 to INK2_SPEC_MAX = always as many. g and m must outlive it. */
int ink2_spec_open(Ink2Spec **out, const Ink2Model *m, Ink2Gpu *g, const char *model_path, int depth, char *err, size_t errcap);
/* "auto" (-1) or "0" to INK2_SPEC_MAX; NULL or empty: auto, the default (the drafts change the speed,
 * not the tokens, and auto drafts only where it pays). -2: something else. */
int ink2_spec_depth(const char *value);
/* The same, with the drafts of `draft` instead of a drafter (tests). */
int ink2_spec_open_with(Ink2Spec **out, const Ink2Model *m, Ink2Gpu *g, Ink2DraftFn draft, void *ctx, int depth);
void ink2_spec_close(Ink2Spec *s);

/* s may be NULL in every call below: plain decoding.
 * Runs token id and gives the logits after it, as ink2_gpu_token. Until ink2_spec_settle, the engine
 * may hold drafts after it: nothing else may use the engine before. */
int ink2_spec_step(Ink2Spec *s, Ink2Gpu *g, int32_t id, float *logits);
/* Takes the unused drafts back: the engine then holds exactly the tokens it was given. */
int ink2_spec_settle(Ink2Spec *s);
/* The progress callback of ink2_gpu_forward, with the Ink2Spec as ctx: the drafter sees the prompt. */
void ink2_spec_progress(void *s, size_t done, size_t total);
/* The engine was reset, or loaded another state. */
void ink2_spec_reset(Ink2Spec *s);
Ink2SpecStats ink2_spec_stats(const Ink2Spec *s);

/* The number of drafts to verify (0: none) that makes the most tokens per ms. Draft i is right with
 * probability p[i] if the ones before it are; rows_ms[n]: a pass over n tokens; draft_ms: the cost
 * of asking for them (0 once they are there). */
uint32_t ink2_spec_choose(const double *p, uint32_t count, const double *rows_ms, double draft_ms);

#endif
