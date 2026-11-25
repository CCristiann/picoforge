/* CPU math of the Inkling 2 C path (link 2 of the oracle chain, principle 2): plain float32,
 * one row = one sequential sum, so results do not depend on the thread count. */
#ifndef PICOFORGE_INK2_OPS_H
#define PICOFORGE_INK2_OPS_H
#include <stddef.h>
#include <stdint.h>

/* A weight matrix [rows, cols] in the GGUF mapping: BF16 or F32, row-major (GGUF dims cols, rows). */
typedef struct { const void *data; uint32_t type, rows, cols; } Ink2Mat;
/* Routed experts [experts, rows, cols]: NVFP4 (ggml 40) or MXFP8 (picoforge 1001) blocks. */
typedef struct { const uint8_t *data; const float *factor; uint32_t type, experts, rows, cols; } Ink2Experts;

float ink2_bf16(uint16_t bits);
/* y[r] = sum_c W[r, c] x[c], rows split across the CPU cores. */
void ink2_matvec(const Ink2Mat *w, const float *x, float *y);
/* y = W_e x for one expert, decoding its blocks on the fly. */
void ink2_expert_matvec(const Ink2Experts *w, uint32_t e, const float *x, float *y);

void ink2_rms(const float *x, float *y, uint32_t n, float eps);                     /* unweighted */
void ink2_rms_w(const float *x, const float *w, float *y, uint32_t n, float eps);
void ink2_l2_clip(float *x, uint32_t n, float threshold);                           /* one head vector */
float ink2_softcap(float x, float cap);
float ink2_sigmoid(float x);

/* Attention over depth: out[q] = sum_s softmax_s(<q_vec, rms(state_s)> / sqrt(n)) rms(state_s).
 * states: S rows of n floats; queries: Q rows; out: Q rows. scratch: S * (n + 1) floats. */
void ink2_depth_attention(const float *queries, uint32_t nq, const float *const *states, uint32_t ns,
                          uint32_t n, float *out, float *scratch);

#endif
