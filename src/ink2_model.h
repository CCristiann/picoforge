/* Inkling 2 model (weights in the GGUF mapping) and decoding state, plus the C CPU forward.
 * Experimental looped-model engine; docs/ROADMAP.md has its stages. */
#ifndef PICOFORGE_INK2_MODEL_H
#define PICOFORGE_INK2_MODEL_H
#include "ink2_config.h"
#include "ink2_ops.h"
#include "loop_schedule.h"

enum { INK2_CTRL_Q, INK2_CTRL_K, INK2_CTRL_V, INK2_CTRL_FFN, INK2_CTRL_COUNT };

typedef struct {
    Ink2Mat q, k, v, o, gate, rel, sink, router, k_conv_proj, v_conv_proj;
    Ink2Mat ctrl_down[INK2_CTRL_COUNT], ctrl_forget[INK2_CTRL_COUNT], ctrl_gain[INK2_CTRL_COUNT];
    Ink2Experts gate_up, down;
    const float *attn_norm, *q_norm, *k_norm, *v_norm, *ffn_norm;   /* sliding: attn_norm; full: q/k/v */
    const float *q_clip, *rel_clip, *rel_bias;                      /* [heads*hd], [heads*d_rel], [d_rel*extent] */
    const float *k_conv, *v_conv;                                   /* sliding: [C*taps], last tap = current */
    const float *k_static, *v_static;                               /* full: [taps*C], tap 0 = current */
    const float *post_attn_conv, *post_ffn_conv;                    /* [hidden*taps] */
    const float *router_bias;                                       /* [experts], choice only */
    const float *attn_query, *ffn_query;                            /* [1 or 3, hidden], [hidden]; attn NULL on layer 0 */
} Ink2Layer;

typedef struct {
    Ink2Config c;
    Gguf g;
    const uint8_t *map;
    size_t map_size;
    Ink2Layer layer[INK2_MAX_LAYERS];
    Ink2Mat embed, output;
    const float *embed_norm, *output_norm, *output_query, *msg_query;   /* msg_query [loop layers, 4, hidden] */
    LoopStep *steps;
    size_t n_steps;
    float **owned;                                                  /* BF16 vectors widened at load */
    size_t n_owned;
    /* PICOFORGE_INK2_DENSE8: the dense BF16 matrices rounded to 8 bits (ink2_f8.h), another model.
     * Their Ink2Mat then point here, at BF16 weights like the file's, so every path reads them. */
    uint16_t *rounded;                                              /* page-aligned */
    size_t rounded_bytes;
    uint64_t rounded_weights;
} Ink2Model;

enum { INK2_DENSE_MAX = INK2_MAX_LAYERS * 22 + 1 };
/* Every dense matrix of the model, to `out` (room for INK2_DENSE_MAX). */
size_t ink2_model_dense(const Ink2Model *m, const Ink2Mat **out);

typedef struct {
    uint32_t n_ctx, pos;
    float **k, **v;                     /* per slot: [capacity, kv_dim]; sliding slots hold a window ring */
    float **conv[4];                    /* per slot: k, v, post-attention, post-MLP inputs of the last taps-1 tokens */
    float *scratch;
} Ink2State;

int ink2_model_open(const char *path, Ink2Model *m, char *err, size_t errcap);
void ink2_model_close(Ink2Model *m);
int ink2_state_init(Ink2State *s, const Ink2Model *m, uint32_t n_ctx);
void ink2_state_free(Ink2State *s, const Ink2Model *m);

/* Decode one token at position s->pos: logits [vocab_unpadded]; trace, when not NULL, receives the
 * hidden state after every layer application ([n_steps, hidden]). Returns 0, or -1 past n_ctx. */
int ink2_cpu_token(const Ink2Model *m, Ink2State *s, int32_t token, float *logits, float *trace);

#endif
