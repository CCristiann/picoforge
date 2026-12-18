/* Mistral 5 Nano (GGUF arch "nemochonk"): configuration, weights in the GGUF mapping, decoding
 * state, and the C CPU forward (link 2 of the reference chain, principle 2).
 *
 * The model: 3 residual streams; 40 blocks, each a mixer (Gated DeltaProduct "M" or sparse MQA
 * attention "*") and optionally a dense FFN ("-") or a latent shortcut MoE ("E"). docs/MODELS.md
 * describes it; tools/oracle/m5_reference.py is the FP32 reference this path is checked against. */
#ifndef PICOFORGE_M5_MODEL_H
#define PICOFORGE_M5_MODEL_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

enum { M5_MAX_BLOCKS = 64, M5_MAX_STREAMS = 4 };

typedef struct {
    uint32_t hidden, blocks, vocab, ctx;
    char mixer[M5_MAX_BLOCKS], ffn[M5_MAX_BLOCKS];      /* 'M' or '*'; 0, '-' or 'E' */
    float eps, clamp;
    uint32_t heads, kv_heads, head_dim, ffn_hidden;
    uint32_t gdp_heads, gdp_dk, gdp_dv, gdp_conv, gdp_steps;
    uint32_t dsa_topk, dsa_heads, dsa_dim;
    float dsa_eps;
    uint32_t experts, used, latent, expert_hidden;
    float routed_scale;
    int normalize_weights, bias_on_logits;
    uint32_t streams;
} M5Config;

/* A matrix [rows, cols] of the mapping: Q8_0 (8) or F32 (0), row-major (GGUF dims cols, rows). */
typedef struct { const uint8_t *data; uint32_t type, rows, cols; } M5Mat;
/* Routed experts [experts, rows, cols] in MXFP4 (39): 17-byte blocks of 32 columns. */
typedef struct { const uint8_t *data; uint32_t experts, rows, cols; } M5Experts;

typedef struct {
    const float *read, *write, *retain;                  /* [streams] */
} M5Conn;

typedef struct {
    const float *attn_norm, *ffn_norm;
    M5Conn attn_conn, ffn_conn;
    /* Gated DeltaProduct */
    M5Mat gq, gk, gv, gbeta, gdecay, ggate, go;
    const float *conv, *a_log, *dt_bias, *o_norm;        /* conv [channels, taps] */
    /* sparse attention and its indexer */
    M5Mat aq, ak, av, ao, iq, ik, iw;
    const float *iq_norm_w, *iq_norm_b, *ik_norm_w, *ik_norm_b;
    /* dense FFN */
    M5Mat w1, w2;
    /* latent shortcut MoE */
    const float *sc_read, *sc_norm, *router_bias, *lat_norm;
    M5Mat router, lat_down, lat_up, sh_w1, sh_w2;
    M5Experts ex_w1, ex_w2;                               /* w1 [E, hidden, latent], w2 [E, latent, hidden] */
} M5Block;

typedef struct {
    M5Config c;
    Gguf g;
    const uint8_t *map;
    size_t map_size;
    M5Block b[M5_MAX_BLOCKS];                             /* b[c.blocks]: the MTP layer, when has_mtp */
    M5Mat embed, output;
    const float *output_norm, *output_read;
    /* MTP: x = mtp_linear(concat(rms(embed(next)) * norm_e, rms(h) * norm_h)), then block b[c.blocks]
     * (attention and shortcut MoE on one stream), then rms(x) * mtp_norm and the output head */
    int has_mtp;
    M5Mat mtp_linear;
    const float *mtp_norm_e, *mtp_norm_h, *mtp_norm;
} M5Model;

int m5_config_read(const Gguf *g, M5Config *c, char *err, size_t cap);
int m5_model_open(const char *path, M5Model *m, char *err, size_t cap);
void m5_model_close(M5Model *m);

/* CPU decoding state: per GDP block its convolution window and state matrices; per attention
 * block its keys, values and indexer keys for every position. */
typedef struct {
    uint32_t n_ctx, pos;
    float *conv[M5_MAX_BLOCKS], *state[M5_MAX_BLOCKS];
    float *k[M5_MAX_BLOCKS], *v[M5_MAX_BLOCKS], *ik[M5_MAX_BLOCKS];
    float *scratch;
} M5State;

int m5_state_init(M5State *s, const M5Model *m, uint32_t n_ctx);
void m5_state_free(M5State *s);
/* One token at s->pos: logits [vocab] (may be NULL); trace, when not NULL, receives the streams
 * after every block ([blocks, streams, hidden]); routes, when not NULL, the experts chosen in every
 * block ([blocks, used], -1 where the block has no MoE). Returns 0, or -1 past n_ctx. */
int m5_cpu_token(const M5Model *m, M5State *s, int32_t token, float *logits, float *trace, int32_t *routes);

/* Plain CPU math (one row = one sequential FP32 sum, rows split across cores). */
void m5_matvec(const M5Mat *w, const float *x, float *y);
void m5_expert_matvec(const M5Experts *w, uint32_t e, const float *x, float *y);
void m5_embed_row(const M5Mat *w, uint32_t row, float *out);
#endif
