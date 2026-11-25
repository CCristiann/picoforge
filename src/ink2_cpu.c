/* ink2_cpu.c — one decoding step of Inkling 2 on the CPU, in float32.
 *
 * The same operations as tools/ink2/reference.py (and Transformers b62646bb), but for one token at
 * a time with caches: every layer application (a slot of the loop schedule) keeps its keys and
 * values (a ring of `window` positions in sliding layers, all positions in full ones) and the last
 * taps-1 inputs of its four short convolutions. Attention residuals and loop messages work over
 * depth, so they need only the current token's states: the block list, the pre-loop copy and the
 * previous pass's blocks. */
#include "ink2_model.h"
#include <math.h>
#include <string.h>

#define MAX_BLOCKS (INK2_MAX_LAYERS + 2)

static uint32_t max_u(uint32_t a, uint32_t b) { return a > b ? a : b; }

/* Scratch layout (floats), carved in the same order by ink2_scratch_floats and carve(). */
typedef struct {
    float *h, *new_h, *q_in, *k_in, *v_in, *a, *resid, *m_in, *x, *moe_out, *ey, *cat, *f, *g, *z, *tmp;
    float *blocks, *pre_h, *pre_blocks, *prev_h, *prev_blocks, *msgs, *res3;
    float *q, *k, *v, *conv_out, *rel, *profile, *sink, *att, *gate, *dyn, *router, *gu, *act, *depth, *scores;
} Scratch;

static size_t carve(const Ink2Config *c, uint32_t n_ctx, float *base, Scratch *s) {
    uint32_t H = c->hidden, A = max_u(c->heads * c->head_dim, c->heads_swa * c->head_dim_swa);
    uint32_t heads = max_u(c->heads, c->heads_swa), kv = max_u(c->kv_heads * c->head_dim, c->kv_heads_swa * c->head_dim_swa);
    uint32_t extent = max_u(c->rel_extent, c->window);
    size_t at = 0;
#define TAKE(field, n) do { if (s) s->field = base + at; at += (size_t)(n); } while (0)
    TAKE(h, H); TAKE(new_h, H); TAKE(q_in, H); TAKE(k_in, H); TAKE(v_in, H); TAKE(a, H); TAKE(resid, H);
    TAKE(m_in, H); TAKE(x, H); TAKE(moe_out, H); TAKE(ey, H); TAKE(cat, 2 * H); TAKE(f, H); TAKE(g, H);
    TAKE(z, c->loop_rank); TAKE(tmp, H);
    TAKE(blocks, MAX_BLOCKS * H); TAKE(pre_h, H); TAKE(pre_blocks, MAX_BLOCKS * H); TAKE(prev_h, H);
    TAKE(prev_blocks, MAX_BLOCKS * H); TAKE(msgs, 4 * H); TAKE(res3, 3 * H);
    TAKE(q, A); TAKE(k, kv); TAKE(v, kv); TAKE(conv_out, kv); TAKE(rel, heads * c->rel_dim);
    TAKE(profile, (size_t)heads * extent); TAKE(sink, heads); TAKE(att, A); TAKE(gate, A);
    TAKE(dyn, max_u(c->kv_heads, c->kv_heads_swa) * c->conv_taps); TAKE(router, c->experts);
    TAKE(gu, 2 * c->ffn); TAKE(act, c->ffn); TAKE(depth, (MAX_BLOCKS + 1) * (size_t)(H + 1)); TAKE(scores, n_ctx);
#undef TAKE
    return at;
}

size_t ink2_scratch_floats(const Ink2Config *c, uint32_t n_ctx) { return carve(c, n_ctx, NULL, NULL); }

/* ------------------------------------------------------------- short convolutions */

/* Depthwise causal conv with residual: w [C, taps] with the last tap on the current token;
 * hist holds the previous taps-1 inputs, oldest first, and is shifted in place. */
static void short_conv(const float *w, float *hist, const float *x, float *out, uint32_t C, uint32_t taps) {
    float scale = 1.0f / sqrtf((float)(taps + 1));
    for (uint32_t ch = 0; ch < C; ch++) {
        float acc = w[(size_t)ch * taps + taps - 1] * x[ch];
        for (uint32_t j = 0; j + 1 < taps; j++) acc += w[(size_t)ch * taps + j] * hist[(size_t)j * C + ch];
        out[ch] = (acc + x[ch]) * scale;
    }
    memmove(hist, hist + C, (size_t)(taps - 2) * C * sizeof *hist);
    memcpy(hist + (size_t)(taps - 2) * C, x, C * sizeof *x);
}

/* Dynamic conv of the full layers: tap weights = static [taps, C] (tap 0 = current token) plus
 * per-token taps dyn [kv_heads, taps] shared by the channels of each kv head. */
static void dynamic_conv(const float *stat, const float *dyn, float *hist, const float *x, float *out,
                         uint32_t C, uint32_t taps, uint32_t head_dim) {
    float scale = 1.0f / sqrtf((float)(2 * taps + 1));
    for (uint32_t ch = 0; ch < C; ch++) {
        const float *d = dyn + (size_t)(ch / head_dim) * taps;
        float acc = 0;
        for (uint32_t lag = 0; lag < taps; lag++) {
            float past = lag == 0 ? x[ch] : hist[(size_t)(taps - 1 - lag) * C + ch];
            acc += (stat[(size_t)lag * C + ch] + d[lag]) * past;
        }
        out[ch] = (acc + x[ch]) * scale;
    }
    memmove(hist, hist + C, (size_t)(taps - 2) * C * sizeof *hist);
    memcpy(hist + (size_t)(taps - 2) * C, x, C * sizeof *x);
}

/* --------------------------------------------------------------------- attention */

static float log_scale(const Ink2Config *c, uint32_t pos) {
    float r = (float)(pos + 1) / (float)c->log_floor;
    return 1.0f + c->log_alpha * logf(r > 1.0f ? r : 1.0f);
}

static void attention(const Ink2Model *m, Ink2State *st, const Scratch *s, uint32_t i, uint32_t slot,
                      const float *hidden, const float *k_in, const float *v_in, float *out) {
    const Ink2Config *c = &m->c;
    const Ink2Layer *y = &m->layer[i];
    int full = c->full[i];
    uint32_t heads = full ? c->heads : c->heads_swa, kvh = full ? c->kv_heads : c->kv_heads_swa;
    uint32_t hd = full ? c->head_dim : c->head_dim_swa, kv = kvh * hd, t = st->pos;
    uint32_t extent = full ? c->rel_extent : c->window, taps = c->conv_taps;
    float tau = full ? log_scale(c, t) : 1.0f;
    /* queries: projection, learned per-head scale, L2 clip, log scaling (full layers) */
    ink2_matvec(&y->q, hidden, s->q);
    for (uint32_t h = 0; h < heads; h++) {
        float *qh = s->q + (size_t)h * hd;
        for (uint32_t d = 0; d < hd; d++) qh[d] *= y->q_clip[h * hd + d];
        ink2_l2_clip(qh, hd, c->qk_clip);
        for (uint32_t d = 0; d < hd; d++) qh[d] *= tau;
    }
    /* keys and values: projection, short conv, then L2 clip (keys) / RMS (values), into the cache */
    uint32_t cap = full ? st->n_ctx : (c->window < st->n_ctx ? c->window : st->n_ctx);
    float *kc = st->k[slot] + (size_t)(t % cap) * kv, *vc = st->v[slot] + (size_t)(t % cap) * kv;
    ink2_matvec(&y->k, k_in, s->k);
    if (full) {
        ink2_matvec(&y->k_conv_proj, k_in, s->dyn);
        dynamic_conv(y->k_static, s->dyn, st->conv[0][slot], s->k, kc, kv, taps, hd);
    } else {
        short_conv(y->k_conv, st->conv[0][slot], s->k, kc, kv, taps);
    }
    ink2_matvec(&y->v, v_in, s->v);
    if (full) {
        ink2_matvec(&y->v_conv_proj, v_in, s->dyn);
        dynamic_conv(y->v_static, s->dyn, st->conv[1][slot], s->v, vc, kv, taps, hd);
    } else {
        short_conv(y->v_conv, st->conv[1][slot], s->v, vc, kv, taps);
    }
    for (uint32_t h = 0; h < kvh; h++) {
        ink2_l2_clip(kc + (size_t)h * hd, hd, c->qk_clip);
        ink2_rms(vc + (size_t)h * hd, vc + (size_t)h * hd, hd, c->eps);
    }
    /* relative position bias: per-head relative states mix a bank of distance profiles */
    ink2_matvec(&y->rel, hidden, s->rel);
    uint32_t reach = t + 1 < extent ? t + 1 : extent;
    for (uint32_t h = 0; h < heads; h++) {
        float *r = s->rel + (size_t)h * c->rel_dim;
        for (uint32_t d = 0; d < c->rel_dim; d++) r[d] *= y->rel_clip[h * c->rel_dim + d];
        ink2_l2_clip(r, c->rel_dim, c->rel_clip);
        for (uint32_t d = 0; d < c->rel_dim; d++) r[d] *= tau;
        for (uint32_t dist = 0; dist < reach; dist++) {
            float acc = 0;
            for (uint32_t d = 0; d < c->rel_dim; d++) acc += r[d] * y->rel_bias[(size_t)d * extent + dist];
            s->profile[(size_t)h * extent + dist] = acc;
        }
    }
    ink2_matvec(&y->sink, hidden, s->sink);
    uint32_t lo = full ? 0 : (t + 1 > c->window ? t + 1 - c->window : 0);
    float inv = 1.0f / sqrtf((float)hd);
    for (uint32_t h = 0; h < heads; h++) {
        const float *qh = s->q + (size_t)h * hd;
        uint32_t g = h / (heads / kvh);
        float mx = s->sink[h];
        for (uint32_t p = lo; p <= t; p++) {
            const float *kp = st->k[slot] + (size_t)(p % cap) * kv + (size_t)g * hd;
            float dot = 0;
            for (uint32_t d = 0; d < hd; d++) dot += qh[d] * kp[d];
            uint32_t dist = t - p;
            float sc = dot * inv + (dist < extent ? s->profile[(size_t)h * extent + dist] : 0.0f);
            s->scores[p] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = expf(s->sink[h] - mx);                        /* the sink: probability mass, no value */
        for (uint32_t p = lo; p <= t; p++) sum += (s->scores[p] = expf(s->scores[p] - mx));
        float *oh = s->att + (size_t)h * hd;
        memset(oh, 0, hd * sizeof *oh);
        for (uint32_t p = lo; p <= t; p++) {
            const float *vp = st->v[slot] + (size_t)(p % cap) * kv + (size_t)g * hd;
            float w = s->scores[p] / sum;
            for (uint32_t d = 0; d < hd; d++) oh[d] += w * vp[d];
        }
    }
    ink2_matvec(&y->gate, hidden, s->gate);
    for (uint32_t j = 0; j < heads * hd; j++) s->att[j] *= ink2_sigmoid(s->gate[j]);
    ink2_matvec(&y->o, s->att, out);
}

/* ----------------------------------------------------------------- experts and gates */

static void moe(const Ink2Model *m, const Scratch *s, uint32_t i, const float *x, float *out) {
    const Ink2Config *c = &m->c;
    const Ink2Layer *y = &m->layer[i];
    ink2_matvec(&y->router, x, s->router);
    uint32_t chosen[64];
    float weight[64], total = 0;
    for (uint32_t e = 0; e < c->experts; e++) s->router[e] = ink2_sigmoid(s->router[e]);
    for (uint32_t k = 0; k < c->top_k; k++) {               /* top-k by score + bias, weights from the score */
        uint32_t best = UINT32_MAX;
        for (uint32_t e = 0; e < c->experts; e++) {
            int taken = 0;
            for (uint32_t j = 0; j < k; j++) taken |= chosen[j] == e;
            if (!taken && (best == UINT32_MAX || s->router[e] + y->router_bias[e] > s->router[best] + y->router_bias[best]))
                best = e;
        }
        chosen[k] = best;
        total += weight[k] = s->router[best];
    }
    memset(out, 0, c->hidden * sizeof *out);
    for (uint32_t k = 0; k < c->top_k; k++) {
        ink2_expert_matvec(&y->gate_up, chosen[k], x, s->gu);
        for (uint32_t j = 0; j < c->ffn; j++) {
            float g = s->gu[j], u = s->gu[c->ffn + j];
            s->act[j] = ink2_softcap(g, c->gate_softcap) * ink2_sigmoid(g) * ink2_softcap(u, c->up_softcap);
        }
        ink2_expert_matvec(&y->down, chosen[k], s->act, s->ey);
        float w = weight[k] / (total + 1e-20f) * c->route_scale;
        for (uint32_t j = 0; j < c->hidden; j++) out[j] += w * s->ey[j];
    }
}

/* (1 - tanh(F z)) h + tanh(G z) msg, z = D [rms(h); rms(msg)]; in place on h. */
static void message_gate(const Ink2Layer *y, int which, const Ink2Config *c, const Scratch *s, float *h, const float *msg) {
    uint32_t H = c->hidden;
    ink2_rms(h, s->cat, H, c->eps);
    ink2_rms(msg, s->cat + H, H, c->eps);
    ink2_matvec(&y->ctrl_down[which], s->cat, s->z);
    ink2_matvec(&y->ctrl_forget[which], s->z, s->f);
    ink2_matvec(&y->ctrl_gain[which], s->z, s->g);
    for (uint32_t j = 0; j < H; j++) h[j] = (1.0f - tanhf(s->f[j])) * h[j] + tanhf(s->g[j]) * msg[j];
}

/* ------------------------------------------------------------------------ layer */

static void layer(const Ink2Model *m, Ink2State *st, const Scratch *s, uint32_t i, uint32_t slot,
                  uint32_t nb, const float *msgs) {
    const Ink2Config *c = &m->c;
    const Ink2Layer *y = &m->layer[i];
    uint32_t H = c->hidden;
    const float *states[MAX_BLOCKS + 1];
    for (uint32_t b = 0; b < nb; b++) states[b] = s->blocks + (size_t)b * H;
    states[nb] = s->h;
    if (i == 0) {
        memcpy(s->q_in, s->h, H * sizeof(float));
        memcpy(s->k_in, s->h, H * sizeof(float));
        memcpy(s->v_in, s->h, H * sizeof(float));
    } else if (c->full[i]) {
        ink2_depth_attention(y->attn_query, 3, states, nb + 1, H, s->res3, s->depth);
        memcpy(s->q_in, s->res3, H * sizeof(float));
        memcpy(s->k_in, s->res3 + H, H * sizeof(float));
        memcpy(s->v_in, s->res3 + 2 * H, H * sizeof(float));
    } else {
        ink2_depth_attention(y->attn_query, 1, states, nb + 1, H, s->q_in, s->depth);
        memcpy(s->k_in, s->q_in, H * sizeof(float));
        memcpy(s->v_in, s->q_in, H * sizeof(float));
    }
    if (msgs) {
        message_gate(y, INK2_CTRL_Q, c, s, s->q_in, msgs);
        message_gate(y, INK2_CTRL_K, c, s, s->k_in, msgs + H);
        message_gate(y, INK2_CTRL_V, c, s, s->v_in, msgs + 2 * H);
    }
    if (c->full[i]) {
        ink2_rms_w(s->q_in, y->q_norm, s->q_in, H, c->eps);
        ink2_rms_w(s->k_in, y->k_norm, s->k_in, H, c->eps);
        ink2_rms_w(s->v_in, y->v_norm, s->v_in, H, c->eps);
    } else {
        ink2_rms_w(s->q_in, y->attn_norm, s->q_in, H, c->eps);
        ink2_rms_w(s->k_in, y->attn_norm, s->k_in, H, c->eps);
        ink2_rms_w(s->v_in, y->attn_norm, s->v_in, H, c->eps);
    }
    attention(m, st, s, i, slot, s->q_in, s->k_in, s->v_in, s->tmp);
    short_conv(y->post_attn_conv, st->conv[2][slot], s->tmp, s->a, H, c->conv_taps);
    /* at a block boundary the layer input becomes a residual source and the sum restarts */
    uint32_t n = nb;
    if (i % c->block == 0) {
        states[n++] = s->h;
        memcpy(s->resid, s->a, H * sizeof(float));
    } else {
        for (uint32_t j = 0; j < H; j++) s->resid[j] = s->h[j] + s->a[j];
    }
    states[n] = s->resid;
    ink2_depth_attention(y->ffn_query, 1, states, n + 1, H, s->m_in, s->depth);
    if (msgs) message_gate(y, INK2_CTRL_FFN, c, s, s->m_in, msgs + 3 * H);
    ink2_rms_w(s->m_in, y->ffn_norm, s->x, H, c->eps);
    moe(m, s, i, s->x, s->moe_out);
    short_conv(y->post_ffn_conv, st->conv[3][slot], s->moe_out, s->tmp, H, c->conv_taps);
    for (uint32_t j = 0; j < H; j++) s->new_h[j] = s->resid[j] + s->tmp[j];
}

int ink2_cpu_token(const Ink2Model *m, Ink2State *st, int32_t token, float *logits, float *trace) {
    const Ink2Config *c = &m->c;
    if (st->pos >= st->n_ctx || token < 0 || (uint32_t)token >= c->vocab) return -1;
    Scratch s;
    carve(c, st->n_ctx, st->scratch, &s);
    uint32_t H = c->hidden, nb = 0, pre_nb = 0, prev_nb = 0;
    const uint16_t *row = (const uint16_t *)m->embed.data + (size_t)token * H;
    for (uint32_t j = 0; j < H; j++) s.tmp[j] = ink2_bf16(row[j]);
    ink2_rms_w(s.tmp, m->embed_norm, s.h, H, c->eps);
    for (size_t k = 0; k < m->n_steps; k++) {
        const LoopStep *step = &m->steps[k];
        if (step->first_of_pass) {          /* keep the finished pass for the messages, restart from pre-loop */
            prev_nb = nb > pre_nb + 1 ? nb - pre_nb - 1 : 0;
            memcpy(s.prev_blocks, s.blocks + (size_t)(pre_nb + 1) * H, (size_t)prev_nb * H * sizeof(float));
            memcpy(s.prev_h, s.h, H * sizeof(float));
            memcpy(s.h, s.pre_h, H * sizeof(float));
            memcpy(s.blocks, s.pre_blocks, (size_t)pre_nb * H * sizeof(float));
            nb = pre_nb;
        }
        if (step->layer == c->loop_start && step->pass == 0) {
            memcpy(s.pre_h, s.h, H * sizeof(float));
            memcpy(s.pre_blocks, s.blocks, (size_t)nb * H * sizeof(float));
            pre_nb = nb;
        }
        const float *msgs = NULL;
        if (step->pass > 0) {
            const float *states[MAX_BLOCKS + 1];
            for (uint32_t b = 0; b < prev_nb; b++) states[b] = s.prev_blocks + (size_t)b * H;
            states[prev_nb] = s.prev_h;
            ink2_depth_attention(m->msg_query + (size_t)(step->layer - c->loop_start) * 4 * H, 4, states,
                                 prev_nb + 1, H, s.msgs, s.depth);
            msgs = s.msgs;
        }
        layer(m, st, &s, step->layer, step->slot, nb, msgs);
        if (step->layer % c->block == 0) memcpy(s.blocks + (size_t)nb++ * H, s.h, H * sizeof(float));
        memcpy(s.h, s.new_h, H * sizeof(float));
        if (trace) memcpy(trace + k * H, s.h, H * sizeof(float));
    }
    const float *states[MAX_BLOCKS + 1];
    for (uint32_t b = 0; b < nb; b++) states[b] = s.blocks + (size_t)b * H;
    states[nb] = s.h;
    ink2_depth_attention(m->output_query, 1, states, nb + 1, H, s.tmp, s.depth);
    ink2_rms_w(s.tmp, m->output_norm, s.x, H, c->eps);
    ink2_matvec(&m->output, s.x, logits);
    for (uint32_t v = 0; v < c->vocab_unpadded; v++) logits[v] = ink2_softcap(logits[v], c->logit_softcap);
    st->pos++;
    return 0;
}
