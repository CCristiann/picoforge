/* The Mistral 5 Nano forward on the CPU, one token at a time: the C link of the reference chain
 * (principle 2). Plain FP32; norms and softmax sum in double. Every operation follows
 * tools/oracle/m5_reference.py, which follows mlx-lm's nemochonk model (PR #2203). */
#include "m5_model.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- weights */

static float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, f = h & 1023, bits;
    if (e == 0) {
        if (!f) bits = s;
        else { e = 127 - 15 + 1; while (!(f & 1024)) { f <<= 1; e--; } bits = s | (e << 23) | ((f & 1023) << 13); }
    } else if (e == 31) bits = s | 0x7f800000u | (f << 13);
    else bits = s | ((e + 127 - 15) << 23) | (f << 13);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static const float E2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

static float row_dot(const M5Mat *w, uint32_t r, const float *x) {
    float s = 0;
    if (w->type == 0) {
        const float *row = (const float *)w->data + (size_t)r * w->cols;
        for (uint32_t c = 0; c < w->cols; c++) s += row[c] * x[c];
        return s;
    }
    const uint8_t *row = w->data + (size_t)r * (w->cols / 32) * 34;
    for (uint32_t b = 0; b < w->cols / 32; b++, row += 34) {
        uint16_t dh;
        memcpy(&dh, row, 2);
        const float d = half_to_float(dh);
        const int8_t *q = (const int8_t *)(row + 2);
        for (uint32_t i = 0; i < 32; i++) s += (d * (float)q[i]) * x[b * 32 + i];
    }
    return s;
}

typedef struct { const M5Mat *w; const M5Experts *ex; uint32_t e; const float *x; float *y; } Rows;
enum { ROWS = 64 };

static void mat_rows(void *ctx, size_t i) {
    const Rows *j = ctx;
    const uint32_t end = (uint32_t)(i + 1) * ROWS < j->w->rows ? (uint32_t)(i + 1) * ROWS : j->w->rows;
    for (uint32_t r = (uint32_t)i * ROWS; r < end; r++) j->y[r] = row_dot(j->w, r, j->x);
}

void m5_matvec(const M5Mat *w, const float *x, float *y) {
    Rows j = {w, NULL, 0, x, y};
    dispatch_apply_f((w->rows + ROWS - 1) / ROWS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, mat_rows);
}

void m5_embed_row(const M5Mat *w, uint32_t row, float *out) {
    if (w->type == 0) { memcpy(out, (const float *)w->data + (size_t)row * w->cols, w->cols * 4); return; }
    const uint8_t *p = w->data + (size_t)row * (w->cols / 32) * 34;
    for (uint32_t b = 0; b < w->cols / 32; b++, p += 34) {
        uint16_t dh;
        memcpy(&dh, p, 2);
        const float d = half_to_float(dh);
        for (uint32_t i = 0; i < 32; i++) out[b * 32 + i] = d * (float)((const int8_t *)(p + 2))[i];
    }
}

static void expert_rows(void *ctx, size_t i) {
    const Rows *j = ctx;
    const M5Experts *w = j->ex;
    const size_t row_bytes = (size_t)(w->cols / 32) * 17;
    const uint8_t *base = w->data + (size_t)j->e * w->rows * row_bytes;
    const uint32_t end = (uint32_t)(i + 1) * ROWS < w->rows ? (uint32_t)(i + 1) * ROWS : w->rows;
    for (uint32_t r = (uint32_t)i * ROWS; r < end; r++) {
        const uint8_t *blk = base + r * row_bytes;
        float s = 0;
        for (uint32_t b = 0; b < w->cols / 32; b++, blk += 17) {
            const float scale = ldexpf(1.0f, (int)blk[0] - 127);
            for (uint32_t k = 0; k < 16; k++) {             /* column k, then 16 + k: both nibbles */
                s += (E2M1[blk[1 + k] & 15] * scale) * j->x[b * 32 + k];
                s += (E2M1[blk[1 + k] >> 4] * scale) * j->x[b * 32 + 16 + k];
            }
        }
        j->y[r] = s;
    }
}

void m5_expert_matvec(const M5Experts *w, uint32_t e, const float *x, float *y) {
    Rows j = {NULL, w, e, x, y};
    dispatch_apply_f((w->rows + ROWS - 1) / ROWS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, expert_rows);
}

/* ---------------------------------------------------------------- elementwise */

static void rms(const float *x, const float *w, float *y, uint32_t n, float eps) {
    double ss = 0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float inv = (float)(1.0 / sqrt(ss / n + eps));
    for (uint32_t i = 0; i < n; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void layer_norm(const float *x, const float *w, const float *b, float *y, uint32_t n, float eps) {
    double mu = 0, var = 0;
    for (uint32_t i = 0; i < n; i++) mu += x[i];
    mu /= n;
    for (uint32_t i = 0; i < n; i++) var += (x[i] - mu) * (x[i] - mu);
    const double inv = 1.0 / sqrt(var / n + eps);
    for (uint32_t i = 0; i < n; i++) y[i] = (float)((x[i] - mu) * inv) * w[i] + b[i];
}

static float silu(float x) { return x / (1.0f + expf(-x)); }
static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static float sq_relu(float x, float limit) {
    if (limit > 0) x = limit * tanhf(x / limit);
    return x > 0 ? x * x : 0.0f;
}

/* read: rms(sum_s r[s] streams[s], norm) */
static void wide_read(const float *streams, const float *r, const float *norm, float *out, uint32_t S, uint32_t D, float eps) {
    for (uint32_t i = 0; i < D; i++) {
        float acc = 0;
        for (uint32_t s = 0; s < S; s++) acc += streams[s * D + i] * r[s];
        out[i] = acc;
    }
    rms(out, norm, out, D, eps);
}

static void wide_write(float *streams, const M5Conn *c, const float *update, uint32_t S, uint32_t D) {
    for (uint32_t s = 0; s < S; s++)
        for (uint32_t i = 0; i < D; i++) streams[s * D + i] = streams[s * D + i] * c->retain[s] + update[i] * c->write[s];
}

/* ---------------------------------------------------------------- state */

int m5_state_init(M5State *s, const M5Model *m, uint32_t n_ctx) {
    memset(s, 0, sizeof *s);
    const M5Config *c = &m->c;
    s->n_ctx = n_ctx;
    const size_t channels = (size_t)c->gdp_heads * c->gdp_dk + (size_t)c->gdp_steps * c->gdp_heads * (c->gdp_dk + c->gdp_dv);
    for (uint32_t b = 0; b < c->blocks; b++) {
        if (c->mixer[b] == 'M') {
            s->conv[b] = calloc((c->gdp_conv - 1) * channels, sizeof(float));
            s->state[b] = calloc((size_t)c->gdp_heads * c->gdp_dv * c->gdp_dk, sizeof(float));
            if (!s->conv[b] || !s->state[b]) return -1;
        } else {
            s->k[b] = calloc((size_t)n_ctx * c->head_dim, sizeof(float));
            s->v[b] = calloc((size_t)n_ctx * c->head_dim, sizeof(float));
            s->ik[b] = calloc((size_t)n_ctx * c->dsa_dim, sizeof(float));
            if (!s->k[b] || !s->v[b] || !s->ik[b]) return -1;
        }
    }
    return 0;
}

void m5_state_free(M5State *s) {
    for (uint32_t b = 0; b < M5_MAX_BLOCKS; b++) {
        free(s->conv[b]); free(s->state[b]); free(s->k[b]); free(s->v[b]); free(s->ik[b]);
    }
    free(s->scratch);
    memset(s, 0, sizeof *s);
}

/* ---------------------------------------------------------------- mixers */

static void gdp(const M5Model *m, M5State *st, uint32_t b, const float *x, float *out) {
    const M5Config *c = &m->c;
    const M5Block *k = &m->b[b];
    const uint32_t H = c->gdp_heads, Dk = c->gdp_dk, Dv = c->gdp_dv, R = c->gdp_steps, K = c->gdp_conv;
    const uint32_t dq = H * Dk, dk = R * H * Dk, dv = R * H * Dv, C = dq + dk + dv;
    float *mixed = malloc((size_t)C * sizeof(float)), *cur = malloc((size_t)C * sizeof(float));
    float *gate = malloc((size_t)H * Dv * sizeof(float)), *y = calloc((size_t)H * Dv, sizeof(float));
    float a[64], beta[256];
    m5_matvec(&k->gq, x, cur);
    m5_matvec(&k->gk, x, cur + dq);
    m5_matvec(&k->gv, x, cur + dq + dk);
    /* causal depthwise convolution over the last K inputs; tap K-1 is the current token */
    float *win = st->conv[b];
    for (uint32_t ch = 0; ch < C; ch++) {
        float acc = 0;
        for (uint32_t j = 0; j + 1 < K; j++) acc += win[(size_t)j * C + ch] * k->conv[(size_t)ch * K + j];
        acc += cur[ch] * k->conv[(size_t)ch * K + K - 1];
        mixed[ch] = silu(acc);
    }
    memmove(win, win + C, (size_t)(K - 2) * C * sizeof(float));
    memcpy(win + (size_t)(K - 2) * C, cur, (size_t)C * sizeof(float));
    float *q = mixed, *kk = mixed + dq, *v = mixed + dq + dk;
    for (uint32_t h = 0; h < H; h++) {                   /* q scaled by Dk^-0.5 as well */
        double sq = 0;
        for (uint32_t i = 0; i < Dk; i++) sq += (double)q[h * Dk + i] * q[h * Dk + i];
        const float f = (float)(1.0 / sqrt(sq + 1e-6)) / sqrtf((float)Dk);
        for (uint32_t i = 0; i < Dk; i++) q[h * Dk + i] *= f;
    }
    for (uint32_t r = 0; r < R * H; r++) {
        double sq = 0;
        for (uint32_t i = 0; i < Dk; i++) sq += (double)kk[r * Dk + i] * kk[r * Dk + i];
        const float f = (float)(1.0 / sqrt(sq + 1e-6));
        for (uint32_t i = 0; i < Dk; i++) kk[r * Dk + i] *= f;
    }
    m5_matvec(&k->gdecay, x, a);
    m5_matvec(&k->gbeta, x, beta);
    for (uint32_t h = 0; h < H; h++) {
        const float g = expf(-expf(k->a_log[h]) * softplusf(a[h] + k->dt_bias[h]));
        float *S = st->state[b] + (size_t)h * Dv * Dk;   /* [Dv, Dk] */
        for (uint32_t i = 0; i < Dv * Dk; i++) S[i] *= g;
        for (uint32_t r = 0; r < R; r++) {
            const float *kr = kk + (size_t)(r * H + h) * Dk, *vr = v + (size_t)(r * H + h) * Dv;
            const float bt = sigmoidf(beta[r * H + h]);
            for (uint32_t j = 0; j < Dv; j++) {
                float mem = 0;
                for (uint32_t i = 0; i < Dk; i++) mem += S[j * Dk + i] * kr[i];
                const float delta = (vr[j] - mem) * bt;
                for (uint32_t i = 0; i < Dk; i++) S[j * Dk + i] += kr[i] * delta;
            }
        }
        for (uint32_t j = 0; j < Dv; j++) {
            float o = 0;
            for (uint32_t i = 0; i < Dk; i++) o += S[j * Dk + i] * q[h * Dk + i];
            y[h * Dv + j] = o;
        }
    }
    m5_matvec(&k->ggate, x, gate);
    for (uint32_t i = 0; i < H * Dv; i++) y[i] *= silu(gate[i]);
    for (uint32_t h = 0; h < H; h++) rms(y + h * Dv, NULL, y + h * Dv, Dv, c->eps);
    for (uint32_t i = 0; i < H * Dv; i++) y[i] *= k->o_norm[i];
    m5_matvec(&k->go, y, out);
    free(mixed); free(cur); free(gate); free(y);
}

static int cmp_desc(const void *a, const void *b) {
    const float x = ((const float *)a)[0], y = ((const float *)b)[0];
    if (x != y) return x < y ? 1 : -1;
    return ((const float *)a)[1] < ((const float *)b)[1] ? -1 : 1;     /* lower position first on ties */
}

static void attention(const M5Model *m, M5State *st, uint32_t b, const float *x, float *out) {
    const M5Config *c = &m->c;
    const M5Block *k = &m->b[b];
    const uint32_t Hq = c->heads, hd = c->head_dim, n = st->pos + 1, ih = c->dsa_heads, id = c->dsa_dim;
    float *q = malloc((size_t)Hq * hd * sizeof(float)), *o = malloc((size_t)Hq * hd * sizeof(float));
    float *kc = st->k[b], *vc = st->v[b], *ikc = st->ik[b];
    m5_matvec(&k->aq, x, q);
    m5_matvec(&k->ak, x, kc + (size_t)st->pos * hd);
    m5_matvec(&k->av, x, vc + (size_t)st->pos * hd);
    float tmp[256];
    m5_matvec(&k->ik, x, tmp);
    layer_norm(tmp, k->ik_norm_w, k->ik_norm_b, ikc + (size_t)st->pos * id, id, c->dsa_eps);
    uint32_t *sel = malloc((size_t)n * sizeof(uint32_t)), ns = n;
    for (uint32_t s = 0; s < n; s++) sel[s] = s;
    if (n > c->dsa_topk) {                               /* the indexer keeps the top-k positions */
        float *xn = malloc((size_t)c->hidden * sizeof(float)), *qi = malloc((size_t)ih * id * sizeof(float)), w[16];
        layer_norm(x, k->iq_norm_w, k->iq_norm_b, xn, c->hidden, c->dsa_eps);
        m5_matvec(&k->iq, xn, qi);
        m5_matvec(&k->iw, x, w);
        const float ws = 1.0f / sqrtf((float)(id * ih));
        float *pairs = malloc((size_t)n * 2 * sizeof(float));
        for (uint32_t s = 0; s < n; s++) {
            float score = 0;
            for (uint32_t h = 0; h < ih; h++) {
                float d = 0;
                for (uint32_t i = 0; i < id; i++) d += qi[h * id + i] * ikc[(size_t)s * id + i];
                score += (d > 0 ? d : 0) * (w[h] * ws);
            }
            pairs[2 * s] = score;
            pairs[2 * s + 1] = (float)s;
        }
        qsort(pairs, n, 2 * sizeof(float), cmp_desc);
        ns = c->dsa_topk;
        for (uint32_t s = 0; s < ns; s++) sel[s] = (uint32_t)pairs[2 * s + 1];
        free(xn); free(qi); free(pairs);
    }
    double *p = malloc((size_t)ns * sizeof(double));
    const double scale = 1.0 / sqrt((double)hd);
    for (uint32_t h = 0; h < Hq; h++) {
        double mx = -INFINITY, sum = 0;
        for (uint32_t j = 0; j < ns; j++) {
            double d = 0;
            for (uint32_t i = 0; i < hd; i++) d += (double)q[h * hd + i] * kc[(size_t)sel[j] * hd + i];
            p[j] = d * scale;
            if (p[j] > mx) mx = p[j];
        }
        for (uint32_t j = 0; j < ns; j++) { p[j] = exp(p[j] - mx); sum += p[j]; }
        for (uint32_t i = 0; i < hd; i++) {
            double acc = 0;
            for (uint32_t j = 0; j < ns; j++) acc += p[j] * vc[(size_t)sel[j] * hd + i];
            o[h * hd + i] = (float)(acc / sum);
        }
    }
    m5_matvec(&k->ao, o, out);
    free(q); free(o); free(sel); free(p);
}

/* ---------------------------------------------------------------- feed-forward */

static void ffn_pair(const M5Mat *w1, const M5Mat *w2, const float *x, float *out, float clamp) {
    float *h = malloc((size_t)w1->rows * sizeof(float));
    m5_matvec(w1, x, h);
    for (uint32_t i = 0; i < w1->rows; i++) h[i] = sq_relu(h[i], clamp);
    m5_matvec(w2, h, out);
    free(h);
}

static void moe(const M5Model *m, uint32_t b, const float *x, const float *shortcut, float *out, int32_t *route) {
    const M5Config *c = &m->c;
    const M5Block *k = &m->b[b];
    const uint32_t E = c->experts, Lt = c->latent, F = c->expert_hidden, D = c->hidden;
    float *logits = malloc(E * sizeof(float)), *lat = malloc(Lt * sizeof(float)), *acc = calloc(Lt, sizeof(float));
    float *h = malloc(F * sizeof(float)), *y = malloc(Lt * sizeof(float)), *routed = malloc(D * sizeof(float));
    ffn_pair(&k->sh_w1, &k->sh_w2, x, out, c->clamp);
    m5_matvec(&k->router, shortcut, logits);
    uint32_t top[16];
    float weight[16], total = 0;
    for (uint32_t j = 0; j < c->used; j++) {             /* top-k by score + bias, lowest index on ties */
        int best = -1;
        float best_v = -INFINITY;
        for (uint32_t e = 0; e < E; e++) {
            int taken = 0;
            for (uint32_t t = 0; t < j; t++) taken |= top[t] == e;
            if (taken) continue;
            const float v = (c->bias_on_logits ? logits[e] : sigmoidf(logits[e])) + k->router_bias[e];
            if (best < 0 || v > best_v) { best = (int)e; best_v = v; }
        }
        top[j] = (uint32_t)best;
        weight[j] = sigmoidf(logits[best]);
        total += weight[j];
    }
    m5_matvec(&k->lat_down, shortcut, lat);
    for (uint32_t j = 0; j < c->used; j++) {
        const float w = (c->normalize_weights ? weight[j] / (total + 1e-20f) : weight[j]) * c->routed_scale;
        m5_expert_matvec(&k->ex_w1, top[j], lat, h);
        for (uint32_t i = 0; i < F; i++) h[i] = sq_relu(h[i], c->clamp);
        m5_expert_matvec(&k->ex_w2, top[j], h, y);
        for (uint32_t i = 0; i < Lt; i++) acc[i] += y[i] * w;
        if (route) route[j] = (int32_t)top[j];
    }
    rms(acc, k->lat_norm, acc, Lt, c->eps);
    m5_matvec(&k->lat_up, acc, routed);
    for (uint32_t i = 0; i < D; i++) out[i] += routed[i];
    free(logits); free(lat); free(acc); free(h); free(y); free(routed);
}

/* ---------------------------------------------------------------- token */

int m5_cpu_token(const M5Model *m, M5State *st, int32_t token, float *logits, float *trace, int32_t *routes) {
    const M5Config *c = &m->c;
    if (st->pos >= st->n_ctx) return -1;
    const uint32_t D = c->hidden, S = c->streams;
    float *streams = malloc((size_t)S * D * sizeof(float)), *cur = malloc(D * sizeof(float));
    float *shortcut = malloc(D * sizeof(float)), *upd = malloc(D * sizeof(float));
    m5_embed_row(&m->embed, (uint32_t)token, cur);
    for (uint32_t s = 0; s < S; s++) memcpy(streams + (size_t)s * D, cur, D * sizeof(float));
    for (uint32_t b = 0; b < c->blocks; b++) {
        const M5Block *k = &m->b[b];
        wide_read(streams, k->attn_conn.read, k->attn_norm, cur, S, D, c->eps);
        if (c->ffn[b] == 'E') wide_read(streams, k->sc_read, k->sc_norm, shortcut, S, D, c->eps);
        if (c->mixer[b] == 'M') gdp(m, st, b, cur, upd);
        else attention(m, st, b, cur, upd);
        wide_write(streams, &k->attn_conn, upd, S, D);
        if (routes) for (uint32_t j = 0; j < c->used; j++) routes[(size_t)b * c->used + j] = -1;
        if (c->ffn[b]) {
            wide_read(streams, k->ffn_conn.read, k->ffn_norm, cur, S, D, c->eps);
            if (c->ffn[b] == '-') ffn_pair(&k->w1, &k->w2, cur, upd, c->clamp);
            else moe(m, b, cur, shortcut, upd, routes ? routes + (size_t)b * c->used : NULL);
            wide_write(streams, &k->ffn_conn, upd, S, D);
        }
        if (trace) memcpy(trace + (size_t)b * S * D, streams, (size_t)S * D * sizeof(float));
    }
    wide_read(streams, m->output_read, m->output_norm, cur, S, D, c->eps);
    if (logits) m5_matvec(&m->output, cur, logits);
    st->pos++;
    free(streams); free(cur); free(shortcut); free(upd);
    return 0;
}
