#include "ink2_ops.h"
#include "ink2_config.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>

float ink2_bf16(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* E2M1 values (Transformers b62646bb Inkling2LoopDequantizeExperts.E2M1_VALUES) */
static const float E2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

/* float8 E4M3 (fn: no infinities), as stored in the checkpoint's scales and MXFP8 values. */
static float e4m3(uint8_t code) {
    int exp = (code >> 3) & 0xF, man = code & 7;
    float v = exp == 0 ? ldexpf((float)man, -9) : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    return (code & 0x80) ? -v : v;
}

typedef struct { const Ink2Mat *w; const float *x; float *y; uint32_t chunk; } MatvecJob;

static void matvec_rows(void *ctx, size_t part) {
    const MatvecJob *j = ctx;
    uint32_t r0 = (uint32_t)part * j->chunk, r1 = r0 + j->chunk;
    if (r1 > j->w->rows) r1 = j->w->rows;
    uint32_t cols = j->w->cols;
    for (uint32_t r = r0; r < r1; r++) {
        float acc = 0;
        if (j->w->type == 30) {
            const uint16_t *row = (const uint16_t *)j->w->data + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) acc += ink2_bf16(row[c]) * j->x[c];
        } else {
            const float *row = (const float *)j->w->data + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) acc += row[c] * j->x[c];
        }
        j->y[r] = acc;
    }
}

void ink2_matvec(const Ink2Mat *w, const float *x, float *y) {
    MatvecJob j = {w, x, y, 64};
    size_t parts = (w->rows + j.chunk - 1) / j.chunk;
    if (parts == 1) matvec_rows(&j, 0);
    else dispatch_apply_f(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, matvec_rows);
}

/* One row of an expert: NVFP4 rows are 64-value ggml blocks (4 unsigned-E4M3 scales, then in each
 * 16-value sub-block byte j = element j low nibble, element j+8 high nibble); MXFP8 rows are
 * 33-byte blocks (E8M0 scale, 32 E4M3 values). */
static float expert_row(const Ink2Experts *w, const uint8_t *row, const float *x) {
    float acc = 0;
    if (w->type == INK2_NVFP4) {
        for (uint32_t b = 0; b < w->cols / 64; b++, row += 36)
            for (int s = 0; s < 4; s++) {
                float d = e4m3(row[s]);
                const uint8_t *q = row + 4 + 8 * s;
                const float *xs = x + 64 * b + 16 * s;
                float part = 0;
                for (int k = 0; k < 8; k++) part += E2M1[q[k] & 15] * xs[k] + E2M1[q[k] >> 4] * xs[k + 8];
                acc += part * d;
            }
    } else {
        for (uint32_t b = 0; b < w->cols / 32; b++, row += 33) {
            float part = 0;
            for (uint32_t k = 0; k < 32; k++) part += e4m3(row[1 + k]) * x[32 * b + k];
            acc += part * ldexpf(1.0f, (int)row[0] - 127);
        }
    }
    return acc;
}

typedef struct { const Ink2Experts *w; const uint8_t *base; size_t row_bytes; const float *x; float *y; } ExpertJob;

static void expert_rows(void *ctx, size_t part) {
    const ExpertJob *j = ctx;
    uint32_t r0 = (uint32_t)part * 64, r1 = r0 + 64 < j->w->rows ? r0 + 64 : j->w->rows;
    for (uint32_t r = r0; r < r1; r++) j->y[r] = expert_row(j->w, j->base + r * j->row_bytes, j->x);
}

void ink2_expert_matvec(const Ink2Experts *w, uint32_t e, const float *x, float *y) {
    size_t row_bytes = w->type == INK2_NVFP4 ? w->cols / 64 * 36 : w->cols / 32 * 33;
    ExpertJob j = {w, w->data + (size_t)e * w->rows * row_bytes, row_bytes, x, y};
    dispatch_apply_f((w->rows + 63) / 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, expert_rows);
    if (w->factor) {                         /* NVFP4: per-expert amax / denominator */
        float f = w->factor[e];
        for (uint32_t r = 0; r < w->rows; r++) y[r] *= f;
    }
}

void ink2_rms(const float *x, float *y, uint32_t n, float eps) {
    float ss = 0;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) y[i] = x[i] * inv;
}

void ink2_rms_w(const float *x, const float *w, float *y, uint32_t n, float eps) {
    ink2_rms(x, y, n, eps);
    for (uint32_t i = 0; i < n; i++) y[i] *= w[i];
}

void ink2_l2_clip(float *x, uint32_t n, float threshold) {
    float ss = 0;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = threshold / (sqrtf(ss) + 1e-6f);
    if (scale < 1.0f)
        for (uint32_t i = 0; i < n; i++) x[i] *= scale;
}

float ink2_softcap(float x, float cap) { return tanhf(x / cap) * cap; }
float ink2_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void ink2_depth_attention(const float *queries, uint32_t nq, const float *const *states, uint32_t ns,
                          uint32_t n, float *out, float *scratch) {
    float *normed = scratch, *p = scratch + (size_t)ns * n;
    for (uint32_t s = 0; s < ns; s++) ink2_rms(states[s], normed + (size_t)s * n, n, 1e-6f);
    float scale = 1.0f / sqrtf((float)n);
    for (uint32_t q = 0; q < nq; q++) {
        const float *qv = queries + (size_t)q * n;
        float mx = -INFINITY;
        for (uint32_t s = 0; s < ns; s++) {
            float dot = 0;
            for (uint32_t i = 0; i < n; i++) dot += qv[i] * normed[(size_t)s * n + i];
            p[s] = dot * scale;
            if (p[s] > mx) mx = p[s];
        }
        float sum = 0;
        for (uint32_t s = 0; s < ns; s++) sum += (p[s] = expf(p[s] - mx));
        float *o = out + (size_t)q * n;
        memset(o, 0, n * sizeof *o);
        for (uint32_t s = 0; s < ns; s++)
            for (uint32_t i = 0; i < n; i++) o[i] += p[s] / sum * normed[(size_t)s * n + i];
    }
}
