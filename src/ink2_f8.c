/* ink2_f8.c — see ink2_f8.h. Integer arithmetic on the BF16 bits only, so that the Python twin
 * (tools/ink2/fp_formats.py, f8_round) gives the same bits. */
#include "ink2_f8.h"
#include <dispatch/dispatch.h>
#include <stdatomic.h>

enum { BLOCKS_PER_JOB = 4096, LEAST_TOP = 16 };

/* x / 2^shift to the nearest integer, ties to even. */
static uint32_t half_even(uint32_t x, uint32_t shift) {
    uint32_t q = x >> shift, rest = x & ((1u << shift) - 1), half = 1u << (shift - 1);
    return q + (rest > half || (rest == half && (q & 1)));
}

/* A weight is M 2^(e - 134) with M = 128..255 its 8 significant bits. */
static uint8_t code_of(uint16_t u, uint32_t top) {
    uint32_t sign = (uint32_t)(u >> 15) << 7, e = (u >> 7) & 255u, M = 128u | (u & 127u), d = top - e;
    if (!e) return (uint8_t)(sign | 3u << 5);                      /* zero (or a BF16 subnormal, far under the step) */
    if (d <= 2) {                                                  /* 6 significant bits of the 8 */
        uint32_t k = half_even(M, 2);
        if (k == 64) {                                             /* rounded up into the next binade */
            if (d) { d--; k = 32; }
            else k = 63;                                           /* none above the top one: the largest value */
        }
        return (uint8_t)(sign | d << 5 | (k - 32));
    }
    uint32_t k = d < 16 ? half_even(M, d) : 0;                     /* in steps of 2^(top - 134): M / 2^d */
    if (k == 32) return (uint8_t)(sign | 2u << 5);                 /* the smallest value of the last binade */
    return (uint8_t)(sign | 3u << 5 | k);
}

uint16_t ink2_f8_value(uint8_t top, uint8_t code) {
    uint32_t sign = (uint32_t)(code >> 7) << 15, d = (code >> 5) & 3u, m = code & 31u;
    if (d < 3) return (uint16_t)(sign | (top - d) << 7 | m << 2);
    if (!m) return (uint16_t)sign;
    uint32_t p = 31u - (uint32_t)__builtin_clz(m);                 /* m 2^(top - 134), with m = 2^p (1 + ...) */
    return (uint16_t)(sign | (top - 7 + p) << 7 | ((m << (7 - p)) & 127u));
}

static uint8_t round_block(const uint16_t *v, uint8_t *codes, uint16_t *out) {
    uint32_t top = 0;
    for (int i = 0; i < INK2_F8_BLOCK; i++) {
        uint32_t e = (v[i] >> 7) & 255u;
        if (e > top) top = e;
    }
    if (top < LEAST_TOP || top == 255) {
        if (out && out != v) for (int i = 0; i < INK2_F8_BLOCK; i++) out[i] = v[i];
        return 0;
    }
    for (int i = 0; i < INK2_F8_BLOCK; i++) {
        codes[i] = code_of(v[i], top);
        if (out) out[i] = ink2_f8_value((uint8_t)top, codes[i]);
    }
    return (uint8_t)top;
}

typedef struct { const uint16_t *in; size_t blocks; uint8_t *head, *codes; uint16_t *out; _Atomic size_t stay; } Job;

static void round_part(void *ctx, size_t part) {
    Job *j = ctx;
    size_t b = part * BLOCKS_PER_JOB, end = b + BLOCKS_PER_JOB, stay = 0;
    if (end > j->blocks) end = j->blocks;
    for (; b < end; b++) {
        size_t at = b * INK2_F8_BLOCK;
        j->head[b] = round_block(j->in + at, j->codes + at, j->out ? j->out + at : NULL);
        stay += !j->head[b];
    }
    atomic_fetch_add_explicit(&j->stay, stay, memory_order_relaxed);
}

size_t ink2_f8_round(const uint16_t *in, size_t blocks, uint8_t *head, uint8_t *codes, uint16_t *out) {
    Job j = {in, blocks, head, codes, out, 0};
    dispatch_apply_f((blocks + BLOCKS_PER_JOB - 1) / BLOCKS_PER_JOB,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, round_part);
    return atomic_load(&j.stay);
}
