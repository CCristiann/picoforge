/* ink2_pack.c — see ink2_pack.h. */
#include "ink2_pack.h"
#include <dispatch/dispatch.h>
#include <stdatomic.h>

enum { BLOCK = 32, GROUP = 8, GROUP_WORDS = 3, MAX_OFFSET = 15, ROWS_PER_JOB = 64 };

bool ink2_pack_fits(const Ink2Mat *w) {
    return w->data && w->type == 30 && w->cols && w->cols % 256 == 0 && (size_t)w->rows * w->cols >= 1u << 16;
}
size_t ink2_pack_head_bytes(const Ink2Mat *w) { return (size_t)w->rows * (w->cols / BLOCK); }
size_t ink2_pack_data_bytes(const Ink2Mat *w) {
    return (size_t)w->rows * (w->cols / GROUP) * GROUP_WORDS * sizeof(uint32_t);
}

/* One block: its exponent byte, or 0 if it stays in BF16 (its words are then not written or read). */
static uint8_t pack_block(const uint16_t *v, uint32_t *data) {
    uint32_t top = 0, low = 255;
    for (int i = 0; i < BLOCK; i++) {
        uint32_t e = (v[i] >> 7) & 255u;
        if (e > top) top = e;
        if (e < low) low = e;
    }
    if (!low || top - low > MAX_OFFSET) return 0;       /* low 0: a zero or a subnormal */
    for (int g = 0; g < BLOCK / GROUP; g++, v += GROUP, data += GROUP_WORDS) {
        data[0] = data[1] = data[2] = 0;
        for (int i = 0; i < GROUP; i++) {
            uint32_t u = v[i];
            data[i / 4] |= (((u >> 8) & 0x80u) | (u & 0x7Fu)) << (8 * (i % 4));
            data[2] |= (top - ((u >> 7) & 255u)) << (4 * i);
        }
    }
    return (uint8_t)top;
}

typedef struct { const Ink2Mat *w; uint8_t *head; uint32_t *data; _Atomic size_t raw; } Job;

static void pack_rows(void *ctx, size_t part) {
    Job *j = ctx;
    size_t cols = j->w->cols, row = part * ROWS_PER_JOB, end = row + ROWS_PER_JOB, raw = 0;
    if (end > j->w->rows) end = j->w->rows;
    for (; row < end; row++) {
        const uint16_t *v = (const uint16_t *)j->w->data + row * cols;
        uint8_t *head = j->head + row * (cols / BLOCK);
        uint32_t *data = j->data + row * (cols / GROUP) * GROUP_WORDS;
        for (size_t b = 0; b < cols / BLOCK; b++) {
            head[b] = pack_block(v + b * BLOCK, data + b * (BLOCK / GROUP) * GROUP_WORDS);
            raw += !head[b];
        }
    }
    atomic_fetch_add_explicit(&j->raw, raw, memory_order_relaxed);
}

size_t ink2_pack(const Ink2Mat *w, uint8_t *head, uint32_t *data) {
    Job j = {w, head, data, 0};
    dispatch_apply_f((w->rows + ROWS_PER_JOB - 1) / ROWS_PER_JOB,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, pack_rows);
    return atomic_load(&j.raw);
}
