/* Test driver for the Inkling 2 forward: decodes a token sequence one token at a time, on the CPU
 * or, given a metallib, on Metal.
 *   ink2_forward MODEL.gguf IDS.txt OUT.bin KEEP [ink2.metallib [block | rows:N,N,... | draft:N:K,...]]
 * block: the whole sequence through ink2_gpu_forward (prefill blocks); only the last position's
 * argmax and logits are written (KEEP 1, the other argmax entries -1).
 * INK2_RESTART=N (token mode on Metal): after N tokens the state is saved, the engine reopened (with
 * blocks of INK2_RESTART_CHUNK tokens, so rings of another size), its caches dirtied, and the state
 * loaded; a truncated file must be refused. The decode then goes on.
 * rows: ink2_gpu_rows on groups of N, N, ... tokens, the list repeated (0: prefill the next 32
 * tokens with ink2_gpu_forward instead, which gives only the last one's logits).
 * draft: groups of N tokens through ink2_gpu_rows of which the first K are the sequence's and the
 * others wrong, then ink2_gpu_keep(K), the list repeated (0:1 is one plain token). The last token
 * is a plain one, so its trace is that of a whole decode.
 * IDS.txt: whitespace-separated token ids. OUT.bin (float32 / int32, little-endian):
 *   int32 T, V, STEPS, H, KEEP; int32 argmax[T]; float logits[KEEP][V] (last KEEP positions);
 *   float trace[STEPS][H] (hidden after every layer application, last position).
 * INK2_VISITS=a,b,c,d (Metal): the engine keeps these states (ink2_gpu_keep_visits), and those of
 * every token of the sequence are written to OUT.bin.visits, float32 [T][4][H].
 */
#include "ink2_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int restart(Ink2Gpu **gpu, const Ink2Model *m, const char *metallib, uint32_t n_ctx, const int32_t *ids, uint32_t at) {
    char err[256];
    FILE *whole = tmpfile(), *cut = tmpfile();
    if (!whole || !cut || ink2_gpu_state_write(*gpu, whole) || ink2_gpu_state_write(*gpu, cut)) return -1;
    fflush(cut);
    if (ftruncate(fileno(cut), ftell(cut) - 4)) return -1;
    rewind(whole); rewind(cut);
    ink2_gpu_close(*gpu);
    *gpu = NULL;
    const char *chunk = getenv("INK2_RESTART_CHUNK");
    if (chunk) setenv("PICOFORGE_INK2_CHUNK", chunk, 1);
    if (ink2_gpu_open(gpu, m, metallib, n_ctx, err, sizeof err)) return -1;
    for (uint32_t t = at; t-- > 0;) if (ink2_gpu_token(*gpu, ids[t], NULL, NULL)) return -1;   /* other rows everywhere */
    if (!ink2_gpu_state_read(*gpu, cut) || ink2_gpu_position(*gpu)) return -1;                 /* refused, and empty */
    if (ink2_gpu_state_read(*gpu, whole) || ink2_gpu_position(*gpu) != at) return -1;
    fclose(whole); fclose(cut);
    return 0;
}

static float *seen;                                /* INK2_VISITS: [T][4][H] */
static size_t seen_row;

/* the states of the last block's first `count` tokens, which start at position `from` */
static int see(const Ink2Gpu *gpu, int from, int count) {
    return !seen || !count ? 0 : ink2_gpu_visits(gpu, (uint32_t)count, seen + (size_t)from * seen_row);
}

typedef struct { Ink2Gpu *gpu; int from, done, failed; } Blocks;
static void see_block(void *ctx, size_t done, size_t total) {
    Blocks *b = ctx;
    (void)total;
    b->failed |= see(b->gpu, b->from + b->done, (int)done - b->done);
    b->done = (int)done;
}
/* ink2_gpu_forward, with the states of each of its blocks */
static int forward(Ink2Gpu *gpu, const int32_t *ids, int from, int count, float *logits, float *trace) {
    Blocks b = {gpu, from, 0, 0};
    return ink2_gpu_forward(gpu, ids, (size_t)count, logits, trace, see_block, &b) || b.failed ? -1 : 0;
}

static int32_t argmax_of(const float *row, uint32_t V) {
    uint32_t best = 0;
    for (uint32_t v = 1; v < V; v++) if (row[v] > row[best]) best = v;
    return (int32_t)best;
}

/* The whole sequence in groups; argmax of every position (-1: not computed), logits of the last `keep`. */
static int rows_mode(Ink2Gpu *gpu, const char *list, const int32_t *ids, int count, int keep, uint32_t V,
                     int32_t *argmax, float *logits, float *trace) {
    int sizes[16], n = 0;
    for (const char *p = list; n < 16 && *p; n++) {
        sizes[n] = atoi(p);
        p += strcspn(p, ",");
        if (*p == ',') p++;
    }
    float *rows = malloc((size_t)INK2_ROWS * V * sizeof *rows);
    if (!n || !rows) return -1;
    for (int t = 0, k = 0; t < count; k++) {
        int want = sizes[k % n], size = want ? want : 32;
        if (size > count - t) size = count - t;
        float *tr = t + size == count ? trace : NULL;
        if (want ? ink2_gpu_rows(gpu, ids + t, (uint32_t)size, rows, tr)
                 : forward(gpu, ids + t, t, size, rows, tr)) { free(rows); return -1; }
        if (want && see(gpu, t, size)) { free(rows); return -1; }
        for (int i = 0; i < size; i++) {
            int pos = t + i, slot = pos - (count - keep);
            const float *row = rows + (size_t)(want ? i : 0) * V;
            argmax[pos] = want || i == size - 1 ? argmax_of(row, V) : -1;
            if (slot >= 0 && argmax[pos] >= 0) memcpy(logits + (size_t)slot * V, row, V * sizeof *row);
        }
        t += size;
    }
    free(rows);
    return 0;
}

/* As rows_mode, with wrong tokens that ink2_gpu_keep takes back. */
static int draft_mode(Ink2Gpu *gpu, const char *list, const int32_t *ids, int count, int keep, uint32_t V,
                      int32_t *argmax, float *logits, float *trace) {
    int size[16], kept[16], n = 0;
    for (const char *p = list; n < 16 && *p; n++) {
        if (sscanf(p, "%d:%d", &size[n], &kept[n]) != 2) return -1;
        p += strcspn(p, ",");
        if (*p == ',') p++;
    }
    float *rows = malloc((size_t)INK2_ROWS * V * sizeof *rows);
    int32_t group[INK2_ROWS];
    if (!n || !rows) return -1;
    int rc = 0;
    for (int t = 0, k = 0; !rc && t < count; k++) {
        int last = t == count - 1, plain = last || !size[k % n], K = plain ? 1 : kept[k % n], N = plain ? 1 : size[k % n];
        if (K > count - 1 - t && !last) K = count - 1 - t;
        if (N > count - t) N = count - t;
        if (N < K || N > INK2_ROWS || k > 100 * count) { rc = -1; break; }
        for (int i = 0; i < N; i++) group[i] = i < K ? ids[t + i] : (ids[t + i] + 1 + i) % 250;   /* never the right one */
        rc = plain ? ink2_gpu_token(gpu, group[0], rows, last ? trace : NULL) : ink2_gpu_rows(gpu, group, (uint32_t)N, rows, NULL);
        if (!rc && !plain) rc = ink2_gpu_keep(gpu, (uint32_t)K);
        if (!rc && seen && N > K && !plain && !ink2_gpu_visits(gpu, (uint32_t)K + 1, seen)) rc = -1;   /* gone with its token */
        if (!rc) rc = see(gpu, t, K);
        if (!rc && !plain && ink2_gpu_keep(gpu, 0) != -1) rc = -1;       /* only once */
        if (!rc && ink2_gpu_position(gpu) != (uint32_t)(t + K)) rc = -1;
        for (int i = 0; !rc && i < K; i++) {
            int slot = t + i - (count - keep);
            argmax[t + i] = argmax_of(rows + (size_t)i * V, V);
            if (slot >= 0) memcpy(logits + (size_t)slot * V, rows + (size_t)i * V, V * sizeof *rows);
        }
        t += K;
    }
    free(rows);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 5 || argc > 7) { fprintf(stderr, "usage: %s MODEL.gguf IDS.txt OUT.bin KEEP [ink2.metallib]\n", argv[0]); return 2; }
    FILE *f = fopen(argv[2], "r");
    if (!f) return 2;
    int32_t ids[65536];
    int t_count = 0;
    while (t_count < 65536 && fscanf(f, "%d", &ids[t_count]) == 1) t_count++;
    fclose(f);
    int keep = atoi(argv[4]);
    if (keep < 1 || keep > t_count) keep = t_count;
    Ink2Model m;
    char err[256];
    if (ink2_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    Ink2State s;
    if (ink2_state_init(&s, &m, (uint32_t)t_count)) { fprintf(stderr, "state allocation failed\n"); return 1; }
    Ink2Gpu *gpu = NULL;
    if (argc >= 6 && ink2_gpu_open(&gpu, &m, argv[5], (uint32_t)t_count, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    uint32_t V = m.c.vocab_unpadded, H = m.c.hidden, steps = (uint32_t)m.n_steps;
    float *logits = malloc((size_t)keep * V * sizeof *logits), *trace = malloc((size_t)steps * H * sizeof *trace);
    int32_t *argmax = malloc((size_t)t_count * sizeof *argmax);
    const char *want = getenv("INK2_VISITS");
    uint32_t v[INK2_GPU_VISITS];
    int total = t_count;
    if (gpu && want) {
        seen_row = (size_t)INK2_GPU_VISITS * H;
        seen = malloc((size_t)t_count * seen_row * sizeof *seen);
        if (!seen || sscanf(want, "%u,%u,%u,%u", &v[0], &v[1], &v[2], &v[3]) != 4 || ink2_gpu_keep_visits(gpu, v)) {
            fprintf(stderr, "visits failed\n");
            return 1;
        }
    }
    if (argc == 7 && !strncmp(argv[6], "rows:", 5)) {
        if (rows_mode(gpu, argv[6] + 5, ids, t_count, keep, V, argmax, logits, trace)) { fprintf(stderr, "rows failed\n"); return 1; }
        t_count = -t_count;                            /* skip the token loop below */
    } else if (argc == 7 && !strncmp(argv[6], "draft:", 6)) {
        if (draft_mode(gpu, argv[6] + 6, ids, t_count, keep, V, argmax, logits, trace)) { fprintf(stderr, "drafts failed\n"); return 1; }
        t_count = -t_count;
    } else if (argc == 7) {                            /* block mode */
        keep = 1;
        for (int t = 0; t < t_count; t++) argmax[t] = -1;
        if (forward(gpu, ids, 0, t_count, logits, trace)) { fprintf(stderr, "forward failed\n"); return 1; }
        argmax[t_count - 1] = argmax_of(logits, V);
        t_count = -t_count;                            /* skip the token loop below */
    }
    int at = gpu && getenv("INK2_RESTART") ? atoi(getenv("INK2_RESTART")) : -1;
    for (int t = 0; t < t_count; t++) {
        if (t == at && restart(&gpu, &m, argv[5], (uint32_t)t_count, ids, (uint32_t)at)) { fprintf(stderr, "restart failed\n"); return 1; }
        int slot = t - (t_count - keep);
        float *row = slot >= 0 ? logits + (size_t)slot * V : logits;
        float *tr = t == t_count - 1 ? trace : NULL;
        int rc = gpu ? ink2_gpu_token(gpu, ids[t], row, tr) : ink2_cpu_token(&m, &s, ids[t], row, tr);
        if (gpu && !rc) rc = see(gpu, t, 1);
        if (rc) { fprintf(stderr, "token %d failed\n", t); return 1; }
        argmax[t] = argmax_of(row, V);
    }
    if (t_count < 0) t_count = -t_count;
    FILE *o = fopen(argv[3], "wb");
    int32_t head[5] = {t_count, (int32_t)V, (int32_t)steps, (int32_t)H, keep};
    fwrite(head, sizeof head, 1, o);
    fwrite(argmax, sizeof *argmax, (size_t)t_count, o);
    fwrite(logits, sizeof *logits, (size_t)keep * V, o);
    fwrite(trace, sizeof *trace, (size_t)steps * H, o);
    fclose(o);
    if (seen) {
        char name[4096];
        snprintf(name, sizeof name, "%s.visits", argv[3]);
        FILE *f2 = fopen(name, "wb");
        if (!f2 || fwrite(seen, seen_row * sizeof *seen, (size_t)total, f2) != (size_t)total || fclose(f2)) return 1;
        free(seen);
    }
    ink2_gpu_close(gpu);
    ink2_state_free(&s, &m);
    ink2_model_close(&m);
    free(logits); free(trace); free(argmax);
    return 0;
}
