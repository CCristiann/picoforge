/* Test driver for the Inkling 2 forward: decodes a token sequence one token at a time, on the CPU
 * or, given a metallib, on Metal.
 *   ink2_forward MODEL.gguf IDS.txt OUT.bin KEEP [ink2.metallib [block | rows:N,N,...]]
 * block: the whole sequence through ink2_gpu_forward (prefill blocks); only the last position's
 * argmax and logits are written (KEEP 1, the other argmax entries -1).
 * rows: ink2_gpu_rows on groups of N, N, ... tokens, the list repeated (0: prefill the next 32
 * tokens with ink2_gpu_forward instead, which gives only the last one's logits).
 * IDS.txt: whitespace-separated token ids. OUT.bin (float32 / int32, little-endian):
 *   int32 T, V, STEPS, H, KEEP; int32 argmax[T]; float logits[KEEP][V] (last KEEP positions);
 *   float trace[STEPS][H] (hidden after every layer application, last position). */
#include "ink2_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
                 : ink2_gpu_forward(gpu, ids + t, (size_t)size, rows, tr, NULL, NULL)) { free(rows); return -1; }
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
    if (argc == 7 && !strncmp(argv[6], "rows:", 5)) {
        if (rows_mode(gpu, argv[6] + 5, ids, t_count, keep, V, argmax, logits, trace)) { fprintf(stderr, "rows failed\n"); return 1; }
        t_count = -t_count;                            /* skip the token loop below */
    } else if (argc == 7) {                            /* block mode */
        keep = 1;
        for (int t = 0; t < t_count; t++) argmax[t] = -1;
        if (ink2_gpu_forward(gpu, ids, (size_t)t_count, logits, trace, NULL, NULL)) { fprintf(stderr, "forward failed\n"); return 1; }
        argmax[t_count - 1] = argmax_of(logits, V);
        t_count = -t_count;                            /* skip the token loop below */
    }
    for (int t = 0; t < t_count; t++) {
        int slot = t - (t_count - keep);
        float *row = slot >= 0 ? logits + (size_t)slot * V : logits;
        float *tr = t == t_count - 1 ? trace : NULL;
        int rc = gpu ? ink2_gpu_token(gpu, ids[t], row, tr) : ink2_cpu_token(&m, &s, ids[t], row, tr);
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
    ink2_gpu_close(gpu);
    ink2_state_free(&s, &m);
    ink2_model_close(&m);
    free(logits); free(trace); free(argmax);
    return 0;
}
