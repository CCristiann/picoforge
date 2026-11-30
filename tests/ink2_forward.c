/* Test driver for the Inkling 2 forward: decodes a token sequence one token at a time, on the CPU
 * or, given a metallib, on Metal.
 *   ink2_forward MODEL.gguf IDS.txt OUT.bin KEEP [ink2.metallib [block]]
 * block: the whole sequence through ink2_gpu_forward (prefill blocks); only the last position's
 * argmax and logits are written (KEEP 1, the other argmax entries -1).
 * INK2_RESTART=N (token mode on Metal): after N tokens the state is saved, the engine reopened (with
 * blocks of INK2_RESTART_CHUNK tokens, so rings of another size), its caches dirtied, and the state
 * loaded; a truncated file must be refused. The decode then goes on.
 * IDS.txt: whitespace-separated token ids. OUT.bin (float32 / int32, little-endian):
 *   int32 T, V, STEPS, H, KEEP; int32 argmax[T]; float logits[KEEP][V] (last KEEP positions);
 *   float trace[STEPS][H] (hidden after every layer application, last position). */
#include "ink2_gpu.h"
#include <stdio.h>
#include <stdlib.h>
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
    if (argc == 7) {                                   /* block mode */
        keep = 1;
        for (int t = 0; t < t_count; t++) argmax[t] = -1;
        if (ink2_gpu_forward(gpu, ids, (size_t)t_count, logits, trace, NULL, NULL)) { fprintf(stderr, "forward failed\n"); return 1; }
        uint32_t best = 0;
        for (uint32_t v = 1; v < V; v++) if (logits[v] > logits[best]) best = v;
        argmax[t_count - 1] = (int32_t)best;
        t_count = -t_count;                            /* skip the token loop below */
    }
    int at = gpu && getenv("INK2_RESTART") ? atoi(getenv("INK2_RESTART")) : -1;
    for (int t = 0; t < t_count; t++) {
        if (t == at && restart(&gpu, &m, argv[5], (uint32_t)t_count, ids, (uint32_t)at)) { fprintf(stderr, "restart failed\n"); return 1; }
        int slot = t - (t_count - keep);
        float *row = slot >= 0 ? logits + (size_t)slot * V : logits;
        float *tr = t == t_count - 1 ? trace : NULL;
        int rc = gpu ? ink2_gpu_token(gpu, ids[t], row, tr) : ink2_cpu_token(&m, &s, ids[t], row, tr);
        if (rc) { fprintf(stderr, "token %d failed\n", t); return 1; }
        uint32_t best = 0;
        for (uint32_t v = 1; v < V; v++) if (row[v] > row[best]) best = v;
        argmax[t] = (int32_t)best;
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
