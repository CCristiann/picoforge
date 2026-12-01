/* Test driver for the DSpark drafter on Metal.
 *   ink2_dspark_run MODEL.gguf DSPARK.gguf IDS.txt OUT.bin ink2.metallib COUNT BLOCK:P[:SKIP] ...
 * For each entry, from an empty cache: the first P tokens of the sequence in prefill blocks of BLOCK
 * (0: one token at a time; -1: groups of 4 of which the last one is wrong and taken back; -2: 5
 * tokens one at a time, then all the others in one block), then COUNT
 * drafts after token P. The drafter does not see the first SKIP tokens (as after a loaded state).
 * An entry seq:P writes the drafts after every token from P to the last but one: the first P in
 * prefill blocks, the others one at a time. DSPARK_TIMES also prints GPU times. OUT.bin: for each entry int32 drafts[COUNT], float32 probs[COUNT]. */
#include "ink2_dspark_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { Ink2DsparkGpu *s; int failed; } Progress;
static void progress(void *ctx, size_t done, size_t total) {
    Progress *p = ctx;
    (void)done; (void)total;
    if (ink2_dspark_gpu_context(p->s)) p->failed = 1;
}

static int feed(Ink2Gpu *g, Ink2DsparkGpu *s, const int32_t *ids, int count, int block, int skip, float *rows) {
    if (skip && ink2_gpu_forward(g, ids, (size_t)skip, rows, NULL, NULL, NULL)) return -1;
    for (int t = skip; t < count;) {
        int n = block > 0 ? block : block == -1 ? 4 : block == -2 && t - skip >= 5 ? count - t : 1;
        Progress p = {s, 0};
        if (block != -1 || count - t < 4) {               /* a prefill block, or one token */
            if (n > count - t) n = count - t;
            if (block == -1) n = 1;
            if (ink2_gpu_forward(g, ids + t, (size_t)n, rows, NULL, progress, &p) || p.failed) return -1;
        } else {
            int32_t group[4] = {ids[t], ids[t + 1], ids[t + 2], (ids[t + 3] + 1) % 250};
            if (ink2_gpu_rows(g, group, 4, rows, NULL) || ink2_gpu_keep(g, 3) || ink2_dspark_gpu_context(s)) return -1;
            n = 3;
        }
        t += n;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "usage: %s MODEL DSPARK IDS OUT METALLIB COUNT BLOCK:P ...\n", argv[0]); return 2; }
    int32_t ids[65536], n = 0;
    FILE *f = fopen(argv[3], "r"), *out = fopen(argv[4], "wb");
    if (!f || !out) return 2;
    while (n < 65536 && fscanf(f, "%d", &ids[n]) == 1) n++;
    fclose(f);
    uint32_t count = (uint32_t)atoi(argv[6]);
    Ink2Model m;
    Ink2Dspark d;
    char err[256];
    if (ink2_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    uint8_t *first = calloc(m.n_steps + 1, 1);
    for (size_t i = 0; first && i < m.n_steps; i++) first[i] = m.steps[i].first_of_pass != 0;
    if (!first || ink2_dspark_open(argv[2], &m.c, m.n_steps, first, &d, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    Ink2Gpu *g;
    Ink2DsparkGpu *s;
    if (ink2_gpu_open(&g, &m, argv[5], (uint32_t)n, err, sizeof err) ||
        ink2_dspark_gpu_open(&s, g, &d, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    float *rows = malloc((size_t)INK2_ROWS * m.c.vocab_unpadded * sizeof *rows);
    int32_t drafts[INK2_DSPARK_BLOCK];
    float probs[INK2_DSPARK_BLOCK];
    if (!rows || !ink2_dspark_gpu_draft(s, ids[0], count, drafts, probs)) {
        fprintf(stderr, "drafted from an empty context\n");
        return 1;
    }
    for (int i = 7; i < argc; i++) {
        int block, p, skip = 0;
        if (sscanf(argv[i], "seq:%d", &p) == 1) {
            if (p < 1 || p >= n - 1) return 2;
            ink2_gpu_reset(g);
            ink2_dspark_gpu_reset(s);
            if (feed(g, s, ids, p, 1 << 20, 0, rows)) { fprintf(stderr, "prefill failed\n"); return 1; }
            double draft_ms = 0, context_ms = 0;
            for (int q = p; q < n - 1; q++) {
                if (ink2_dspark_gpu_draft(s, ids[q], count, drafts, probs)) { fprintf(stderr, "draft at %d failed\n", q); return 1; }
                draft_ms += ink2_dspark_gpu_ms(s);
                fwrite(drafts, sizeof *drafts, count, out);
                fwrite(probs, sizeof *probs, count, out);
                if (ink2_gpu_token(g, ids[q], NULL, NULL) || ink2_dspark_gpu_context(s)) { fprintf(stderr, "token %d failed\n", q); return 1; }
                context_ms += ink2_dspark_gpu_ms(s);
            }
            if (getenv("DSPARK_TIMES"))
                fprintf(stderr, "seq: %d positions from %d, %u drafts: GPU %.2f ms per draft call, %.2f ms per context token\n",
                        n - 1 - p, p, count, draft_ms / (n - 1 - p), context_ms / (n - 1 - p));
            continue;
        }
        if (sscanf(argv[i], "%d:%d:%d", &block, &p, &skip) < 2 || p < 1 || p >= n || skip < 0 || skip >= p) return 2;
        ink2_gpu_reset(g);
        ink2_dspark_gpu_reset(s);
        if (feed(g, s, ids, p, block, skip, rows) || ink2_dspark_gpu_draft(s, ids[p], count, drafts, probs)) {
            fprintf(stderr, "%s failed\n", argv[i]);
            return 1;
        }
        if (getenv("DSPARK_TIMES")) {
            double best = 1e9;
            for (int k = 0; k < 10; k++) {
                if (ink2_dspark_gpu_draft(s, ids[p], count, drafts, probs)) return 1;
                if (ink2_dspark_gpu_ms(s) < best) best = ink2_dspark_gpu_ms(s);
            }
            fprintf(stderr, "%s: %u drafts, GPU %.2f ms (best of 10)\n", argv[i], count, best);
        }
        fwrite(drafts, sizeof *drafts, count, out);
        fwrite(probs, sizeof *probs, count, out);
    }
    fclose(out);
    ink2_dspark_gpu_close(s);
    ink2_gpu_close(g);
    ink2_dspark_close(&d);
    ink2_model_close(&m);
    free(first); free(rows);
    return 0;
}
