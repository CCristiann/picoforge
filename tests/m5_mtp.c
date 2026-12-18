/* m5_mtp: the MTP draft head on Metal against tools/oracle/m5_mtp.py (link 1 -> Metal; the layer is
 * built from kernels the trunk already checks against the C path).
 *   build/m5_mtp GGUF KERNELS ids OUT_DIR
 * With n ids: (1) prefill ids[0..n-2], draft with next = ids[n-1]: the pair (hidden n-2, token n-1)
 * after the prompt's pairs filled by the prefill; (2) prefill half the ids, then decode the rest one
 * step at a time with a draft after each (the decode path's pairs). Writes both drafts' logits
 * (draft_prefill.f32, draft_decode.f32): the oracle's MTP logits of pair n-2. */
#include "m5_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void save(const char *dir, const char *name, const float *p, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, sizeof(float), n, f) != n) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: m5_mtp GGUF KERNELS ids OUT_DIR\n"); return 2; }
    M5Model m;
    char err[512];
    if (m5_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    int32_t ids[4096], d;
    uint32_t n = 0;
    for (char *p = argv[3]; *p && n < 4096; n++) {
        ids[n] = (int32_t)strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    M5Gpu *g;
    if (m5_gpu_open(&g, &m, argv[2], n + 16, 0, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    float *logits = malloc(m.c.vocab * sizeof(float));
    int32_t next;
    if (m5_gpu_prefill(g, ids, n - 1, NULL, &next, err, sizeof err) ||
        m5_gpu_draft(g, &ids[n - 1], 1, 1, 0, &d, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    m5_gpu_draft_logits(g, logits);
    save(argv[4], "draft_prefill.f32", logits, m.c.vocab);
    printf("prefill path: draft %d\n", d);
    m5_gpu_reset(g);
    const uint32_t half = (n - 1) / 2;
    if (m5_gpu_prefill(g, ids, half, NULL, &next, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    for (uint32_t i = half; i < n - 1; i++)       /* the pair of position i-1 with token i, then step token i */
        if (m5_gpu_draft(g, &ids[i], 1, 1, 0, &d, err, sizeof err) || m5_gpu_token(g, ids[i], NULL, NULL, &next, err, sizeof err)) {
            fprintf(stderr, "%s\n", err); return 1;
        }
    if (m5_gpu_draft(g, &ids[n - 1], 1, 1, 0, &d, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    m5_gpu_draft_logits(g, logits);
    save(argv[4], "draft_decode.f32", logits, m.c.vocab);
    printf("decode path: draft %d\n", d);
    m5_gpu_close(g);
    m5_model_close(&m);
    return 0;
}
