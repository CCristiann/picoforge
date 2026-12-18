/* m5_gpu: run token ids through the Mistral 5 Nano Metal forward, then optionally generate.
 *   build/m5_gpu GGUF KERNELS ids OUT_DIR [new_tokens [pool_slots]]
 * Writes logits.f32 and trace.f32 of the last prompt position (compared with m5_cpu by
 * tools/m5/check.py), and prints the greedy continuation with the GPU time per token. */
#include "m5_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void save(const char *dir, const char *name, const void *p, size_t bytes) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, bytes, f) != bytes) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fclose(f);
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: m5_gpu GGUF KERNELS ids OUT_DIR [new [slots]]\n"); return 2; }
    const uint32_t new_tokens = argc > 5 ? (uint32_t)atoi(argv[5]) : 0, slots = argc > 6 ? (uint32_t)atoi(argv[6]) : 0;
    M5Model m;
    char err[512];
    if (m5_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    size_t cap = 1;
    for (const char *p = argv[3]; *p; p++) cap += *p == ',';
    int32_t *ids = malloc(cap * sizeof *ids);
    uint32_t n = 0;
    for (char *p = argv[3]; *p && n < cap; n++) {
        ids[n] = (int32_t)strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    const M5Config *c = &m.c;
    M5Gpu *g;
    double t0 = now();
    if (m5_gpu_open(&g, &m, argv[2], n + new_tokens + 16, slots, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    fprintf(stderr, "open %.2f s\n", now() - t0);
    float *logits = malloc((size_t)c->vocab * sizeof(float));
    float *trace = malloc((size_t)c->blocks * c->streams * c->hidden * sizeof(float));
    int32_t next = 0;
    t0 = now();
    if (getenv("M5_TOKEN_BY_TOKEN")) {                /* the decode kernels, with the per-block trace */
        for (uint32_t t = 0; t < n; t++) {
            const int last = t + 1 == n;
            if (m5_gpu_token(g, ids[t], last ? logits : NULL, last ? trace : NULL, &next, err, sizeof err)) {
                fprintf(stderr, "%s\n", err); return 1;
            }
        }
    } else if (m5_gpu_prefill(g, ids, n, logits, &next, err, sizeof err)) {
        fprintf(stderr, "%s\n", err); return 1;
    }
    const double pre = now() - t0;
    M5PoolStats ps0 = m5_gpu_pool_stats(g);
    fprintf(stderr, "prompt %u tokens %.2f s (%.1f tok/s): GPU %.2f s, pool misses %llu, %.2f s in reads\n", n, pre, n / pre,
            m5_gpu_last_seconds(g), (unsigned long long)ps0.misses, 1e-9 * (double)ps0.acquire_ns);
    save(argv[4], "logits.f32", logits, (size_t)c->vocab * sizeof(float));
    save(argv[4], "trace.f32", trace, (size_t)c->blocks * c->streams * c->hidden * sizeof(float));
    printf("greedy:");
    double gpu = 0;
    t0 = now();
    for (uint32_t i = 0; i < new_tokens; i++) {
        printf(" %d", next);
        fflush(stdout);
        if (m5_gpu_token(g, next, NULL, NULL, &next, err, sizeof err)) { fprintf(stderr, "\n%s\n", err); return 1; }
        gpu += m5_gpu_last_seconds(g);
    }
    const double wall = now() - t0;
    M5PoolStats ps = m5_gpu_pool_stats(g);
    printf("\n");
    if (new_tokens)
        fprintf(stderr, "decode %u tokens: %.2f tok/s wall, %.1f ms GPU/token; pool hits %llu misses %llu, %.2f s in reads\n",
                new_tokens, new_tokens / wall, 1e3 * gpu / new_tokens, (unsigned long long)ps.hits,
                (unsigned long long)ps.misses, 1e-9 * (double)ps.acquire_ns);
    m5_gpu_close(g);
    m5_model_close(&m);
    return 0;
}
