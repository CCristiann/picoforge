/* m5_cpu: run token ids through the Mistral 5 Nano C CPU forward (link 2 of the reference chain).
 *   build/m5_cpu GGUF 1,1784,3074 OUT_DIR
 * Writes logits.f32 (the last position's logits), routes.i32 (the experts of every position and MoE
 * block, [positions, blocks, used]) and trace.f32 (the streams after every block, last position). */
#include "m5_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void save(const char *dir, const char *name, const void *p, size_t bytes) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, bytes, f) != bytes) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: m5_cpu GGUF ids OUT_DIR\n"); return 2; }
    M5Model m;
    char err[256];
    if (m5_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    int32_t ids[4096];
    uint32_t n = 0;
    for (char *p = argv[2]; *p && n < 4096; n++) {
        ids[n] = (int32_t)strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    M5State st;
    if (m5_state_init(&st, &m, n)) { fprintf(stderr, "state\n"); return 1; }
    const M5Config *c = &m.c;
    float *logits = malloc((size_t)c->vocab * sizeof(float));
    float *trace = malloc((size_t)c->blocks * c->streams * c->hidden * sizeof(float));
    int32_t *routes = malloc((size_t)n * c->blocks * c->used * sizeof(int32_t));
    for (uint32_t t = 0; t < n; t++) {
        m5_cpu_token(&m, &st, ids[t], t + 1 == n ? logits : NULL, t + 1 == n ? trace : NULL,
                     routes + (size_t)t * c->blocks * c->used);
        fprintf(stderr, "token %u/%u\n", t + 1, n);
    }
    uint32_t best[5] = {0};
    for (uint32_t j = 0; j < 5; j++)
        for (uint32_t v = 0; v < c->vocab; v++) {
            int taken = 0;
            for (uint32_t i = 0; i < j; i++) taken |= best[i] == v;
            if (!taken && (best[j] == 0 && j > 0 ? 1 : logits[v] > logits[best[j]])) best[j] = v;
        }
    printf("top-5:");
    for (uint32_t j = 0; j < 5; j++) printf(" %u (%.4f)", best[j], logits[best[j]]);
    printf("\n");
    save(argv[3], "logits.f32", logits, (size_t)c->vocab * sizeof(float));
    save(argv[3], "trace.f32", trace, (size_t)c->blocks * c->streams * c->hidden * sizeof(float));
    save(argv[3], "routes.i32", routes, (size_t)n * c->blocks * c->used * sizeof(int32_t));
    m5_state_free(&st);
    m5_model_close(&m);
    return 0;
}
