/* m5_spec: the multi-row decode step against plain decoding (principle 2: speculative paths emit
 * exactly the tokens of greedy decoding).
 *   build/m5_spec GGUF KERNELS ids [new_tokens]
 * Decodes new_tokens greedily one by one, keeping every step's logits. Then decodes the same tokens
 * again in steps of 2-4 rows that keep 1..T rows: the rows past the kept ones carry wrong tokens (a
 * rejected draft), and m5_gpu_keep must drop them. Every kept row's logits must equal the one-by-one
 * logits bit for bit, including the rows after each rollback. */
#include "m5_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: m5_spec GGUF KERNELS ids [new]\n"); return 2; }
    const uint32_t N = argc > 4 ? (uint32_t)atoi(argv[4]) : 40;
    M5Model m;
    char err[512];
    if (m5_model_open(argv[1], &m, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    int32_t ids[4096];
    uint32_t n = 0;
    for (char *p = argv[3]; *p && n < 4096; n++) {
        ids[n] = (int32_t)strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    const size_t V = m.c.vocab;
    M5Gpu *g;
    if (m5_gpu_open(&g, &m, argv[2], n + N + 64, 0, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    float *ref = malloc((N + 1) * V * sizeof(float)), *rows = malloc(M5_GPU_ROWS * V * sizeof(float));
    int32_t *seq = malloc((N + 1) * sizeof(int32_t)), greedy[M5_GPU_ROWS];
    /* seq[0] follows the prompt; ref[i] = the logits of decoding seq[i] (they pick seq[i+1]) */
    if (m5_gpu_prefill(g, ids, n, NULL, &seq[0], err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    for (uint32_t i = 0; i < N; i++)
        if (m5_gpu_token(g, seq[i], ref + i * V, NULL, &seq[i + 1], err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    m5_gpu_reset(g);
    int32_t first;
    if (m5_gpu_prefill(g, ids, n, NULL, &first, err, sizeof err) || first != seq[0]) {
        fprintf(stderr, "prefill differs on the second run\n");
        return 1;
    }
    uint32_t bad = 0, steps = 0, i = 0, count[M5_GPU_ROWS + 1] = {0};
    double gpu[M5_GPU_ROWS + 1] = {0};
    for (uint32_t s = 0; i < N; s++) {
        uint32_t T = 2 + s % 3, keep = 1 + (s * 7) % T;   /* T 2,3,4; keep cycles through 1..T */
        if (T > N - i) T = N - i;
        if (keep > T) keep = T;
        int32_t in[M5_GPU_ROWS];
        for (uint32_t t = 0; t < T; t++) in[t] = t < keep ? seq[i + t] : (seq[i + t] + 1000 + (int32_t)t) % (int32_t)V;
        if (m5_gpu_tokens(g, in, T, rows, greedy, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        gpu[T] += m5_gpu_last_seconds(g);
        count[T]++;
        for (uint32_t t = 0; t < keep; t++) {
            if (memcmp(rows + t * V, ref + (i + t) * V, V * sizeof(float)) || greedy[t] != seq[i + t + 1]) {
                float worst = 0;
                for (size_t v = 0; v < V; v++) {
                    const float d = rows[t * V + v] - ref[(i + t) * V + v];
                    if (d > worst || -d > worst) worst = d > 0 ? d : -d;
                }
                fprintf(stderr, "step %u (T %u keep %u) row %u at token %u: max |diff| %g, greedy %d vs %d\n",
                        s, T, keep, t, i + t, worst, greedy[t], seq[i + t + 1]);
                bad++;
            }
        }
        m5_gpu_keep(g, keep);
        if (m5_gpu_pos(g) != n + i + keep) { fprintf(stderr, "position %u after keep, expected %u\n", m5_gpu_pos(g), n + i + keep); return 1; }
        i += keep;
        steps++;
    }
    printf("%u tokens in %u multi-row steps: %s\n", N, steps, bad ? "MISMATCH" : "every kept row bit-identical");
    for (uint32_t t = 1; t <= M5_GPU_ROWS; t++)
        if (count[t]) printf("rows %u: %.1f ms GPU per step (%u steps)\n", t, 1e3 * gpu[t] / count[t], count[t]);
    /* timing on warm experts: the reference tokens again, each step keeping one row; median of 9 */
    for (uint32_t T = 1; T <= M5_GPU_ROWS && N >= 12 + T; T++) {
        double ms[9];
        for (uint32_t r = 0; r < 9; r++) {
            if (m5_gpu_tokens(g, seq + r, T, NULL, greedy, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
            ms[r] = 1e3 * m5_gpu_last_seconds(g);
            m5_gpu_keep(g, 1);
        }
        for (int a = 0; a < 9; a++) for (int b = a + 1; b < 9; b++) if (ms[b] < ms[a]) { double x = ms[a]; ms[a] = ms[b]; ms[b] = x; }
        printf("warm rows %u: %.1f ms GPU (min %.1f, max %.1f)\n", T, ms[4], ms[0], ms[8]);
    }
    m5_gpu_close(g);
    m5_model_close(&m);
    return bad ? 1 : 0;
}
