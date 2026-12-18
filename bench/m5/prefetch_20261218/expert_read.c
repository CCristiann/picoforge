/* Latency of reading one Nano expert (w1 and w2 slices) cold, as m5_pool does, split in K parts per matrix. */
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
typedef struct { int fd; uint8_t *dst; uint64_t src[2]; size_t bytes; unsigned k; } Job;
static void part(void *ctx, size_t i) {
    Job *j = ctx; const size_t m = i % 2, p = i / 2, chunk = (j->bytes + j->k - 1) / j->k;
    const size_t off = p * chunk, n = off + chunk > j->bytes ? j->bytes - off : chunk;
    for (size_t done = 0; done < n;) {
        ssize_t got = pread(j->fd, j->dst + m * j->bytes + off + done, n - done, (off_t)(j->src[m] + off + done));
        if (got <= 0) { perror("pread"); exit(1); }
        done += (size_t)got;
    }
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
int main(int argc, char **argv) {
    /* argv: file, w1 offset of layer 0, w2 offset of layer 0, layer stride (bytes between layers' tensors: approx), slice bytes */
    int fd = open(argv[1], O_RDONLY); fcntl(fd, F_NOCACHE, 1);
    const uint64_t base1 = strtoull(argv[2], 0, 10), base2 = strtoull(argv[3], 0, 10);
    const size_t bytes = strtoull(argv[4], 0, 10); const unsigned experts = 512, reps = 120;
    uint8_t *dst = malloc(2 * bytes);
    unsigned ks[] = {1, 4, 8, 16};
    srand(11);
    for (unsigned ki = 0; ki < 4; ki++) {
        double t[reps];
        for (unsigned r = 0; r < reps; r++) {
            const unsigned e = (unsigned)rand() % experts;
            Job j = {fd, dst, {base1 + (uint64_t)e * bytes, base2 + (uint64_t)e * bytes}, bytes, ks[ki]};
            const double t0 = now();
            dispatch_apply_f(2 * ks[ki], dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &j, part);
            t[r] = now() - t0;
        }
        qsort(t, reps, sizeof *t, cmp);
        printf("%2u parts per matrix: median %.3f ms, p10 %.3f, p90 %.3f\n", ks[ki], 1e3 * t[reps / 2], 1e3 * t[reps / 10], 1e3 * t[reps * 9 / 10]);
    }
    return 0;
}
