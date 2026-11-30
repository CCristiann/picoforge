/* ink2_dspark_open on the tiny drafter (make_tiny.py + convert_dspark.py), and what it refuses.
 * Usage: test_ink2_dspark_open TINY.gguf TINY_DSPARK.gguf */
#include "ink2_dspark.h"
#include "loop_schedule.h"
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static void refused(const char *path, const Ink2Config *t, size_t steps, const uint8_t *first, const char *word) {
    Ink2Dspark d;
    char err[256] = "";
    if (!ink2_dspark_open(path, t, steps, first, &d, err, sizeof err)) {
        fprintf(stderr, "FAIL: accepted, expected an error about \"%s\"\n", word);
        ink2_dspark_close(&d);
        failures++;
    } else if (!strstr(err, word)) { fprintf(stderr, "FAIL: \"%s\" does not say \"%s\"\n", err, word); failures++; }
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s TINY.gguf TINY_DSPARK.gguf\n", argv[0]); return 2; }
    Gguf g;
    Ink2Config t;
    char err[256] = "";
    gguf_open(argv[1], &g);
    CHECK(!ink2_config_read(&g, &t, err, sizeof err));
    gguf_close(&g);
    LoopStep steps[64];
    uint8_t first[64] = {0};
    size_t n = loop_schedule(t.layers, t.loop_start, t.loop_end, t.loop_passes, steps, 64);
    CHECK(n == 12);
    for (size_t i = 0; i < n; i++) first[i] = steps[i].first_of_pass != 0;
    CHECK(first[6] && !first[8]);                      /* 6 starts the second pass */

    Ink2Dspark d;
    int rc = ink2_dspark_open(argv[2], &t, n, first, &d, err, sizeof err);
    if (rc) { fprintf(stderr, "FAIL: %s\n", err); return 1; }
    const Ink2DsparkConfig c = d.c;
    CHECK(c.layers == 3 && c.hidden == 64 && c.heads == 4 && c.kv_heads == 2 && c.head_dim == 16 && c.ffn == 128);
    CHECK(c.window == 8 && c.block == 8 && c.rank == 16 && c.vocab == 320);
    CHECK(c.local[0] && !c.local[1] && c.local[2]);
    CHECK(c.visits[0] == 1 && c.visits[1] == 4 && c.visits[2] == 8 && c.visits[3] == 12);
    CHECK(c.rope_base > 9999.0f && c.rope_base < 10001.0f && c.eps > 0 && c.eps < 2e-6f);
    ink2_dspark_close(&d);

    refused(argv[1], &t, n, first, "architecture");    /* the model is not a drafter */
    Ink2Config other = t;
    other.hidden = 128;
    refused(argv[2], &other, n, first, "made for a model");
    other = t;
    other.vocab = 400;
    refused(argv[2], &other, n, first, "made for a model");
    refused(argv[2], &t, n - 1, first, "visit 12");    /* a schedule that is too short */
    first[8] = 1;
    refused(argv[2], &t, n, first, "visit 8");         /* that input is the start of a pass */
    if (failures) return 1;
    printf("test_ink2_dspark_open: ok\n");
    return 0;
}
