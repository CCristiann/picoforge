/* Ink2Config from the tiny fixture GGUF (tools/ink2/make_tiny.py + convert.py), and the checks
 * that refuse shapes the engine cannot run. Usage: test_ink2_config TINY.gguf */
#include "ink2_config.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static void expect_refused(const Ink2Config *good, void (*mutate)(Ink2Config *), const char *what) {
    Ink2Config c = *good;
    char err[256] = "";
    mutate(&c);
    if (ink2_config_validate(&c, err, sizeof err) == 0) { fprintf(stderr, "FAIL: %s accepted\n", what); failures++; }
    else if (!err[0]) { fprintf(stderr, "FAIL: %s refused without a message\n", what); failures++; }
}
static void loop_unaligned(Ink2Config *c) { c->loop_start = 3; }
static void loop_zero_passes(Ink2Config *c) { c->loop_passes = 0; }
static void loop_past_end(Ink2Config *c) { c->loop_end = c->layers + c->block; }
static void loop_at_zero(Ink2Config *c) { c->loop_start = 0; }
static void heads_uneven(Ink2Config *c) { c->kv_heads = 3; }
static void topk_too_big(Ink2Config *c) { c->top_k = c->experts + 1; }
static void bad_format(Ink2Config *c) { c->expert_format[1] = 12; }

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s TINY.gguf\n", argv[0]); return 2; }
    Gguf g;
    gguf_open(argv[1], &g);
    Ink2Config c;
    char err[256] = "";
    int rc = ink2_config_read(&g, &c, err, sizeof err);
    if (rc) fprintf(stderr, "%s\n", err);
    CHECK(rc == 0);
    CHECK(c.layers == 8 && c.hidden == 64 && c.vocab == 320 && c.vocab_unpadded == 300);
    CHECK(c.heads == 4 && c.kv_heads == 2 && c.head_dim == 16 && c.window == 8);
    CHECK(c.rel_dim == 4 && c.rel_extent == 8 && c.conv_taps == 4 && c.block == 2);
    CHECK(c.experts == 8 && c.top_k == 2 && c.ffn == 64);
    CHECK(c.loop_start == 2 && c.loop_end == 6 && c.loop_passes == 2 && c.loop_rank == 8);
    CHECK(fabsf(c.route_scale - 8.0f) == 0 && fabsf(c.logit_softcap - 30.0f) == 0 && fabsf(c.eps - 1e-6f) == 0);
    for (uint32_t i = 0; i < c.layers; i++) {
        CHECK(c.full[i] == (i == 5));
        CHECK(c.expert_format[i] == (i >= 6 ? INK2_MXFP8 : INK2_NVFP4));
    }
    expect_refused(&c, loop_unaligned, "loop start not on a block boundary");
    expect_refused(&c, loop_zero_passes, "zero passes");
    expect_refused(&c, loop_past_end, "loop past the last layer");
    expect_refused(&c, loop_at_zero, "loop starting at layer 0");
    expect_refused(&c, heads_uneven, "query heads not a multiple of kv heads");
    expect_refused(&c, topk_too_big, "top-k above the expert count");
    expect_refused(&c, bad_format, "unknown expert format");
    gguf_close(&g);
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    printf("test_ink2_config: ok\n");
    return 0;
}
