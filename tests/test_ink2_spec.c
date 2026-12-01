/* Speculative decoding gives the tokens and the logits of plain decoding, bit for bit.
 *   test_ink2_spec MODEL.gguf ink2.metallib [TOKENS]
 * Plain decoding first, greedy and sampled. Then the same through ink2_spec_step: with drafts from an
 * oracle that knows the plain tokens and makes some wrong, at every depth, and with MODEL.dspark.
 * Now and then the test settles: the engine must then hold exactly the tokens given, and go on from
 * them with a step of plain decoding. */
#include "ink2_spec.h"
#include "qwen4_sample.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROMPT = 40 };
static int failures, N = 120;
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

typedef struct { const int32_t *ids; int at, wrong_every, calls, vocab; float p; } Oracle;

/* The plain tokens after `anchor`, each wrong once every wrong_every drafts (0: never, 1: always). */
static int oracle(void *ctx, int32_t anchor, uint32_t count, int32_t *ids, float *probs) {
    Oracle *o = ctx;
    if (anchor != o->ids[o->at]) { fprintf(stderr, "FAIL: drafts asked after token %d, the sequence has %d\n", anchor, o->ids[o->at]); failures++; }
    uint32_t n = 0;
    for (; n < count && o->at + 1 + (int)n < N; n++) {
        ids[n] = o->ids[o->at + 1 + (int)n];
        if (o->wrong_every && ++o->calls % o->wrong_every == 0) ids[n] = (ids[n] + 1) % o->vocab;
        probs[n] = o->p;
    }
    return (int)n;
}

static void sampler(QW4Sampler *s, bool sampled) { qw4_sampler_init(s, sampled ? 1.5f : 0.0f, 64, 1.0f, 0.0f, 7); }

typedef struct { int32_t *ids; float *logits; } Plain;      /* ids[i] was sampled from logits row i */

/* Decodes N tokens through `s` (NULL: plain); with `want`, every token and row must be the same. */
static void decode(Ink2Spec *s, Ink2Gpu *g, const int32_t *prompt, uint32_t V, bool sampled, Oracle *o, const Plain *want,
                   Plain *out, const char *label) {
    float *row = malloc(V * sizeof *row);
    QW4Sampler smp;
    sampler(&smp, sampled);
    ink2_gpu_reset(g);
    ink2_spec_reset(s);
    if (!row || ink2_gpu_forward(g, prompt, PROMPT, row, NULL, s ? ink2_spec_progress : NULL, s)) { failures++; return; }
    int before = failures;
    for (int i = 0; i < N && failures == before; i++) {
        if (out) memcpy(out->logits + (size_t)i * V, row, V * sizeof *row);
        if (want && memcmp(want->logits + (size_t)i * V, row, V * sizeof *row)) {
            fprintf(stderr, "FAIL %s: other logits before token %d\n", label, i);
            failures++;
            break;
        }
        int32_t id = qw4_sample(&smp, row, V);
        if (out) out->ids[i] = id;
        if (want && id != want->ids[i]) { fprintf(stderr, "FAIL %s: token %d is %d, not %d\n", label, i, id, want->ids[i]); failures++; break; }
        if (o) o->at = i;
        bool plain = i % 11 == 7;                /* settle, then one plain token */
        if (plain) {
            CHECK(!ink2_spec_settle(s));
            CHECK(ink2_gpu_position(g) == (uint32_t)(PROMPT + i));
        }
        if (plain ? ink2_gpu_token(g, id, row, NULL) : ink2_spec_step(s, g, id, row)) { fprintf(stderr, "FAIL %s: step %d\n", label, i); failures++; }
    }
    CHECK(!ink2_spec_settle(s));
    CHECK(failures != before || ink2_gpu_position(g) == (uint32_t)(PROMPT + N));
    free(row);
}

static void check_choose(void) {
    const double rows[9] = {0, 10, 12, 14, 16, 18, 20, 22, 24};
    const double sure[7] = {1, 1, 1, 1, 1, 1, 1}, never[7] = {0};
    const double mixed[4] = {0.95, 0.9, 0.1, 0.9}, coin[1] = {0.5};
    CHECK(ink2_spec_choose(sure, 7, rows, 3) == 7);
    CHECK(ink2_spec_choose(never, 7, rows, 0) == 0);
    CHECK(ink2_spec_choose(mixed, 4, rows, 3) == 2);          /* 1 + 0.95 + 0.855 tokens in 17 ms; a third adds 0.09 in 2 ms */
    CHECK(ink2_spec_choose(coin, 1, rows, 1) == 1);           /* 1.5 tokens in 13 ms beat 1 in 10 */
    CHECK(ink2_spec_choose(coin, 1, rows, 4) == 0);           /* in 16 ms they do not */
    CHECK(ink2_spec_choose(sure, 0, rows, 0) == 0);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.gguf ink2.metallib [TOKENS]\n", argv[0]); return 2; }
    if (argc > 3) N = atoi(argv[3]);
    check_choose();
    Ink2Model m;
    Ink2Gpu *g;
    char err[256];
    if (ink2_model_open(argv[1], &m, err, sizeof err) || ink2_gpu_open(&g, &m, argv[2], (uint32_t)(PROMPT + N), err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    uint32_t V = m.c.vocab_unpadded;
    int32_t prompt[PROMPT];
    for (int i = 0; i < PROMPT; i++) prompt[i] = (int32_t)(((uint32_t)i * 2654435761u >> 7) % (V < 5000 ? V - 20 : 5000));
    for (int sampled = 0; sampled < 2; sampled++) {
        Plain want = {malloc((size_t)N * sizeof(int32_t)), malloc((size_t)N * V * sizeof(float))};
        if (!want.ids || !want.logits) return 1;
        decode(NULL, g, prompt, V, sampled, NULL, NULL, &want, "plain");
        char label[96];
        for (int depth = -1; depth <= INK2_SPEC_MAX; depth++)
            for (int wrong = 0; wrong <= 5; wrong++) {
                Oracle o = {want.ids, 0, wrong, 0, (int)V, wrong == 1 ? 0.5f : 0.97f};
                Ink2Spec *s;
                snprintf(label, sizeof label, "%s, depth %d, wrong every %d", sampled ? "sampled" : "greedy", depth, wrong);
                if (ink2_spec_open_with(&s, &m, g, oracle, &o, depth)) return 1;
                decode(s, g, prompt, V, sampled, &o, &want, NULL, label);
                Ink2SpecStats st = ink2_spec_stats(s);
                if (depth > 0 && !wrong) CHECK(st.accepted == st.verified || st.accepted + INK2_ROWS * (size_t)(N / 11 + 2) > st.verified);
                if (depth > 0 && wrong == 1) CHECK(st.rounds && !st.accepted);
                if (!depth) CHECK(!st.rounds && !st.drafted);
                if (depth == 3 && !wrong) {      /* all right: a round is 4 tokens, less the settles */
                    CHECK(st.accepted * 2 > (size_t)N);
                    printf("%s: %zu steps, %zu rounds, %zu drafts accepted of %zu\n", label, st.steps, st.rounds, st.accepted, st.verified);
                }
                ink2_spec_close(s);
            }
        for (int depth = -1; depth <= INK2_SPEC_MAX; depth += depth < 0 ? 2 : 3) {     /* the model's own drafter */
            Ink2Spec *s;
            if (ink2_spec_open(&s, &m, g, argv[1], depth, err, sizeof err) || !s) { fprintf(stderr, "FAIL: no drafter: %s\n", err); return 1; }
            snprintf(label, sizeof label, "%s, drafter, depth %d", sampled ? "sampled" : "greedy", depth);
            decode(s, g, prompt, V, sampled, NULL, &want, NULL, label);
            Ink2SpecStats st = ink2_spec_stats(s);
            CHECK(depth < 1 || st.drafted);
            printf("%s: %zu steps, %zu rounds, %zu drafts, %zu verified, %zu accepted\n", label, st.steps, st.rounds, st.drafted, st.verified, st.accepted);
            ink2_spec_close(s);
        }
        free(want.ids); free(want.logits);
    }
    ink2_gpu_close(g);
    ink2_model_close(&m);
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    printf("test_ink2_spec: ok\n");
    return 0;
}
