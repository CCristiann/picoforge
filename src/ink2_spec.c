/* ink2_spec.c — see ink2_spec.h. The policy follows the qwen4 engine's (qwen4_run.m, qw4_policy_*):
 * expected tokens over measured cost. It also uses each draft's probability. */
#include "ink2_spec.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { PROBE_EVERY = 16, PROBE_DRAFTS = 3 };     /* while no depth pays: a try every 16 tokens */

struct Ink2Spec {
    Ink2Gpu *g;
    Ink2Dspark d;
    Ink2DsparkGpu *gpu;                          /* NULL: `draft` is a test's */
    Ink2DraftFn draft;
    void *ctx;
    uint32_t vocab;
    int depth;
    /* the last group: rows[0] was the caller's, the others are drafts; logits are ready for the rows
     * from `next` on, and the first `next` were given by the caller */
    int32_t rows[INK2_ROWS];
    float probs[INK2_SPEC_MAX];
    float *logits;                               /* [INK2_ROWS, vocab] */
    uint32_t count, next;                        /* count 0: no group */
    /* policy: wall ms of a pass over n tokens, of a draft call without its drafts, and P(draft j is
     * right | the ones before it are) */
    double rows_ms[INK2_ROWS + 1], draft_base, alpha[INK2_SPEC_MAX];
    uint32_t measured;                           /* bit n: rows_ms[n] was measured */
    uint32_t idle;
    Ink2SpecStats stats;
};

/* A pass over n tokens, in passes over one (bench/ink2/rows_20261130; 5 and 7 interpolated), and the
 * drafter's ms (bench/ink2/dspark_metal_20261130): where the measured times start from. */
static const double ROWS_COST[INK2_ROWS + 1] = {0, 1, 1.37, 1.72, 2.07, 2.43, 2.78, 3.2, 3.63};
static const double PLAIN_MS = 23.0, DRAFT_BASE_MS = 5.8, DRAFT_MS = 0.7;

static double now_ms(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }
static void average(double *a, double x, double weight) { *a += (x - *a) * weight; }

uint32_t ink2_spec_choose(const double *p, uint32_t count, const double *rows_ms, double draft_ms) {
    uint32_t best = 0;
    double rate = 1 / rows_ms[1], tokens = 1, chain = 1;
    for (uint32_t k = 1; k <= count; k++) {
        chain *= p[k - 1];
        tokens += chain;
        double r = tokens / (rows_ms[k + 1] + draft_ms);
        if (r > rate * (1 + 1e-9)) { best = k; rate = r; }
    }
    return best;
}

/* How many drafts to ask for: the depth that pays, with the rates so far. */
static uint32_t ask(Ink2Spec *s, uint32_t room) {
    if (s->depth >= 0) return (uint32_t)s->depth < room ? (uint32_t)s->depth : room;
    uint32_t best = 0;
    double rate = 1 / s->rows_ms[1], tokens = 1, chain = 1;
    for (uint32_t k = 1; k <= room; k++) {       /* as ink2_spec_choose, but a deeper draft costs more */
        chain *= s->alpha[k - 1];
        tokens += chain;
        double r = tokens / (s->rows_ms[k + 1] + s->draft_base + k * DRAFT_MS);
        if (r > rate * (1 + 1e-9)) { best = k; rate = r; }
    }
    if (best) { s->idle = 0; return best; }
    if (++s->idle < PROBE_EVERY) return 0;
    s->idle = 0;
    return room < PROBE_DRAFTS ? room : PROBE_DRAFTS;
}

static int drafter(void *ctx, int32_t anchor, uint32_t count, int32_t *ids, float *probs) {
    Ink2Spec *s = ctx;
    return ink2_dspark_gpu_draft(s->gpu, anchor, count, ids, probs) ? 0 : (int)count;   /* no context yet: no drafts */
}

static int context(Ink2Spec *s) { return s->gpu ? ink2_dspark_gpu_context(s->gpu) : 0; }

/* What the last group says about its drafts: the first next - 1 were right, and the one after them, if
 * it was run and the caller gave another token, was wrong. */
static void learn(Ink2Spec *s, bool missed) {
    for (uint32_t j = 0; j + 1 < s->count; j++) {
        bool right = j + 1 < s->next;
        if (!right && !(missed && j + 1 == s->next)) break;
        average(&s->alpha[j], right ? 1 : 0, 1.0 / 16);
        if (!right) break;
    }
}

/* Ends the group: the engine keeps the `next` tokens that were given. */
static int finish(Ink2Spec *s, bool missed) {
    if (!s->count) return 0;
    learn(s, missed);
    s->stats.accepted += s->next - 1;
    uint32_t keep = s->next, count = s->count;
    s->count = 0;
    if (keep < count && ink2_gpu_keep(s->g, keep)) return -1;
    return context(s);
}

int ink2_spec_settle(Ink2Spec *s) { return s ? finish(s, false) : 0; }

int ink2_spec_step(Ink2Spec *s, Ink2Gpu *g, int32_t id, float *logits) {
    if (!s) return ink2_gpu_token(g, id, logits, NULL);
    s->stats.steps++;
    if (s->count && s->next < s->count && id == s->rows[s->next]) {       /* the draft was right */
        memcpy(logits, s->logits + (size_t)s->next++ * s->vocab, s->vocab * sizeof *logits);
        return 0;
    }
    if (finish(s, s->next < s->count)) return -1;
    uint32_t left = ink2_gpu_capacity(g) - ink2_gpu_position(g);          /* tokens that still fit */
    if (!left) return -1;
    uint32_t room = left - 1 < INK2_SPEC_MAX ? left - 1 : INK2_SPEC_MAX, want = ask(s, room), verify = 0;
    double draft_ms = 0;
    if (want) {
        double began = now_ms();
        int got = s->draft(s->ctx, id, want, s->rows + 1, s->probs);
        if (got < 0) return -1;
        draft_ms = now_ms() - began;
        if (got) average(&s->draft_base, draft_ms - got * DRAFT_MS, 1.0 / 8);
        s->stats.drafted += (size_t)got;
        verify = (uint32_t)got;
        if (s->depth < 0) {
            double p[INK2_SPEC_MAX];
            for (int j = 0; j < got; j++) p[j] = (double)s->probs[j];
            verify = ink2_spec_choose(p, (uint32_t)got, s->rows_ms, 0);       /* the drafts are already paid for */
            /* a draft that is not run teaches what the drafter thinks of it, once those before it were run */
            if (verify < (uint32_t)got) average(&s->alpha[verify], p[verify], 1.0 / 16);
        }
    }
    double began = now_ms();
    if (!verify) {
        if (ink2_gpu_token(g, id, logits, NULL)) return -1;
        double ms = now_ms() - began;
        if (s->measured & 2) average(&s->rows_ms[1], ms, 1.0 / 16);
        else {                                    /* the first measure of this model on this Mac: scale the others */
            for (uint32_t n = 2; n <= INK2_ROWS; n++) if (!(s->measured >> n & 1)) s->rows_ms[n] *= ms / s->rows_ms[1];
            s->rows_ms[1] = ms;
            s->measured |= 2;
        }
        return context(s);
    }
    s->rows[0] = id;
    if (ink2_gpu_rows(g, s->rows, verify + 1, s->logits, NULL)) return -1;
    double ms = now_ms() - began;
    average(&s->rows_ms[verify + 1], ms, s->measured >> (verify + 1) & 1 ? 1.0 / 8 : 0.5);
    s->measured |= 1u << (verify + 1);
    s->count = verify + 1;
    s->next = 1;
    s->stats.rounds++;
    s->stats.verified += verify;
    memcpy(logits, s->logits, s->vocab * sizeof *logits);
    return 0;
}

void ink2_spec_progress(void *ctx, size_t done, size_t total) {
    Ink2Spec *s = ctx;
    (void)done; (void)total;
    if (s && context(s)) ink2_spec_reset(s);     /* no context: no drafts until the next block */
}

void ink2_spec_reset(Ink2Spec *s) {
    if (!s) return;
    s->count = 0;
    if (s->gpu) ink2_dspark_gpu_reset(s->gpu);
}

Ink2SpecStats ink2_spec_stats(const Ink2Spec *s) { return s ? s->stats : (Ink2SpecStats){0}; }

int ink2_spec_open_with(Ink2Spec **out, const Ink2Model *m, Ink2Gpu *g, Ink2DraftFn draft, void *ctx, int depth) {
    *out = NULL;
    if (depth > INK2_SPEC_MAX) return -1;
    Ink2Spec *s = calloc(1, sizeof *s);
    if (s) s->logits = malloc((size_t)INK2_ROWS * m->c.vocab_unpadded * sizeof *s->logits);
    if (!s || !s->logits) { free(s); return -1; }
    s->g = g;
    s->vocab = m->c.vocab_unpadded;
    s->draft = draft;
    s->ctx = ctx;
    s->depth = depth;
    for (int n = 1; n <= INK2_ROWS; n++) s->rows_ms[n] = PLAIN_MS * ROWS_COST[n];
    for (int j = 0; j < INK2_SPEC_MAX; j++) s->alpha[j] = 0.65;
    s->draft_base = DRAFT_BASE_MS;
    *out = s;
    return 0;
}

int ink2_spec_depth(const char *value) {
    if (!value || !*value) return 0;
    if (!strcmp(value, "auto")) return -1;
    return value[0] >= '0' && value[0] <= '0' + INK2_SPEC_MAX && !value[1] ? value[0] - '0' : -2;
}

int ink2_spec_open(Ink2Spec **out, const Ink2Model *m, Ink2Gpu *g, const char *model_path, int depth, char *err, size_t errcap) {
    *out = NULL;
    size_t n = strlen(model_path);
    char path[4096];
    if (n < 5 || strcmp(model_path + n - 5, ".gguf") || n + 3 > sizeof path) return 0;
    snprintf(path, sizeof path, "%.*s.dspark", (int)(n - 5), model_path);
    if (access(path, R_OK)) return 0;
    Ink2Spec *s;
    if (ink2_spec_open_with(&s, m, g, drafter, NULL, depth)) { snprintf(err, errcap, "dspark: out of memory"); return -1; }
    s->ctx = s;
    uint8_t *first = calloc(m->n_steps + 1, 1);
    for (size_t i = 0; first && i < m->n_steps; i++) first[i] = m->steps[i].first_of_pass != 0;
    int bad = !first || ink2_dspark_open(path, &m->c, m->n_steps, first, &s->d, err, errcap);
    if (!first) snprintf(err, errcap, "dspark: out of memory");
    free(first);
    if (bad || ink2_dspark_gpu_open(&s->gpu, g, &s->d, err, errcap)) { ink2_spec_close(s); return -1; }
    *out = s;
    return 0;
}

void ink2_spec_close(Ink2Spec *s) {
    if (!s) return;
    ink2_dspark_gpu_close(s->gpu);
    ink2_dspark_close(&s->d);
    free(s->logits);
    free(s);
}
