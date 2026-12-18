/* m5_decode.c — see m5_decode.h. */
#include "m5_decode.h"
#include "common.h"

#include <signal.h>
#include <stdlib.h>
#include <string.h>

extern volatile sig_atomic_t qw4_stopped;

/* The expected GPU time of a step of t rows is scale * STEP_MS[t]: the shape measured on warm
 * experts, the level learned from every step (one average per row count was only updated when
 * chosen, so a size measured slow once, on a cold pool, stayed unchosen). Started from
 * bench/m5/mtp_20261218. */
static const double STEP_MS[M5_GPU_ROWS + 1] = {0, 26.7, 29.9, 35.2, 41.1};

static uint32_t policy_pick(const M5Policy *p, uint32_t max) {
    uint32_t best = 1;
    double best_rate = 0, chain = 1, tokens = 1;
    for (uint32_t k = 1; k <= max; k++) {
        chain *= p->keep[k - 1];
        tokens += chain;                          /* the kept drafts and the token after them */
        const double rate = tokens / (p->scale * STEP_MS[k + 1] + k * p->draft_ms);
        if (rate > best_rate) { best_rate = rate; best = k; }
    }
    return best;
}

static void policy_update(M5Policy *p, uint32_t k, uint32_t kept, double step_s, double draft_s) {
    const double a = 0.05;
    for (uint32_t i = 0; i < k && i <= kept; i++) p->keep[i] += a * ((i < kept ? 1.0 : 0.0) - p->keep[i]);
    p->scale += a * (1e3 * step_s / STEP_MS[k + 1] - p->scale);
    p->draft_ms += a * (1e3 * draft_s / k - p->draft_ms);
}

void m5_decoder_init(M5Decoder *d, M5Gpu *gpu, const M5Model *m, uint32_t draft, uint32_t draft_vocab) {
    *d = (M5Decoder){.gpu = gpu, .vocab = m->c.vocab, .draft = m->has_mtp ? draft : 0,
                     .draft_vocab = draft_vocab ? draft_vocab : 131072,   /* the oracle: as good as the full head */
                     .policy = {{0.75, 0.65, 0.55, 0.5}, 1.0, 2.4}};
    if (d->draft > M5_GPU_ROWS - 1) d->draft = M5_GPU_ROWS - 1;
    d->logits = malloc(m->c.vocab * sizeof *d->logits);
    d->rows = malloc((size_t)M5_GPU_ROWS * m->c.vocab * sizeof *d->rows);
    if (!d->logits || !d->rows) die("out of memory");
}

void m5_decoder_free(M5Decoder *d) {
    free(d->logits);
    free(d->rows);
    d->logits = d->rows = NULL;
}

size_t m5_decode(M5Decoder *d, QW4Sampler *sampler, int32_t *out, size_t limit, const M5Emit *e, size_t *decoded) {
    const uint32_t V = d->vocab;
    int32_t pending = -1, pairs[M5_GPU_ROWS];     /* pairs: tokens after the kept rows (MTP catch-up) */
    uint32_t n_pairs = 1;
    size_t made = 0, held = 0;
    char err[256];
    d->draft_s = d->verify_s = 0;
    d->steps = d->drafted = d->kept = 0;
    memset(d->depth_count, 0, sizeof d->depth_count);
#define EMIT(id_) (out[made++] = (id_), e->emit(e->ctx, (id_)) || made == limit)
    while (made < limit && !qw4_stopped) {
        const int32_t id = pending >= 0 ? pending : qw4_sample(sampler, d->logits, V);
        pending = -1;
        if (EMIT(id)) break;
        uint32_t k = d->draft ? policy_pick(&d->policy, d->draft) : 0;
        const uint32_t rows = m5_gpu_max_rows(d->gpu);
        if (k + 1 > rows) k = rows ? rows - 1 : 0;
        if (k > limit - made) k = (uint32_t)(limit - made);
        if (!k) {                                 /* plain step (with drafts on, the MTP cache misses one pair) */
            int32_t greedy;
            if (m5_gpu_token(d->gpu, id, d->logits, NULL, &greedy, err, sizeof err)) die("m5: %s", err);
            held++;
            n_pairs = 1;
        } else {
            int32_t in[M5_GPU_ROWS], greedy[M5_GPU_ROWS];
            pairs[n_pairs - 1] = id;
            in[0] = id;
            double draft_s = 0;
            if (m5_gpu_spec(d->gpu, pairs, n_pairs, k, d->draft_vocab, d->rows, in + 1, greedy, &draft_s, err, sizeof err))
                die("m5: %s", err);
            const double step_s = m5_gpu_last_seconds(d->gpu);
            uint32_t a = 0;
            bool stop = false;
            for (; a < k; a++) {                  /* draft a stands if it is row a's token */
                const int32_t pick = qw4_sample(sampler, d->rows + (size_t)a * V, V);
                if (pick != in[a + 1]) { pending = pick; break; }
                if (EMIT(pick)) { stop = true; a++; break; }
            }
            if (!stop && a == k) pending = qw4_sample(sampler, d->rows + (size_t)k * V, V);
            m5_gpu_keep(d->gpu, a + 1);
            held += a + 1;
            for (uint32_t j = 0; j < a; j++) pairs[j] = in[j + 1];
            n_pairs = a + 1;
            d->draft_s += draft_s;
            d->verify_s += step_s;
            d->steps++;
            d->depth_count[k]++;
            d->drafted += k;
            d->kept += a;
            policy_update(&d->policy, k, a, step_s, draft_s);
            if (stop) break;
        }
        if (e->step) e->step(e->ctx);
    }
#undef EMIT
    *decoded = held;
    return made;
}
