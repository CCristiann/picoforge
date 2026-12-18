/* m5_run.c — pf with a Mistral 5 model: one answer or the terminal chat.
 *
 * The prompt follows Mistral's v15 chat format:
 *   <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
 *   [INST]user[/INST]answer</s>[INST]user[/INST]...
 * and the model answers [THINK]reasoning[/THINK]text</s>. Control tokens are inserted by id; the
 * user's text is encoded without control-token parsing, so a typed "[INST]" stays text.
 *
 * The conversation is an array of ids and the GPU state holds a prefix of it: a turn appends its
 * tokens and decodes only what the state lacks. The recurrent states cannot go back, so when they
 * hold something else (a turn stopped before its first token, a new effort) the next turn starts
 * over and reads the whole conversation again. Loop, commands and numbers: chat.h.
 *
 * Speculative decoding (--draft N): after each token the MTP layer drafts the next k <= N; one step
 * decodes the token and its drafts, and each draft is kept while it equals the token sampled from
 * the row before it. k is chosen per step for the most tokens per GPU millisecond, from running
 * averages of how often each draft is kept and of the measured cost of a draft and of a step of
 * each size (Policy). Every emitted token is sampled from its own row's logits, which equal those
 * of plain decoding bit for bit (m5_gpu_tokens), with one sampler call per token as in plain
 * decoding: the output is the same, greedy or sampled with the same seed. */
#include "m5_run.h"
#include "chat.h"
#include "common.h"
#include "m5_gpu.h"
#include "m5_tokenizer.h"
#include "qwen4_run.h"       /* the reply printer, qw4_stopped, qw4_power_pause, qw4_now */
#include "qwen4_sample.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Running averages for the choice of k: keep[i] = P(draft i kept | drafts before it kept),
 * draft_ms = GPU time of one draft, scale = measured over expected step time. The expected GPU time
 * of a step of t rows is scale * STEP_MS[t]: the shape measured on warm experts, the level learned
 * from every step (one average per row count was only updated when chosen, so a size measured slow
 * once, on a cold pool, stayed unchosen). Started from bench/m5/mtp_20261218. */
static const double STEP_MS[M5_GPU_ROWS + 1] = {0, 26.7, 29.9, 35.2, 41.1};
typedef struct { double keep[M5_GPU_ROWS], scale, draft_ms; } Policy;

static void policy_init(Policy *p) {
    *p = (Policy){{0.75, 0.65, 0.55, 0.5}, 1.0, 2.4};
}

static uint32_t policy_pick(const Policy *p, uint32_t max) {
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

static void policy_update(Policy *p, uint32_t k, uint32_t kept, double step_s, double draft_s) {
    const double a = 0.05;
    for (uint32_t i = 0; i < k && i <= kept; i++) p->keep[i] += a * ((i < kept ? 1.0 : 0.0) - p->keep[i]);
    p->scale += a * (1e3 * step_s / STEP_MS[k + 1] - p->scale);
    p->draft_ms += a * (1e3 * draft_s / k - p->draft_ms);
}

typedef struct {
    M5Model m;
    M5Tokenizer *tok;
    M5Gpu *gpu;
    const char *kernels, *path, *runs_path, *system;
    double load_s;
    uint32_t n_ctx, max_new, slots, draft, draft_vocab;
    const char *effort, *on_effort;
    int show_think, power;
    double power_prefill, power_decode;
    double draft_s, verify_s;    /* GPU seconds of the last answer's drafts and multi-row steps */
    uint64_t steps;
    int32_t *ids;                /* the conversation; the GPU state holds ids[0..held) */
    size_t n, held;
    bool stale;
    QW4Sampler sampler;
    Policy policy;
    uint64_t depth_count[M5_GPU_ROWS];   /* steps of the last answer per number of drafts */
    float *logits, *rows;          /* rows: the logits of a step's M5_GPU_ROWS rows */
    int32_t id_bos, id_eos, id_inst, id_inst_end, id_sys, id_sys_end, id_set, id_set_end, id_think, id_think_end;
} Run;

static void push(Run *r, int32_t id, size_t *n) {
    if (*n >= r->n_ctx) return;
    r->ids[(*n)++] = id;
}

static void push_text(Run *r, const char *text, size_t *n) {
    const size_t len = strlen(text);
    int32_t *tmp = malloc((len + 8) * sizeof *tmp);
    if (!tmp) die("out of memory");
    const long k = m5_encode(r->tok, text, len, 0, tmp, len + 8);
    if (k < 0) die("pf: cannot encode the message");
    for (long i = 0; i < k; i++) push(r, tmp[i], n);
    free(tmp);
}

/* The user's turn after ids[0..n): the header on the first turn, then [INST]text[/INST]. Returns
 * how many ids it adds, 0 when they do not fit. */
static size_t user_turn(Run *r, const char *user) {
    size_t n = r->n;
    if (n == 0) {
        push(r, r->id_bos, &n);
        if (r->system && *r->system) {
            push(r, r->id_sys, &n);
            push_text(r, r->system, &n);
            push(r, r->id_sys_end, &n);
        }
        char settings[96];
        snprintf(settings, sizeof settings, "{\"reasoning_effort\": \"%s\"}", r->effort);
        push(r, r->id_set, &n);
        push_text(r, settings, &n);
        push(r, r->id_set_end, &n);
    }
    push(r, r->id_inst, &n);
    push_text(r, user, &n);
    push(r, r->id_inst_end, &n);
    return n >= r->n_ctx ? 0 : n - r->n;
}

static void start_over(Run *r) {
    m5_gpu_reset(r->gpu);
    r->held = 0;
    r->stale = false;
}

/* The prompt in commands of up to 128 tokens (m5_gpu_prefill); Ctrl+C and /power act between them. */
static bool prefill(Run *r, size_t total) {
    while (r->held < total && !qw4_stopped) {
        const double t0 = qw4_now();
        const size_t left = total - r->held, n = left < 128 ? left : 128;
        char err[256];
        int32_t greedy;
        if (m5_gpu_prefill(r->gpu, r->ids + r->held, (uint32_t)n, n == left ? r->logits : NULL, &greedy, err, sizeof err))
            die("pf: %s", err);
        r->held += n;
        if (r->held < total) qw4_power_pause(r->power, &r->power_prefill, qw4_now() - t0);
    }
    return !qw4_stopped;
}

typedef struct { enum { ANSWER, THINK } mode; int show_think; QW4Printer *printer; } Output;

static void put(Output *o, const char *s, size_t n) {
    if (o->printer) qw4_print_text(o->printer, (const uint8_t *)s, n);
    else fwrite(s, 1, n, stdout);
}

static void show(const Run *r, Output *o, int32_t id) {
    if (id == r->id_think) {
        o->mode = THINK;
        if (o->show_think) put(o, "<think>\n", o->printer ? 7 : 8);   /* the printer drops the tag, not the newline */
    } else if (id == r->id_think_end) {
        if (o->mode == THINK && o->show_think) put(o, "\n</think>\n\n", 11);
        o->mode = ANSWER;
    } else if (!m5_is_control(r->tok, id) && (o->mode == ANSWER || o->show_think)) {
        size_t len;
        const unsigned char *b = m5_token_bytes(r->tok, id, &len);
        if (b) put(o, (const char *)b, len);
    }
    fflush(stdout);
}

static bool turn(Run *r, const char *user, QW4Printer *printer, ChatStats *s) {
    qw4_stopped = 0;
    const size_t added = user_turn(r, user), total = r->n + added;
    if (!added) return false;
    if (r->stale) start_over(r);
    const size_t from = r->held, room = r->n_ctx - total;
    const size_t limit = r->max_new && r->max_new < room ? r->max_new : room;
    size_t made = 0;
    const double t0 = qw4_now();
    if (r->draft && !r->m.has_mtp) r->draft = 0;
    bool ready = prefill(r, total);
    const double t1 = qw4_now();
    const size_t prefilled = r->held - from;
    double last = t1;
    Output out = {ANSWER, r->show_think, printer};
    const uint32_t V = r->m.c.vocab;
    int32_t pending = -1, pairs[M5_GPU_ROWS];     /* pairs: tokens after the kept rows (MTP catch-up) */
    uint32_t n_pairs = 1;
    uint64_t drafted = 0, kept = 0;
    r->draft_s = r->verify_s = 0;
    r->steps = 0;
    memset(r->depth_count, 0, sizeof r->depth_count);
    char err[256];
#define EMIT(id_) do { r->ids[total + made++] = (id_); last = qw4_now(); show(r, &out, (id_)); } while (0)
    while (ready && made < limit && !qw4_stopped) {
        const int32_t id = pending >= 0 ? pending : qw4_sample(&r->sampler, r->logits, V);
        pending = -1;
        EMIT(id);
        if (id == r->id_eos || made == limit) break;
        uint32_t k = r->draft ? policy_pick(&r->policy, r->draft) : 0;
        const uint32_t rows = m5_gpu_max_rows(r->gpu);
        if (k + 1 > rows) k = rows ? rows - 1 : 0;
        if (k > limit - made) k = (uint32_t)(limit - made);
        if (!k) {                                 /* plain step (the MTP cache misses one pair) */
            int32_t greedy;
            if (m5_gpu_token(r->gpu, id, r->logits, NULL, &greedy, err, sizeof err)) die("pf: %s", err);
            r->held++;
            n_pairs = 1;
        } else {
            int32_t in[M5_GPU_ROWS], greedy[M5_GPU_ROWS];
            pairs[n_pairs - 1] = id;
            in[0] = id;
            double draft_s = 0;
            if (m5_gpu_spec(r->gpu, pairs, n_pairs, k, r->draft_vocab, r->rows, in + 1, greedy, &draft_s, err, sizeof err))
                die("pf: %s", err);
            const double step_s = m5_gpu_last_seconds(r->gpu);
            r->draft_s += draft_s;
            r->verify_s += step_s;
            r->steps++;
            r->depth_count[k]++;
            uint32_t a = 0;
            bool stop = false;
            for (; a < k; a++) {                  /* draft a stands if it is row a's token */
                const int32_t pick = qw4_sample(&r->sampler, r->rows + (size_t)a * V, V);
                if (pick != in[a + 1]) { pending = pick; break; }
                EMIT(pick);
                if (pick == r->id_eos || made == limit) { stop = true; a++; break; }
            }
            if (!stop && a == k) pending = qw4_sample(&r->sampler, r->rows + (size_t)k * V, V);
            m5_gpu_keep(r->gpu, a + 1);
            r->held += a + 1;
            for (uint32_t j = 0; j < a; j++) pairs[j] = in[j + 1];
            n_pairs = a + 1;
            drafted += k;
            kept += a;
            policy_update(&r->policy, k, a, step_s, draft_s);
            if (stop) break;
        }
        qw4_power_pause(r->power, &r->power_decode, qw4_now() - last);
    }
#undef EMIT
    if (made) r->n = total + made;
    else r->stale = r->held > r->n;
    *s = (ChatStats){.prefilled = prefilled, .generated = made, .used = r->n,
                     .capacity = r->n_ctx, .prefill_s = t1 - t0, .decode_s = last - t1,
                     .accepted = drafted ? (double)kept / (double)drafted : -1,
                     .cancelled = qw4_stopped != 0};
    return true;
}

/* ------------------------------------------------------------------ the chat's operations (chat.h) */

static void chat_message(void *ctx, const char *text) {
    Run *r = ctx;
    QW4Printer printer = {.color = isatty(STDOUT_FILENO)};
    ChatStats s;
    if (!turn(r, text, &printer, &s)) { fprintf(stderr, "the message does not fit in the context\n"); return; }
    qw4_print_end(&printer);
    printf("\n");
    fflush(stdout);
    chat_stats(&s);
}

static void chat_summary(void *ctx, FILE *f, bool color) {
    const Run *r = ctx;
    char ctxs[32], v[96];
    chat_ui_title(f, r->path, color);
    chat_count(ctxs, sizeof ctxs, r->n_ctx);
    snprintf(v, sizeof v, "%s tokens, reasoning %s", ctxs, r->effort);
    chat_ui_row(f, color, "context", v);
    snprintf(v, sizeof v, "%u in memory, the rest read from the SSD", m5_gpu_pool_slots(r->gpu));
    chat_ui_row(f, color, "experts", v);
    chat_ui_sampling(f, color, &r->sampler);
    chat_ui_hints(f, color);
}

static void chat_reset(void *ctx) {
    Run *r = ctx;
    r->n = 0;
    start_over(r);
}

static void chat_think(void *ctx, bool on) {
    Run *r = ctx;
    r->effort = on ? r->on_effort : "none";
    r->n = 0;
    r->stale = true;
    fprintf(stderr, "reasoning %s (a new conversation)\n", r->effort);
}

static void chat_power_changed(void *ctx) { (void)ctx; }

static void chat_resize(void *ctx, uint32_t n) {
    (void)ctx;
    fprintf(stderr, "the context of a Mistral 5 session is fixed at start (-c %u to change it)\n", n);
}

static const char *default_kernels(const char *argv0) {
    const char *env = getenv("PICOFORGE_M5_KERNELS");
    if (env) return env;
    if (!access("build/m5/m5.metallib", R_OK)) return "build/m5/m5.metallib";
    if (!access("src/m5.metal", R_OK)) return "src/m5.metal";
    static char path[4096];
    const char *slash = strrchr(argv0, '/');
    snprintf(path, sizeof path, "%.*s/src/m5.metal", slash ? (int)(slash - argv0) : 1, slash ? argv0 : ".");
    return path;
}

static void write_run(const Run *r, const ChatStats *s) {
    FILE *f = fopen(r->runs_path, "a");
    if (!f) die("cannot open %s", r->runs_path);
    fprintf(f, "{\"event\":\"done\",\"load_s\":%.9f,\"prefill_s\":%.9f,\"decode_s\":%.9f,\"prompt_tokens\":%zu,"
               "\"generated_tokens\":%zu,\"decode_tokens\":%zu,\"context\":%u}\n",
            r->load_s, s->prefill_s, s->decode_s, s->prefilled, s->generated, s->generated ? s->generated - 1 : 0, r->n_ctx);
    if (fclose(f)) die("cannot write %s", r->runs_path);
}

int m5_cli(int argc, char **argv) {
    if (argc < 3) die("pf: missing model path");
    Run r = {0};
    const char *prompt = NULL;
    float temp = 0.7f, top_p = 0.95f, min_p = 0.005f;   /* min-p 0.005: Mistral's default for Mistral 5 */
    uint32_t top_k = QW4_SAMPLE_MAX_K;
    uint64_t seed = (uint64_t)time(NULL);
    r.n_ctx = 32768;
    r.draft = 3;                                  /* MTP drafts on: the output does not change */
    r.effort = r.on_effort = "high";
    r.show_think = 1;
    r.power = 100;
    r.path = argv[2];
    r.kernels = default_kernels(argv[0]);
    for (int i = 3; i < argc; i++) {
        const char *o = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
#define VALUE() (v ? (i++, v) : (die("pf: missing value for %s", o), ""))
        if (!strcmp(o, "--chat")) prompt = VALUE();
        else if (!strcmp(o, "--context")) r.n_ctx = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--max-new")) r.max_new = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--effort")) r.effort = r.on_effort = VALUE();
        else if (!strcmp(o, "--system")) r.system = VALUE();
        else if (!strcmp(o, "--temp")) temp = strtof(VALUE(), NULL);
        else if (!strcmp(o, "--top-p")) top_p = strtof(VALUE(), NULL);
        else if (!strcmp(o, "--top-k")) top_k = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--min-p")) min_p = strtof(VALUE(), NULL);
        else if (!strcmp(o, "--seed")) seed = strtoull(VALUE(), NULL, 10);
        else if (!strcmp(o, "--power")) r.power = atoi(VALUE());
        else if (!strcmp(o, "--experts")) r.slots = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--draft")) r.draft = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--draft-vocab")) r.draft_vocab = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--runs-jsonl")) r.runs_path = VALUE();
        else if (!strcmp(o, "--kernels")) r.kernels = VALUE();
        else if (!strcmp(o, "--think")) r.show_think = 1;
        else if (!strcmp(o, "--no-think")) { r.show_think = 0; r.effort = "none"; }
        else if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            puts("Mistral 5 (nemochonk) options: -p TEXT  -c CTX  -n N  --effort none|high  --system TEXT\n"
                 "  --temp T  --top-p P  --top-k K  --min-p P  --seed S  --think / --no-think  --power 1..100\n"
                 "  --experts N (routed experts kept in memory; default 24 GiB of them, filled in the background at start while memory allows)  --kernels FILE\n"
                 "  --draft N (0-3: at most N MTP drafts per step, chosen per step; default 3, 0 is off; the same output)\n"
                 "  --draft-vocab N (drafts among the first N tokens; default 131072)\n"
                 "  --runs-jsonl FILE (with -p: the timings of the answer)\nWithout -p, the chat (/help inside).");
            return 0;
        } else die("pf: option %s is not supported for Mistral 5 models (pf -m nano -h)", o);
#undef VALUE
    }
    if (r.power < 1 || r.power > 100) die("pf: --power must be in 1..100");
    if (r.draft > M5_GPU_ROWS - 1) die("pf: --draft is at most %d", M5_GPU_ROWS - 1);
    if (r.n_ctx < 64) die("pf: context too small");
    if (prompt && !r.max_new) r.max_new = 8192;
    if (!r.draft_vocab) r.draft_vocab = 131072;   /* the oracle: the same drafts kept as the full head (bench/m5/mtp_20261218) */
    if (!prompt && isatty(STDIN_FILENO) && isatty(STDERR_FILENO)) fprintf(stderr, "loading %s ...\n", r.path);
    char err[512];
    const double t0 = qw4_now();
    if (m5_model_open(r.path, &r.m, err, sizeof err)) die("%s", err);
    if (m5_tokenizer_load(&r.m.g, &r.tok, err, sizeof err)) die("%s", err);
    if (r.n_ctx > r.m.c.ctx) die("pf: the model's context is %u tokens", r.m.c.ctx);
    qw4_sampler_init(&r.sampler, temp, top_k, top_p, min_p, seed ? seed : 1);
    policy_init(&r.policy);
    r.logits = malloc(r.m.c.vocab * sizeof *r.logits);
    r.rows = malloc((size_t)M5_GPU_ROWS * r.m.c.vocab * sizeof *r.rows);
    r.ids = malloc(r.n_ctx * sizeof *r.ids);
    if (!r.logits || !r.rows || !r.ids) die("out of memory");
    struct { int32_t *dst; const char *text; } specials[] = {
        {&r.id_bos, "<s>"}, {&r.id_eos, "</s>"}, {&r.id_inst, "[INST]"}, {&r.id_inst_end, "[/INST]"},
        {&r.id_sys, "[SYSTEM_PROMPT]"}, {&r.id_sys_end, "[/SYSTEM_PROMPT]"}, {&r.id_set, "[MODEL_SETTINGS]"},
        {&r.id_set_end, "[/MODEL_SETTINGS]"}, {&r.id_think, "[THINK]"}, {&r.id_think_end, "[/THINK]"}};
    for (size_t i = 0; i < sizeof specials / sizeof *specials; i++)
        if ((*specials[i].dst = m5_special_id(r.tok, specials[i].text)) < 0) die("pf: the tokenizer has no %s", specials[i].text);
    if (m5_gpu_open(&r.gpu, &r.m, r.kernels, r.n_ctx, r.slots, err, sizeof err)) die("pf: %s", err);
    r.load_s = qw4_now() - t0;
    int rc = 0;
    if (prompt) {
        QW4Printer printer = {.color = true};
        ChatStats s;
        if (turn(&r, prompt, isatty(STDOUT_FILENO) ? &printer : NULL, &s)) {
            if (isatty(STDOUT_FILENO)) qw4_print_end(&printer);
            printf("\n");
            fflush(stdout);
            fprintf(stderr, "[prompt %zu tokens %.1f tok/s, answer %zu tokens %.1f tok/s]\n", s.prefilled,
                    (double)s.prefilled / s.prefill_s, s.generated,
                    s.generated > 1 ? (double)(s.generated - 1) / s.decode_s : 0.0);
            if (s.accepted >= 0)
                fprintf(stderr, "[drafts: %.0f%% kept; per step %.1f ms drafting, %.1f ms decoding %.2f tokens;"
                                " steps with 1/2/3 drafts: %llu/%llu/%llu]\n",
                        100 * s.accepted, 1e3 * r.draft_s / (double)r.steps, 1e3 * r.verify_s / (double)r.steps,
                        (double)(s.generated - 1) / (double)r.steps, (unsigned long long)r.depth_count[1],
                        (unsigned long long)r.depth_count[2], (unsigned long long)r.depth_count[3]);
            if (r.runs_path) write_run(&r, &s);
        } else rc = 1;
    } else {
        chat_loop(&(ChatEngine){.ctx = &r, .min_context = 64, .max_context = r.m.c.ctx, .power = &r.power,
            .summary = chat_summary, .message = chat_message, .think = chat_think, .reset = chat_reset,
            .resize = chat_resize, .power_changed = chat_power_changed, .command = NULL, .help = NULL});
    }
    m5_gpu_close(r.gpu);
    m5_tokenizer_free(r.tok);
    m5_model_close(&r.m);
    free(r.logits);
    free(r.rows);
    free(r.ids);
    return rc;
}
