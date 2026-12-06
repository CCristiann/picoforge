/* ink2_run.c — pf with an Inkling 2 model: one answer or the terminal chat.
 *
 * The prompt follows the model's chat template (models/Inkling-2-Mini/chat_template.jinja):
 *   [<|message_system|><|content_text|>SYSTEM<|end_message|>]
 *   <|message_system|><|content_text|>Thinking effort level: E<|end_message|>   (once, first turn)
 *   <|message_user|><|content_text|>TEXT<|end_message|>
 * and the model answers <|message_model|><|content_thinking|>...<|end_message|>
 * <|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>. Special
 * tokens are inserted by id and the user's text is encoded without special-token parsing, so a
 * literal "<|message_system|>" typed by the user stays text.
 *
 * The conversation is an array of token ids, as in the Qwen chat, and the cache holds a prefix of
 * it: a turn appends its own tokens and prefills only what the cache lacks. The caches cannot go
 * back (the short convolutions keep only their last inputs), so whenever they hold something else
 * (a turn stopped before its first token, a new effort) the next turn starts them over and
 * prefills the whole conversation again. The chat's loop, commands and numbers are the shared ones
 * (chat.h). */
#include "ink2_run.h"
#include "chat.h"
#include "ink2_gpu.h"
#include "ink2_spec.h"
#include "ink2_tokenizer.h"
#include "qwen4_run.h"       /* the reply printer, qw4_stopped, qw4_power_pause */
#include "qwen4_sample.h"
#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* a prefill block is ink2_gpu's largest (ink2_gpu_chunk): Ctrl+C and /power act between blocks */

typedef struct {
    Ink2Model m;
    Ink2Tokenizer *tok;
    Ink2Gpu *gpu;
    Ink2Spec *spec;              /* speculative decoding with DSpark; NULL: plain */
    int draft;                   /* --draft (ink2_spec_depth); 0: off */
    bool draft_asked;            /* --draft or PICOFORGE_INK2_DRAFT was given */
    Ink2State cpu;               /* --cpu: the C path instead of Metal */
    int use_cpu;
    const char *metallib, *path, *ids_path, *runs_path;
    double load_s;
    uint32_t n_ctx, max_new;
    float effort, on_effort;     /* on_effort: what /think goes back to */
    int show_think;
    int power;
    double power_prefill, power_decode;
    int32_t *ids;                /* the conversation, ids[0..n); the cache holds ids[0..held) */
    size_t n, held, replays;
    bool stale;                  /* the cache holds something else: start it over */
    size_t effort_at, effort_len;    /* the effort message inside ids */
    QW4Sampler sampler;
    float *logits;
    int32_t id_user, id_model, id_system, id_text, id_think, id_end, id_stop;
} Run;

static int step(Run *r, int32_t id) {
    return r->use_cpu ? ink2_cpu_token(&r->m, &r->cpu, id, r->logits, NULL) : ink2_spec_step(r->spec, r->gpu, id, r->logits);
}

/* New caches for n_ctx tokens, the old ones freed first so the peak memory does not double. */
static int open_engine(Run *r, uint32_t n_ctx, char *err, size_t cap) {
    r->held = 0;
    r->stale = false;
    if (!r->use_cpu) {
        ink2_spec_close(r->spec);
        r->spec = NULL;
        ink2_gpu_close(r->gpu);
        r->gpu = NULL;
        if (ink2_gpu_open(&r->gpu, &r->m, r->metallib, n_ctx, err, cap)) return -1;
        /* drafts are the default when the model has its .dspark file: only one who asked for them is
         * told that it is missing */
        char why[256] = "";
        if (r->draft && ink2_spec_open(&r->spec, &r->m, r->gpu, r->path, r->draft, why, sizeof why))
            fprintf(stderr, "picoforge: no drafts: %s\n", why);
        else if (r->draft && !r->spec && r->draft_asked)
            fprintf(stderr, "picoforge: no drafts: there is no .dspark file beside the model\n");
        return 0;
    }
    ink2_state_free(&r->cpu, &r->m);
    if (!ink2_state_init(&r->cpu, &r->m, n_ctx)) return 0;
    snprintf(err, cap, "cannot allocate the CPU state");
    return -1;
}

static void empty_cache(Run *r) {
    char err[256];
    if (r->use_cpu) { if (open_engine(r, r->n_ctx, err, sizeof err)) die("pf: %s", err); }
    else {
        ink2_gpu_reset(r->gpu);
        ink2_spec_reset(r->spec);
    }
    r->held = 0;
    r->stale = false;
}

/* ids of `text` (no special-token parsing) appended to ids[*n] */
static void text_ids(const Run *r, const char *text, int32_t **ids, size_t *n, size_t *cap) {
    size_t len = strlen(text), need = *n + len + 8;
    if (need > *cap) { *cap = need * 2; *ids = realloc(*ids, *cap * sizeof **ids); if (!*ids) die("out of memory"); }
    long got = ink2_encode(r->tok, text, len, 0, *ids + *n, *cap - *n);
    if (got < 0) die("pf: tokenizer failed");
    *n += (size_t)got;
}

static void push(int32_t id, int32_t **ids, size_t *n, size_t *cap) {
    if (*n + 1 > *cap) { *cap = *cap * 2 + 16; *ids = realloc(*ids, *cap * sizeof **ids); if (!*ids) die("out of memory"); }
    (*ids)[(*n)++] = id;
}

/* The template's effort number: 0 for zero, otherwise the shortest decimal ("0.2", "0.99"). */
static void effort_text(float e, char *out, size_t cap) {
    if (e == 0.0f) { snprintf(out, cap, "0"); return; }
    snprintf(out, cap, "%.2f", (double)e);
    size_t n = strlen(out);
    while (n > 0 && out[n - 1] == '0') out[--n] = 0;
}

static void message(Run *r, int32_t role, const char *text, int32_t **ids, size_t *n, size_t *cap) {
    push(role, ids, n, cap);
    push(r->id_text, ids, n, cap);
    text_ids(r, text, ids, n, cap);
    push(r->id_end, ids, n, cap);
}

static void effort_message(Run *r, int32_t **ids, size_t *n, size_t *cap) {
    char e[16], line[64];
    effort_text(r->effort, e, sizeof e);
    snprintf(line, sizeof line, "Thinking effort level: %s", e);
    message(r, r->id_system, line, ids, n, cap);
}

/* --token-ids (tests): the conversation, how much of it the cache holds, the restarts so far. */
static void dump_ids(const Run *r) {
    if (!r->ids_path) return;
    FILE *f = fopen(r->ids_path, "w");
    if (!f) die("cannot open token IDs output");
    fputs("{\"ids\":[", f);
    for (size_t i = 0; i < r->n; i++) fprintf(f, "%s%d", i ? "," : "", r->ids[i]);
    fprintf(f, "],\"kv\":%zu,\"replays\":%zu}\n", r->held, r->replays);
    if (fclose(f)) die("token IDs write failed");
}

/* The user's turn after ids[0..n): the count of its ids, or 0 when it does not fit. */
static size_t user_turn(Run *r, const char *user) {
    int32_t *ids = NULL;
    size_t n = 0, cap = 0, effort_at = 0, effort_len = 0;
    if (!r->n) {
        const char *system = getenv("PICOFORGE_SYSTEM");
        if (system && *system) message(r, r->id_system, system, &ids, &n, &cap);
        effort_at = n;
        effort_message(r, &ids, &n, &cap);
        effort_len = n - effort_at;
    } else if (r->ids[r->n - 1] != r->id_stop) {        /* a reply that was cut: close it as the template would */
        if (r->ids[r->n - 1] != r->id_end) push(r->id_end, &ids, &n, &cap);
        push(r->id_stop, &ids, &n, &cap);
    }
    message(r, r->id_user, user, &ids, &n, &cap);
    if (n >= r->n_ctx - r->n) {
        fprintf(stderr, "picoforge: the context is full (%zu of %u tokens)\n", r->n, r->n_ctx);
        free(ids);
        return 0;
    }
    if (!r->n) { r->effort_at = effort_at; r->effort_len = effort_len; }
    memcpy(r->ids + r->n, ids, n * sizeof *ids);
    free(ids);
    return n;
}

/* ids[held..total) into the cache; false if stopped (held says how far it got). Dies on a GPU error. */
static bool prefill(Run *r, size_t total) {
    while (r->held < total && !qw4_stopped) {
        size_t left = total - r->held, block = r->use_cpu ? 1 : ink2_gpu_chunk(r->gpu), n = left < block ? left : block;
        double t0 = qw4_now();
        if (r->use_cpu ? step(r, r->ids[r->held])
                       : ink2_gpu_forward(r->gpu, r->ids + r->held, n, n == left ? r->logits : NULL, NULL,
                               r->spec ? ink2_spec_progress : NULL, r->spec))
            die("pf: the prefill failed");
        r->held += n;
        if (r->held < total) qw4_power_pause(r->power, &r->power_prefill, qw4_now() - t0);
    }
    return !qw4_stopped;
}

/* Where the reply goes, as the <think>...</think> text the shared printer reads. printer NULL: the
 * raw text with its tags (-p through a pipe). */
typedef struct { enum { HEADER, THINK, ANSWER } mode; int show_think; QW4Printer *printer; } Output;

static void put(Output *o, const char *s, size_t n) {
    if (o->printer) qw4_print_text(o->printer, (const uint8_t *)s, n);
    else fwrite(s, 1, n, stdout);
}
static void close_think(Output *o) {
    if (o->mode == THINK && o->show_think) put(o, "\n</think>\n\n", 11);
    o->mode = HEADER;
}
static void show(const Run *r, Output *o, int32_t id) {
    if (id == r->id_think) {
        o->mode = THINK;
        if (o->show_think) put(o, "<think>\n", o->printer ? 7 : 8);   /* the printer drops the tag, not the newline */
    }
    else if (id == r->id_text) o->mode = ANSWER;
    else if (id == r->id_end) close_think(o);
    else if (!ink2_is_special(r->tok, id) && (o->mode == ANSWER || (o->mode == THINK && o->show_think))) {
        size_t len;
        const unsigned char *b = ink2_token_bytes(r->tok, id, &len);
        if (b) put(o, (const char *)b, len);
    }
    fflush(stdout);
}

/* One turn: the user's message, then tokens until the end-of-sampling one (or Ctrl+C, max_new or
 * a full context). False when the message did not fit. */
static bool turn(Run *r, const char *user, QW4Printer *printer, ChatStats *s) {
    qw4_stopped = 0;
    size_t added = user_turn(r, user), total = r->n + added;
    if (!added) return false;
    if (r->stale) { empty_cache(r); r->replays++; }
    size_t from = r->held, made = 0, room = r->n_ctx - total;
    size_t limit = r->max_new && r->max_new < room ? r->max_new : room;
    double t0 = qw4_now();
    bool ready = prefill(r, total);
    double t1 = qw4_now(), last = t1;
    size_t prefilled = r->held - from;
    Output out = {HEADER, r->show_think, printer};
    Ink2SpecStats before = ink2_spec_stats(r->spec);
    while (ready && made < limit && !qw4_stopped) {
        int32_t id = qw4_sample(&r->sampler, r->logits, r->m.c.vocab_unpadded);
        r->ids[total + made++] = id;
        last = qw4_now();
        show(r, &out, id);
        /* the last token is not decoded here: the next turn prefills it with its own */
        if (id == r->id_stop || id == ink2_eos_id(r->tok) || made == limit) break;
        if (step(r, id)) die("pf: the decode failed");
        r->held++;
        qw4_power_pause(r->power, &r->power_decode, qw4_now() - last);
    }
    if (ink2_spec_settle(r->spec)) die("pf: the decode failed");
    Ink2SpecStats after = ink2_spec_stats(r->spec);
    size_t verified = after.verified - before.verified;
    close_think(&out);
    /* stopped before the first token: the user's turn goes too, and the cache may be past ids[0..n) */
    if (made) r->n = total + made;
    else r->stale = r->held > r->n;
    *s = (ChatStats){.prefilled = prefilled, .generated = made, .used = r->n, .capacity = r->n_ctx,
                     .prefill_s = t1 - t0, .decode_s = last - t1, 
                     .accepted = verified ? (double)(after.accepted - before.accepted) / (double)verified : -1, .cancelled = qw4_stopped != 0};
    dump_ids(r);
    return true;
}

/* ------------------------------------------------------------------ the chat's operations (chat.h) */

static void chat_message(void *ctx, const char *text) {
    Run *r = ctx;
    QW4Printer printer = {.color = isatty(STDOUT_FILENO)};
    ChatStats s;
    if (!turn(r, text, &printer, &s)) return;
    qw4_print_end(&printer);
    printf("\n");
    fflush(stdout);
    chat_stats(&s);
}

static void chat_summary(void *ctx, FILE *f, bool color) {
    const Run *r = ctx;
    const Ink2Config *c = &r->m.c;
    char line[512], count[16], e[16];
    bool nv = false, mx = false;
    for (uint32_t i = 0; i < c->layers; i++) { if (c->expert_format[i] == INK2_NVFP4) nv = true; else mx = true; }
    chat_ui_title(f, r->path, color);
    snprintf(line, sizeof line, "%.1f GiB · %u layers, %u-%u run %u times (%zu per token) · %u experts per layer in %s",
             (double)r->m.g.file_size / 1073741824.0, c->layers, c->loop_start, c->loop_end - 1, c->loop_passes,
             r->m.n_steps, c->experts, nv && mx ? "NVFP4/MXFP8" : nv ? "NVFP4" : "MXFP8");
    chat_ui_row(f, color, "model", line);
    if (r->m.rounded) {                                       /* PICOFORGE_INK2_DENSE8: say that this is another model */
        snprintf(line, sizeof line, "dense matrices rounded to 8 bits (%.2f G weights): not the original model", (double)r->m.rounded_weights / 1e9);
        chat_ui_row(f, color, "weights", line);
    }
    if (r->use_cpu) snprintf(line, sizeof line, "not used (--cpu) · loaded in %.1f s", r->load_s);
    else {
        uint64_t used, budget;
        ink2_gpu_memory(r->gpu, &used, &budget);
        snprintf(line, sizeof line, "%.1f of %.1f GiB in use · all weights resident · loaded in %.1f s",
                 (double)used / 1073741824.0, (double)budget / 1073741824.0, r->load_s);
    }
    chat_ui_row(f, color, "GPU", line);
    chat_count(count, sizeof count, r->n_ctx);
    effort_text(r->effort, e, sizeof e);
    char drafts[16] = "off";
    if (r->spec) snprintf(drafts, sizeof drafts, r->draft < 0 ? "auto" : "%d", r->draft);
    snprintf(line, sizeof line, "context %s · DSpark drafts %s · thinking %s (effort %s%s) · power %d%% · prefill fp32, chunk %u",
             count, drafts, r->effort > 0 ? "on" : "off", e, r->show_think ? "" : ", hidden", r->power,
             r->use_cpu ? 1 : ink2_gpu_chunk(r->gpu));
    chat_ui_row(f, color, "session", line);
    chat_ui_sampling(f, color, &r->sampler);
    chat_ui_hints(f, color);
}

static void chat_reset(void *ctx) {
    Run *r = ctx;
    r->n = 0;
    empty_cache(r);
    dump_ids(r);
}

/* The template states the effort once, before the first user message. A change rewrites that
 * message, so the conversation stays and the next turn prefills it again. */
static void set_effort(Run *r, float effort) {
    float before = r->effort;
    if (effort > 0) r->on_effort = effort;
    r->effort = effort;
    if (!r->n || effort == before) return;
    int32_t *ids = NULL;
    size_t n = 0, cap = 0;
    effort_message(r, &ids, &n, &cap);
    size_t tail = r->effort_at + r->effort_len;
    if (r->n - r->effort_len + n > r->n_ctx) {
        fprintf(stderr, "picoforge: the context is full: the new effort starts with the next conversation\n");
    } else {
        memmove(r->ids + r->effort_at + n, r->ids + tail, (r->n - tail) * sizeof *ids);
        memcpy(r->ids + r->effort_at, ids, n * sizeof *ids);
        r->n = r->n - r->effort_len + n;
        r->effort_len = n;
        r->stale = true;
        dump_ids(r);
    }
    free(ids);
}

/* Off is effort 0, where the model may still reason a little: that part is hidden. */
static void chat_think(void *ctx, bool on) {
    Run *r = ctx;
    r->show_think = on;
    set_effort(r, on ? r->on_effort : 0.0f);
}

static void chat_power_changed(void *ctx) {
    Run *r = ctx;
    r->power_prefill = r->power_decode = 0;
}

/* A size that does not fit leaves the conversation as it was: its cache is filled again. */
static void chat_resize(void *ctx, uint32_t n) {
    Run *r = ctx;
    char err[256];
    if (open_engine(r, n, err, sizeof err)) {
        fprintf(stderr, "picoforge: %s\n", err);
        if (open_engine(r, r->n_ctx, err, sizeof err)) die("pf: %s", err);
        return;
    }
    int32_t *ids = realloc(r->ids, n * sizeof *ids);
    if (!ids) die("out of memory");
    r->ids = ids;
    r->n = 0;
    r->n_ctx = n;
    dump_ids(r);
    printf("Context %u tokens. New conversation.\n", n);
}

static bool chat_command(void *ctx, const char *cmd) {
    Run *r = ctx;
    if (strncmp(cmd, "/effort", 7) || (cmd[7] && cmd[7] != ' ')) return false;
    static const struct { const char *name; float value; } named[] = {
        {"none", 0}, {"minimal", .1f}, {"low", .2f}, {"medium", .7f}, {"high", .9f}, {"xhigh", .99f}, {"max", .99f}};
    const char *v = cmd + 7;
    while (*v == ' ') v++;
    char text[16], *end = NULL;
    float e = -1;
    for (size_t i = 0; i < sizeof named / sizeof *named; i++) if (!strcmp(v, named[i].name)) e = named[i].value;
    if (e < 0) { e = strtof(v, &end); if (end == v || *end) e = -1; }
    if (!*v) e = r->effort;
    if (!(e >= 0 && e <= 0.99f)) {
        fprintf(stderr, "picoforge: /effort needs 0..0.99, or none, minimal, low, medium, high, xhigh\n");
        return true;
    }
    if (*v) { if (e > 0) r->show_think = 1; set_effort(r, roundf(e * 100) / 100); }
    effort_text(r->effort, text, sizeof text);
    printf("Effort: %s.\n", text);
    return true;
}

static const char *default_metallib(const char *argv0) {
    const char *env = getenv("PICOFORGE_INK2_METALLIB");
    if (env) return env;
    if (!access("build/ink2/ink2.metallib", R_OK)) return "build/ink2/ink2.metallib";
    static char path[4096];
    const char *slash = strrchr(argv0, '/');
    snprintf(path, sizeof path, "%.*s/build/ink2/ink2.metallib", slash ? (int)(slash - argv0) : 1, slash ? argv0 : ".");
    return path;
}

/* --runs-jsonl: one line with the field names of qwen4's (src/qwen4_run.m), so that one benchmark
 * script reads both engines. decode_s starts after the first token, which the prefill produces. */
static void write_run(const Run *r, const ChatStats *s) {
    FILE *f = fopen(r->runs_path, "a");
    if (!f) die("cannot open %s", r->runs_path);
    fprintf(f, "{\"event\":\"done\",\"load_s\":%.9f,\"prefill_s\":%.9f,\"decode_s\":%.9f,\"prompt_tokens\":%zu,"
               "\"generated_tokens\":%zu,\"decode_tokens\":%zu,\"context\":%u,\"draft\":%d,\"draft_accepted\":%.4f}\n",
            r->load_s, s->prefill_s, s->decode_s, s->prefilled, s->generated, s->generated ? s->generated - 1 : 0,
            r->n_ctx, r->draft, s->accepted);
    if (fclose(f)) die("cannot write %s", r->runs_path);
}

int ink2_cli(int argc, char **argv) {
    if (argc < 3) die("pf: missing model path");
    Run r = {0};
    const char *path = argv[2], *prompt = NULL, *draft = getenv("PICOFORGE_INK2_DRAFT");
    float temp = 1.0f, top_p = 1.0f;          /* Thinking Machines' recommendation: T 1, top-p 1, no top-k */
    uint32_t top_k = QW4_SAMPLE_MAX_K;
    uint64_t seed = (uint64_t)time(NULL);
    r.n_ctx = 32768;
    r.effort = 0.9f;                          /* the template's default ("high") */
    r.show_think = 1;
    r.power = 100;
    r.path = path;
    r.metallib = default_metallib(argv[0]);
    for (int i = 3; i < argc; i++) {
        const char *o = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
#define VALUE() (v ? (i++, v) : (die("pf: missing value for %s", o), ""))
        if (!strcmp(o, "--chat")) prompt = VALUE();
        else if (!strcmp(o, "--context")) r.n_ctx = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--max-new")) r.max_new = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--effort")) r.effort = strtof(VALUE(), NULL);
        else if (!strcmp(o, "--temp")) temp = strtof(VALUE(), NULL);
        else if (!strcmp(o, "--top-p")) top_p = strtof(VALUE(), NULL);
        else if (!strcmp(o, "--top-k")) top_k = (uint32_t)strtoul(VALUE(), NULL, 10);
        else if (!strcmp(o, "--seed")) seed = strtoull(VALUE(), NULL, 10);
        else if (!strcmp(o, "--power")) r.power = atoi(VALUE());
        else if (!strcmp(o, "--token-ids")) r.ids_path = VALUE();
        else if (!strcmp(o, "--runs-jsonl")) r.runs_path = VALUE();
        else if (!strcmp(o, "--metallib")) r.metallib = VALUE();
        else if (!strcmp(o, "--think")) r.show_think = 1;
        else if (!strcmp(o, "--no-think")) r.show_think = 0;
        else if (!strcmp(o, "--cpu")) r.use_cpu = 1;
        else if (!strcmp(o, "--draft")) draft = VALUE();
        else if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            puts("Inkling 2 (inkling2_loop) options: -p TEXT  -c CTX  -n N  --effort 0..0.99  --temp T  --top-p P\n"
                 "  --top-k K  --seed S  --think / --no-think (show or hide the reasoning)  --power 1..100  --cpu\n"
                 "  --draft auto|0..7 (speculative decoding with MODEL.dspark: the same text; default auto, 0 turns it off)\n"
                 "  --metallib FILE  --token-ids FILE  --runs-jsonl FILE (with -p: the timings of the answer)\n"
                 "Without -p, the chat (/help inside).");
            return 0;
        } else die("pf: option %s is not supported for Inkling 2 models (pf -m ink -h)", o);
#undef VALUE
    }
    if (!(r.effort >= 0 && r.effort <= 0.99f)) die("pf: --effort must be in 0..0.99");
    if (r.power < 1 || r.power > 100) die("pf: --power must be in 1..100");
    if (r.n_ctx < 64) die("pf: context too small");
    r.draft_asked = draft && *draft;
    if ((r.draft = ink2_spec_depth(draft)) < -1) die("pf: --draft must be auto or 0..%d", INK2_SPEC_MAX);
    r.on_effort = r.effort > 0 ? r.effort : 0.9f;
    if (prompt && !r.max_new) r.max_new = 8192;             /* the chat: until it stops or the context is full */
    if (!prompt && isatty(STDIN_FILENO) && isatty(STDERR_FILENO)) fprintf(stderr, "loading %s ...\n", path);
    char err[256];
    double t0 = qw4_now();
    if (ink2_model_open(path, &r.m, err, sizeof err)) die("%s", err);
    if (r.n_ctx > r.m.c.context) die("pf: the model's context is %u tokens", r.m.c.context);
    if (ink2_tokenizer_load(&r.m.g, &r.tok, err, sizeof err)) die("%s", err);
    qw4_sampler_init(&r.sampler, temp, top_k, top_p, 0.0f, seed ? seed : 1);
    r.logits = malloc(r.m.c.vocab_unpadded * sizeof *r.logits);
    r.ids = malloc(r.n_ctx * sizeof *r.ids);
    if (!r.logits || !r.ids) die("out of memory");
    struct { int32_t *dst; const char *text; } specials[] = {
        {&r.id_user, "<|message_user|>"}, {&r.id_model, "<|message_model|>"}, {&r.id_system, "<|message_system|>"},
        {&r.id_text, "<|content_text|>"}, {&r.id_think, "<|content_thinking|>"}, {&r.id_end, "<|end_message|>"},
        {&r.id_stop, "<|content_model_end_sampling|>"}};
    for (size_t i = 0; i < sizeof specials / sizeof *specials; i++)
        if ((*specials[i].dst = ink2_special_id(r.tok, specials[i].text)) < 0) die("pf: the tokenizer has no %s", specials[i].text);
    if (open_engine(&r, r.n_ctx, err, sizeof err)) die("pf: %s", err);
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
            if (r.runs_path) write_run(&r, &s);
        } else rc = 1;
    } else {
        chat_loop(&(ChatEngine){.ctx = &r, .min_context = 64, .max_context = r.m.c.context, .power = &r.power,
            .summary = chat_summary, .message = chat_message, .think = chat_think, .reset = chat_reset,
            .resize = chat_resize, .power_changed = chat_power_changed, .command = chat_command,
            .help = "  /effort [E]    Reasoning effort 0..0.99, or none to xhigh (the next reply rereads the chat)."});
    }
    ink2_spec_close(r.spec);
    ink2_gpu_close(r.gpu);
    ink2_state_free(&r.cpu, &r.m);
    ink2_tokenizer_free(r.tok);
    ink2_model_close(&r.m);
    free(r.logits);
    free(r.ids);
    return rc;
}
