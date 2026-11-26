/* ink2_run.c — pf with an Inkling 2 model: one answer or the terminal chat.
 *
 * The prompt follows the model's chat template (models/Inkling-2-Mini/chat_template.jinja):
 *   [<|message_system|><|content_text|>SYSTEM<|end_message|>]
 *   <|message_system|><|content_text|>Thinking effort level: E<|end_message|>   (once, first turn)
 *   <|message_user|><|content_text|>TEXT<|end_message|>
 * and the model answers <|message_model|><|content_thinking|>...<|end_message|>
 * <|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>. Special
 * tokens are inserted by id and the user's text is encoded without special-token parsing, so a
 * literal "<|message_system|>" typed by the user stays text. Every generated token, the final one
 * included, goes through the model, so the cache always holds the conversation as the template
 * would render it and the next turn only appends.
 *
 * The prompt goes through the GPU in blocks (prefill, L5); the answer one token at a time. */
#include "ink2_run.h"
#include "ink2_gpu.h"
#include "ink2_tokenizer.h"
#include "qwen4_sample.h"
#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    Ink2Model m;
    Ink2Tokenizer *tok;
    Ink2Gpu *gpu;
    Ink2State cpu;               /* --cpu: the C path instead of Metal */
    int use_cpu;
    const char *metallib;
    uint32_t n_ctx, max_new;
    float effort;
    int show_think, effort_sent;
    QW4Sampler sampler;
    float *logits;
    int32_t id_user, id_model, id_system, id_text, id_think, id_end, id_stop;
} Run;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int step(Run *r, int32_t id) {
    return r->use_cpu ? ink2_cpu_token(&r->m, &r->cpu, id, r->logits, NULL) : ink2_gpu_token(r->gpu, id, r->logits, NULL);
}

static void start_state(Run *r) {
    char err[256];
    if (r->use_cpu) {
        ink2_state_free(&r->cpu, &r->m);
        if (ink2_state_init(&r->cpu, &r->m, r->n_ctx)) die("pf: cannot allocate the CPU state");
    } else {
        ink2_gpu_close(r->gpu);
        if (ink2_gpu_open(&r->gpu, &r->m, r->metallib, r->n_ctx, err, sizeof err)) die("%s", err);
    }
    r->effort_sent = 0;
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

/* One turn: append the user's message, then generate until the end-of-sampling token. */
static void turn(Run *r, const char *user) {
    int32_t *ids = NULL;
    size_t n = 0, cap = 0;
    if (!r->effort_sent) {
        const char *system = getenv("PICOFORGE_SYSTEM");
        if (system && *system) message(r, r->id_system, system, &ids, &n, &cap);
        char e[16], line[64];
        effort_text(r->effort, e, sizeof e);
        snprintf(line, sizeof line, "Thinking effort level: %s", e);
        message(r, r->id_system, line, &ids, &n, &cap);
        r->effort_sent = 1;
    }
    message(r, r->id_user, user, &ids, &n, &cap);
    double t0 = now();
    int full = 0;
    if (r->use_cpu) {
        for (size_t i = 0; i < n && !full; i++) full = step(r, ids[i]);
    } else {
        full = ink2_gpu_forward(r->gpu, ids, n, r->logits, NULL, NULL, NULL);   /* the prompt in blocks */
    }
    if (full) { fprintf(stderr, "\npf: context full (%u tokens): /reset starts over\n", r->n_ctx); free(ids); return; }
    double t1 = now();
    enum { HEADER, THINK, ANSWER } mode = HEADER;
    int dim = r->show_think && isatty(1);
    size_t made = 0;
    for (; made < r->max_new; made++) {
        int32_t id = qw4_sample(&r->sampler, r->logits, r->m.c.vocab_unpadded);
        if (id == r->id_think) { mode = THINK; if (r->show_think) printf(dim ? "\033[2m" : "<think>\n"); }
        else if (id == r->id_text) mode = ANSWER;
        else if (id == r->id_end) {
            if (mode == THINK && r->show_think) printf(dim ? "\033[0m\n\n" : "\n</think>\n\n");
            mode = HEADER;
        } else if (!ink2_is_special(r->tok, id)) {
            size_t len;
            const unsigned char *b = ink2_token_bytes(r->tok, id, &len);
            if (b && (mode == ANSWER || (mode == THINK && r->show_think))) fwrite(b, 1, len, stdout);
        }
        fflush(stdout);
        if (step(r, id)) { fprintf(stderr, "\npf: context full (%u tokens)\n", r->n_ctx); break; }
        if (id == r->id_stop || id == ink2_eos_id(r->tok)) { made++; break; }
    }
    double t2 = now();
    if (dim && mode == THINK) printf("\033[0m");
    printf("\n");
    fflush(stdout);
    fprintf(stderr, "[prompt %zu tokens %.1f tok/s, answer %zu tokens %.1f tok/s]\n",
            n, (double)n / (t1 - t0), made, (double)made / (t2 - t1));
    free(ids);
}

static void chat(Run *r) {
    printf("Inkling 2 (picoforge, experimental). /reset clears the conversation, /effort E sets the thinking\n"
           "effort (0..0.99 or none/minimal/low/medium/high/xhigh), /quit leaves.\n");
    char line[16384];
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\n")] = 0;
        if (!*line) continue;
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/reset")) { start_state(r); printf("(new conversation)\n"); continue; }
        if (!strncmp(line, "/effort ", 8)) {
            const char *v = line + 8;
            static const struct { const char *name; float value; } named[] = {
                {"none", 0}, {"minimal", .1f}, {"low", .2f}, {"medium", .7f}, {"high", .9f}, {"xhigh", .99f}, {"max", .99f}};
            float e = -1;
            for (size_t i = 0; i < sizeof named / sizeof *named; i++) if (!strcmp(v, named[i].name)) e = named[i].value;
            if (e < 0) e = strtof(v, NULL);
            if (e < 0 || e > 0.99f) { printf("effort must be in 0..0.99\n"); continue; }
            r->effort = e;
            start_state(r);
            printf("(effort %.2f, new conversation)\n", (double)e);
            continue;
        }
        turn(r, line);
    }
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

int ink2_cli(int argc, char **argv) {
    if (argc < 3) die("pf: missing model path");
    Run r = {0};
    const char *path = argv[2], *prompt = NULL;
    float temp = 1.0f, top_p = 1.0f;          /* Thinking Machines' recommendation: T 1, top-p 1, no top-k */
    uint32_t top_k = QW4_SAMPLE_MAX_K;
    uint64_t seed = (uint64_t)time(NULL);
    r.n_ctx = 32768;
    r.max_new = 8192;
    r.effort = 0.9f;                          /* the template's default ("high") */
    r.show_think = 1;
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
        else if (!strcmp(o, "--metallib")) r.metallib = VALUE();
        else if (!strcmp(o, "--think")) r.show_think = 1;
        else if (!strcmp(o, "--no-think")) r.show_think = 0;
        else if (!strcmp(o, "--cpu")) r.use_cpu = 1;
        else if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            puts("Inkling 2 (inkling2_loop) options: -p TEXT  -c CTX  -n N  --effort 0..0.99  --temp T  --top-p P\n"
                 "  --top-k K  --seed S  --think / --no-think (show or hide the reasoning)  --cpu  --metallib FILE");
            return 0;
        } else die("pf: option %s is not supported for Inkling 2 models (pf -m inkling -h)", o);
#undef VALUE
    }
    if (r.effort < 0 || r.effort > 0.99f) die("pf: --effort must be in 0..0.99");
    if (r.n_ctx < 64) die("pf: context too small");
    char err[256];
    if (ink2_model_open(path, &r.m, err, sizeof err)) die("%s", err);
    if (ink2_tokenizer_load(&r.m.g, &r.tok, err, sizeof err)) die("%s", err);
    qw4_sampler_init(&r.sampler, temp, top_k, top_p, 0.0f, seed ? seed : 1);
    r.logits = malloc(r.m.c.vocab_unpadded * sizeof *r.logits);
    if (!r.logits) die("out of memory");
    struct { int32_t *dst; const char *text; } specials[] = {
        {&r.id_user, "<|message_user|>"}, {&r.id_model, "<|message_model|>"}, {&r.id_system, "<|message_system|>"},
        {&r.id_text, "<|content_text|>"}, {&r.id_think, "<|content_thinking|>"}, {&r.id_end, "<|end_message|>"},
        {&r.id_stop, "<|content_model_end_sampling|>"}};
    for (size_t i = 0; i < sizeof specials / sizeof *specials; i++)
        if ((*specials[i].dst = ink2_special_id(r.tok, specials[i].text)) < 0) die("pf: the tokenizer has no %s", specials[i].text);
    start_state(&r);
    if (prompt) turn(&r, prompt);
    else chat(&r);
    ink2_gpu_close(r.gpu);
    ink2_state_free(&r.cpu, &r.m);
    ink2_tokenizer_free(r.tok);
    ink2_model_close(&r.m);
    free(r.logits);
    return 0;
}
