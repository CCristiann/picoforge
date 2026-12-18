/* pf_m5.c — the Mistral 5 backend of pf_session and pf-server; see pf_m5.h and pf_backend.h. */
#include "pf_m5.h"
#include "pf_ink.h"              /* pf_ink_reply_key: what a reply says, the same for every template */
#include "common.h"
#include "m5_decode.h"
#include "m5_gpu.h"
#include "m5_tokenizer.h"
#include "pf_json.h"
#include "qwen4_sample.h"

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { S_BOS, S_EOS, S_INST, S_INST_END, S_SYS, S_SYS_END, S_SET, S_SET_END, S_THINK, S_THINK_END, S_TOOLS,
       S_TOOLS_END, S_CALLS, S_ARGS, S_RESULTS, S_RESULTS_END, S_COUNT };
static const char *const SPECIAL[S_COUNT] = {
    "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    "[THINK]", "[/THINK]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]"};

struct PfM5 {
    M5Model m;
    M5Tokenizer *tok;
    M5Gpu *gpu;
    M5Decoder dec;
    QW4Sampler sampler;
    int32_t id[S_COUNT];
    bool thinking;               /* the last render's: render_after's prompt ends the same way */
};

extern volatile sig_atomic_t qw4_stopped;

static double clock_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

bool pf_m5_detect(const char *model_path) {
    Gguf g;
    gguf_open(model_path, &g);
    bool yes = !strcmp(g.architecture, "nemochonk");
    gguf_close(&g);
    return yes;
}

/* build/m5/m5.metallib next to picoforge.metallib, else src/m5.metal there (compiled at open) */
static const char *kernels_path(const char *qwen4_metallib, char *out, size_t cap) {
    const char *env = getenv("PICOFORGE_M5_KERNELS");
    if (env) return env;
    const char *slash = qwen4_metallib ? strrchr(qwen4_metallib, '/') : NULL;
    const int dir = slash ? (int)(slash - qwen4_metallib) : 1;
    const char *base = slash ? qwen4_metallib : ".";
    snprintf(out, cap, "%.*s/build/m5/m5.metallib", dir, base);
    if (!access(out, R_OK)) return out;
    snprintf(out, cap, "%.*s/src/m5.metal", dir, base);
    return out;
}

/* Mistral's defaults for Mistral 5: temperature 0.7, top-p 0.95, min-p 0.005; 0 stays greedy */
static void sampler_set(PfM5 *k, float t, float top_p, int top_k, float min_p) {
    qw4_sampler_init(&k->sampler, t, top_k < 0 ? QW4_SAMPLE_MAX_K : (uint32_t)top_k, top_p, min_p,
                     (uint64_t)time(NULL) ^ arc4random());
}

PfM5 *pf_m5_open(const char *model_path, const char *qwen4_metallib, uint32_t context, float temperature, bool mtp) {
    PfM5 *k = calloc(1, sizeof *k);
    char err[512], lib[4096];
    if (!k) die("out of memory");
    if (m5_model_open(model_path, &k->m, err, sizeof err)) die("%s", err);
    if (m5_tokenizer_load(&k->m.g, &k->tok, err, sizeof err)) die("%s", err);
    if (context > k->m.c.ctx) die("a context of %u exceeds the model's %u positions", context, k->m.c.ctx);
    if (m5_gpu_open(&k->gpu, &k->m, kernels_path(qwen4_metallib, lib, sizeof lib), context, 0, err, sizeof err)) die("%s", err);
    m5_decoder_init(&k->dec, k->gpu, &k->m, mtp ? 3 : 0, 0);
    if (temperature > 0) sampler_set(k, 0.7f, 0.95f, -1, 0.005f);
    else sampler_set(k, 0, 1, -1, 0);
    for (int i = 0; i < S_COUNT; i++)
        if ((k->id[i] = m5_special_id(k->tok, SPECIAL[i])) < 0) die("Mistral 5 tokenizer: no %s", SPECIAL[i]);
    return k;
}

static void be_close(void *ctx) {
    PfM5 *k = ctx;
    if (!k) return;
    m5_decoder_free(&k->dec);
    m5_gpu_close(k->gpu);
    m5_tokenizer_free(k->tok);
    m5_model_close(&k->m);
    free(k);
}

static void be_reset(void *ctx) { m5_gpu_reset(((PfM5 *)ctx)->gpu); }

/* ------------------------------------------------------------ JSON as Python's json.dumps */

static void py_string(Buf *b, const uint8_t *s, size_t n) {
    buf_str(b, "\"");
    for (size_t i = 0; i < n; i++) {
        unsigned char c = s[i];
        if (c == '"' || c == '\\') buf_fmt(b, "\\%c", c);
        else if (c == '\n') buf_str(b, "\\n");
        else if (c == '\r') buf_str(b, "\\r");
        else if (c == '\t') buf_str(b, "\\t");
        else if (c == '\b') buf_str(b, "\\b");
        else if (c == '\f') buf_str(b, "\\f");
        else if (c < 0x20) buf_fmt(b, "\\u%04x", c);
        else buf_add(b, &s[i], 1);
    }
    buf_str(b, "\"");
}

/* Python's repr of a float: the shortest that reads back, with a ".0" when integral. */
static void py_float(Buf *b, double v) {
    char t[40];
    if (isnan(v)) { buf_str(b, "NaN"); return; }
    if (isinf(v)) { buf_str(b, v > 0 ? "Infinity" : "-Infinity"); return; }
    for (int p = 1; p <= 17; p++) {
        snprintf(t, sizeof t, "%.*g", p, v);
        if (strtod(t, NULL) == v) break;
    }
    buf_str(b, t);
    if (!strpbrk(t, ".e")) buf_str(b, ".0");
}

static void py_value(Buf *b, const Qwen4Json *v) {
    switch (v->kind) {
    case QW4_JSON_NULL: buf_str(b, "null"); break;
    case QW4_JSON_BOOL: buf_str(b, v->as.boolean ? "true" : "false"); break;
    case QW4_JSON_INT: buf_fmt(b, "%lld", (long long)v->as.integer); break;
    case QW4_JSON_FLOAT: py_float(b, v->as.number); break;
    case QW4_JSON_STRING: py_string(b, v->as.string.data, v->as.string.len); break;
    case QW4_JSON_ARRAY:
        buf_str(b, "[");
        for (size_t i = 0; i < v->as.array.count; i++) { if (i) buf_str(b, ", "); py_value(b, &v->as.array.items[i]); }
        buf_str(b, "]");
        break;
    case QW4_JSON_OBJECT:
        buf_str(b, "{");
        for (size_t i = 0; i < v->as.object.count; i++) {
            if (i) buf_str(b, ", ");
            py_string(b, v->as.object.items[i].key.data, v->as.object.items[i].key.len);
            buf_str(b, ": ");
            py_value(b, v->as.object.items[i].value);
        }
        buf_str(b, "}");
        break;
    }
}

static const Qwen4Json *member(const Qwen4Json *o, const char *key) {
    return o && o->kind == QW4_JSON_OBJECT ? pf_json_get(o, key) : NULL;
}

/* [{"type": "function", "function": {"name": .., "description": .., "parameters": ..}}, ...] */
static void tools_json(const Qwen4Json *tools, Buf *b) {
    buf_str(b, "[");
    for (size_t i = 0, n = 0; i < tools->as.array.count; i++) {
        const Qwen4Json *t = &tools->as.array.items[i], *fn = member(t, "function") ? member(t, "function") : t;
        const Qwen4Json *name = member(fn, "name"), *desc = member(fn, "description"), *params = member(fn, "parameters");
        if (!name || name->kind != QW4_JSON_STRING) continue;
        buf_str(b, n++ ? ", " : "");
        buf_str(b, "{\"type\": \"function\", \"function\": {\"name\": ");
        py_value(b, name);
        buf_str(b, ", \"description\": ");
        if (desc) py_value(b, desc); else buf_str(b, "\"\"");
        buf_str(b, ", \"parameters\": ");
        if (params) py_value(b, params); else buf_str(b, "{}");
        buf_str(b, "}}");
    }
    buf_str(b, "]");
}

/* ------------------------------------------------------------ rendering */

typedef struct { int32_t *ids; size_t n, cap; bool full; } Ids;

static void put(Ids *o, int32_t id) {
    if (o->n >= o->cap) { o->full = true; return; }
    o->ids[o->n++] = id;
}

static void text(PfM5 *k, Ids *o, const char *s, size_t len) {
    if (o->full || !len) return;
    long got = m5_encode(k->tok, s, len, 0, o->ids + o->n, o->cap - o->n);
    if (got < 0) { o->full = true; return; }
    o->n += (size_t)got;
}

static void wrap(PfM5 *k, Ids *o, int open, const char *s, size_t len, int close) {
    put(o, k->id[open]);
    text(k, o, s, len);
    put(o, k->id[close]);
}

static const char *str(const Qwen4Json *v, size_t *n) {
    if (!v || v->kind != QW4_JSON_STRING) { *n = 0; return ""; }
    *n = v->as.string.len;
    return (const char *)v->as.string.data;
}

/* Before the first user message: the tools, then the reasoning effort. Without it, or with null or
 * "low", the model still reasons; "none" makes it answer at once (bench/m5/server_20261218). */
static void preamble(PfM5 *k, Ids *o, const Qwen4Json *tools, bool thinking) {
    if (tools && tools->kind == QW4_JSON_ARRAY && tools->as.array.count) {
        Buf b = {0};
        tools_json(tools, &b);
        wrap(k, o, S_TOOLS, b.p, b.n, S_TOOLS_END);
        buf_free(&b);
    }
    const char *set = thinking ? "{\"reasoning_effort\": \"high\"}" : "{\"reasoning_effort\": \"none\"}";
    wrap(k, o, S_SET, set, strlen(set), S_SET_END);
}

/* A reply that was cut does not end with </s>: close it as the template would. */
static void close_reply(PfM5 *k, Ids *o, int32_t last) {
    if (last != k->id[S_EOS]) put(o, k->id[S_EOS]);
}

static bool has_inst(const PfM5 *k, const int32_t *ids, size_t n) {
    for (size_t i = 0; i < n; i++) if (ids[i] == k->id[S_INST]) return true;
    return false;
}

/* One normalized assistant message: [THINK]R[/THINK] content [TOOL_CALLS]NAME[ARGS]{json}... </s> */
static void assistant(PfM5 *k, Ids *o, const Qwen4Json *m) {
    size_t rn, cn;
    const char *r = str(pf_json_get(m, "reasoning_content"), &rn), *c = str(pf_json_get(m, "content"), &cn);
    if (rn) wrap(k, o, S_THINK, r, rn, S_THINK_END);
    text(k, o, c, cn);
    const Qwen4Json *calls = pf_json_get(m, "tool_calls");
    for (size_t i = 0; calls && calls->kind == QW4_JSON_ARRAY && i < calls->as.array.count; i++) {
        const Qwen4Json *fn = pf_json_get(&calls->as.array.items[i], "function"), *args = pf_json_get(fn, "arguments");
        size_t nn;
        const char *name = str(pf_json_get(fn, "name"), &nn);
        put(o, k->id[S_CALLS]);
        text(k, o, name, nn);
        put(o, k->id[S_ARGS]);
        Buf b = {0};
        if (args && args->kind == QW4_JSON_STRING) buf_add(&b, args->as.string.data, args->as.string.len);
        else if (args) py_value(&b, args);
        else buf_str(&b, "{}");
        text(k, o, b.p, b.n);
        buf_free(&b);
    }
    put(o, k->id[S_EOS]);
}

/* messages[from..to) after what o holds; `due`: the preamble still has to come before a user message. */
static void render_list(PfM5 *k, Ids *o, const Qwen4Json *msgs, size_t from, size_t to, const Qwen4Json *tools,
                        bool thinking, bool due) {
    for (size_t i = from; i < to; i++) {
        const Qwen4Json *m = &msgs->as.array.items[i], *role = pf_json_get(m, "role");
        size_t cn;
        const char *c = str(pf_json_get(m, "content"), &cn);
        if (pf_json_is(role, "system")) wrap(k, o, S_SYS, c, cn, S_SYS_END);
        else if (pf_json_is(role, "assistant")) assistant(k, o, m);
        else if (pf_json_is(role, "tool")) wrap(k, o, S_RESULTS, c, cn, S_RESULTS_END);
        else {
            if (due) { preamble(k, o, tools, thinking); due = false; }
            wrap(k, o, S_INST, c, cn, S_INST_END);
        }
    }
    if (thinking) put(o, k->id[S_THINK]);         /* the reply starts in its reasoning */
}

static size_t be_render(void *ctx, const Qwen4Json *messages, const Qwen4Json *tools, bool thinking, int32_t *out, size_t cap) {
    PfM5 *k = ctx;
    Ids o = {out, 0, cap, false};
    k->thinking = thinking;
    put(&o, k->id[S_BOS]);
    render_list(k, &o, messages, 0, messages->as.array.count, tools, thinking, true);
    return o.full ? 0 : o.n;
}

static size_t be_render_after(void *ctx, const Qwen4Json *messages, size_t at, int32_t *out, size_t n, size_t cap) {
    PfM5 *k = ctx;
    Ids o = {out, n, cap, false};
    close_reply(k, &o, n ? out[n - 1] : -1);
    render_list(k, &o, messages, at + 1, messages->as.array.count, NULL, k->thinking, !has_inst(k, out, n));
    return o.full ? 0 : o.n;
}

static size_t be_render_reply(void *ctx, const Qwen4Json *message, int32_t *out, size_t cap) {
    Ids o = {out, 0, cap, false};
    assistant(ctx, &o, message);
    return o.full ? 0 : o.n;
}

/* pf-agent: the turn's messages after the transcript */
static size_t be_append(void *ctx, PfSession *s, const PfMsg *msgs, size_t n) {
    PfM5 *k = ctx;
    Ids o = {s->ids + s->n, 0, s->run.capacity - s->n, false};
    bool due = !has_inst(k, s->ids, s->n);
    if (s->n) close_reply(k, &o, s->ids[s->n - 1]);
    else {
        put(&o, k->id[S_BOS]);
        if (s->system && *s->system) wrap(k, &o, S_SYS, s->system, strlen(s->system), S_SYS_END);
    }
    for (size_t i = 0; i < n; i++) {
        const PfMsg *m = &msgs[i];
        if (!strcmp(m->role, "system")) wrap(k, &o, S_SYS, m->content, strlen(m->content), S_SYS_END);
        else if (!strcmp(m->role, "tool")) wrap(k, &o, S_RESULTS, m->content, strlen(m->content), S_RESULTS_END);
        else if (!strcmp(m->role, "assistant")) { text(k, &o, m->content, strlen(m->content)); put(&o, k->id[S_EOS]); }
        else {
            if (due) { preamble(k, &o, s->has_tools ? &s->tools : NULL, s->thinking); due = false; }
            wrap(k, &o, S_INST, m->content, strlen(m->content), S_INST_END);
        }
    }
    if (s->thinking) put(&o, k->id[S_THINK]);
    if (o.full) {
        if (s->note) s->note(s->note_ctx, "the context is full: /reset, or restart with a larger -c\n");
        return 0;
    }
    return o.n;
}

/* ------------------------------------------------------------ generation -> canonical text */

typedef struct {
    PfM5 *k;
    PfTextFn text; PfProgressFn progress; void *ctx;
    size_t prompt;               /* tokens of this prompt (progress) */
    Buf out, name, call;         /* the reply; a tool call's name and arguments while they arrive */
    enum { THINK, TEXT, NAME, ARGS } mode;
    bool thinking, think_closed; /* the canonical reply is REASONING</think>ANSWER when reasoning */
    size_t made;
} Conv;

static void emit(Conv *c, const char *s, size_t n) {
    buf_add(&c->out, s, n);
    if (c->text) c->text(c->ctx, (const uint8_t *)s, n);
}
static void emits(Conv *c, const char *s) { emit(c, s, strlen(s)); }

static void close_think(Conv *c) {
    if (c->thinking && !c->think_closed) emits(c, "\n</think>\n\n");
    c->think_closed = true;
}

/* NAME + {json} -> <tool_call><function=NAME><parameter=K>V</parameter>...</function></tool_call> */
static void finish_call(Conv *c) {
    PfArena arena = {0};
    char err[128];
    Qwen4Json *args = pf_json_parse(&arena, c->call.p ? c->call.p : "", c->call.n, err, sizeof err);
    Buf b = {0};
    buf_str(&b, "<tool_call>\n<function=");
    buf_add(&b, c->name.p ? c->name.p : "", c->name.n);
    buf_str(&b, ">\n");
    for (size_t i = 0; args && args->kind == QW4_JSON_OBJECT && i < args->as.object.count; i++) {
        const Qwen4JsonMember *m = &args->as.object.items[i];
        buf_str(&b, "<parameter=");
        buf_add(&b, m->key.data, m->key.len);
        buf_str(&b, ">\n");
        if (m->value->kind == QW4_JSON_STRING) buf_add(&b, m->value->as.string.data, m->value->as.string.len);
        else py_value(&b, m->value);
        buf_str(&b, "\n</parameter>\n");
    }
    buf_str(&b, "</function>\n</tool_call>\n");
    emit(c, b.p, b.n);
    buf_free(&b);
    pf_arena_free(&arena);
    c->name.n = c->call.n = 0;
}

static void convert(Conv *c, int32_t id) {
    const PfM5 *k = c->k;
    if (id == k->id[S_THINK]) { c->mode = THINK; return; }
    if (id == k->id[S_THINK_END]) { close_think(c); c->mode = TEXT; return; }
    if (id == k->id[S_CALLS]) {
        if (c->mode == ARGS) finish_call(c);
        close_think(c);
        c->mode = NAME;
        c->name.n = 0;
        return;
    }
    if (id == k->id[S_ARGS]) { c->mode = ARGS; c->call.n = 0; return; }
    if (id == k->id[S_EOS]) { if (c->mode == ARGS) finish_call(c); c->mode = TEXT; return; }
    if (m5_is_control(k->tok, id)) return;
    size_t len;
    const unsigned char *b = m5_token_bytes(k->tok, id, &len);
    if (!b) return;
    if (c->mode == NAME) buf_add(&c->name, b, len);
    else if (c->mode == ARGS) buf_add(&c->call, b, len);
    else if (c->mode == THINK) { if (c->thinking && !c->think_closed) emit(c, (const char *)b, len); }
    else { close_think(c); emit(c, (const char *)b, len); }
}

static bool on_token(void *ctx, int32_t id) {
    Conv *c = ctx;
    convert(c, id);
    c->made++;
    if (c->progress) c->progress(c->ctx, c->prompt, c->prompt, c->made);
    return id == c->k->id[S_EOS];
}

/* ids[held..total) into the GPU state in commands of m5_gpu_chunk tokens (a stop takes effect between two), the last
 * one's logits into the decoder; false if stopped or failed (then the state starts over). */
static bool prefill(PfM5 *k, const int32_t *ids, size_t held, size_t total, bool logits, PfProgressFn progress, void *ctx,
                    size_t *done) {
    char err[256];
    for (*done = 0; held + *done < total && !qw4_stopped;) {
        const size_t left = total - held - *done, chunk = m5_gpu_chunk(k->gpu), n = left < chunk ? left : chunk;
        int32_t greedy;
        m5_gpu_prefill_continues(k->gpu, n < left);
        if (m5_gpu_prefill(k->gpu, ids + held + *done, (uint32_t)n, logits && n == left ? k->dec.logits : NULL, &greedy,
                           err, sizeof err)) {
            fprintf(stderr, "mistral 5: the prefill failed: %s\n", err);
            m5_gpu_reset(k->gpu);
            return false;
        }
        *done += n;
        if (progress) progress(ctx, *done, total - held, 0);
    }
    return !qw4_stopped;
}

/* Where the state is: behind `held` it catches up from there, past it it starts over. */
static size_t catch_up(PfM5 *k, size_t held) {
    size_t at = m5_gpu_pos(k->gpu);
    if (at <= held) return at;
    m5_gpu_reset(k->gpu);
    return 0;
}

static size_t generate(PfM5 *k, int32_t *ids, size_t held, size_t total, size_t limit, bool thinking, PfTextFn text,
                       PfProgressFn progress, void *ctx, PfReplyStats *stats, Buf *reply) {
    *stats = (PfReplyStats){0};
    double t0 = clock_s();
    size_t done;
    bool ready = total > held && prefill(k, ids, held, total, true, progress, ctx, &done);
    if (total <= held) done = 0;
    double t1 = clock_s();
    stats->prefilled = done;
    stats->prefill_s = t1 - t0;
    *reply = (Buf){0};
    if (!ready) { stats->cancelled = qw4_stopped; stats->length = !qw4_stopped; return 0; }
    Conv c = {k, text, progress, ctx, total - held, {0}, {0}, {0}, thinking ? THINK : TEXT, thinking, false, 0};
    size_t decoded = 0, made = limit ? m5_decode(&k->dec, &k->sampler, ids + total, limit, &(M5Emit){on_token, NULL, &c}, &decoded) : 0;
    if (c.mode == ARGS) finish_call(&c);                /* cut inside a tool call */
    if (c.mode == THINK) close_think(&c);               /* cut inside the reasoning */
    stats->generated = made;
    stats->decode_s = clock_s() - t1;
    stats->cancelled = qw4_stopped && (!made || ids[total + made - 1] != k->id[S_EOS]);
    stats->length = !stats->cancelled && made == limit && ids[total + made - 1] != k->id[S_EOS];
    buf_free(&c.name);
    buf_free(&c.call);
    *reply = c.out;
    return made;
}

static char *be_reply(void *ctx, PfSession *s, size_t added, const PfStream *stream, PfReplyStats *stats) {
    PfM5 *k = ctx;
    PfReplyStats none;
    if (!stats) stats = &none;
    size_t total = s->n + added, held = catch_up(k, s->n);
    size_t room = s->run.capacity - total, limit = s->max_new && s->max_new < room ? s->max_new : room;
    Buf out;
    size_t made = generate(k, s->ids, held, total, limit, s->thinking, stream ? stream->text : NULL,
                           stream ? stream->progress : NULL, stream ? stream->ctx : NULL, stats, &out);
    s->n = total + made;
    if (stats->cancelled && !made) { buf_free(&out); return NULL; }
    char *reply = strdup(out.p ? out.p : "");
    buf_free(&out);
    return reply;
}

/* ------------------------------------------------------------ the rest of the table */

static size_t be_position(const void *ctx) { return m5_gpu_pos(((const PfM5 *)ctx)->gpu); }
static int be_state_write(void *ctx, FILE *f) { return m5_gpu_state_write(((PfM5 *)ctx)->gpu, f); }
static int be_state_read(void *ctx, FILE *f) { return m5_gpu_state_read(((PfM5 *)ctx)->gpu, f); }

static void be_sampler(void *ctx, float t, float top_p, int top_k, float min_p) {
    sampler_set(ctx, t < 0 ? 0.7f : t > 10 ? 10 : t, top_p <= 0 ? 0.95f : top_p > 1 ? 1 : top_p, top_k,
                min_p < 0 ? 0.005f : min_p);
}

static bool be_prefill(void *ctx, const int32_t *ids, size_t held, size_t upto, PfProgressFn progress, void *pctx, size_t *done) {
    PfM5 *k = ctx;
    return prefill(k, ids, catch_up(k, held), upto, false, progress, pctx, done);
}

static size_t be_generate(void *ctx, int32_t *ids, size_t held, size_t total, size_t limit, bool thinking, PfTextFn text,
                          PfProgressFn progress, void *pctx, PfReplyStats *stats) {
    PfM5 *k = ctx;
    Buf out;
    size_t made = generate(k, ids, catch_up(k, held), total, limit, thinking, text, progress, pctx, stats, &out);
    buf_free(&out);
    return made;
}

static size_t be_system_end(const void *ctx, const int32_t *ids, size_t n) {
    const PfM5 *k = ctx;
    for (size_t i = 0; i < n; i++) if (ids[i] == k->id[S_INST]) return i;
    return 0;
}

static const char *be_token_text(const void *ctx, int32_t id, size_t *len) {
    const PfM5 *k = ctx;
    *len = 0;
    const unsigned char *b = m5_token_bytes(k->tok, id, len);
    return b ? (const char *)b : "";
}

static uint64_t be_model_id(const void *ctx) {
    const Gguf *g = &((const PfM5 *)ctx)->m.g;
    return fnv1a(g->header, g->data_offset < g->header_size ? g->data_offset : g->header_size);
}

const PfBackend pf_m5_backend = {"Mistral 5", be_close, be_reset, be_append, be_reply, be_render, be_position,
    be_state_write, be_state_read, be_sampler, be_prefill, be_generate, be_system_end, be_token_text, be_render_reply,
    be_render_after, pf_ink_reply_key, be_model_id};
