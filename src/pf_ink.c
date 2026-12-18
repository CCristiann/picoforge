/* pf_ink.c — the Inkling 2 backend of pf_session; see pf_ink.h.
 *
 * Template (models/Inkling-2-Mini/chat_template.jinja), as token pieces:
 *   tools:      <|message_system|> "tool_declare" <|content_xml|> JSON <|end_message|>   (first turn)
 *   system:     <|message_system|><|content_text|> TEXT <|end_message|>
 *   effort:     <|message_system|><|content_text|> "Thinking effort level: E" <|end_message|>
 *               (before the first non-system message)
 *   user:       <|message_user|><|content_text|> TEXT <|end_message|>
 *   tool:       <|message_tool|> NAME <|content_text|> TEXT <|end_message|>
 *   assistant:  <|message_model|><|content_thinking|> R <|end_message|>
 *               <|message_model|><|content_text|> TEXT <|end_message|>
 *               <|message_model|> NAME <|content_invoke_tool_json|> {"name":..,"args":{..}} <|end_message|>
 *               <|content_model_end_sampling|>
 * Text pieces are encoded without special-token parsing; the special tokens go in by id. */
#include "pf_ink.h"
#include "ink2_gpu.h"
#include "ink2_spec.h"
#include "ink2_tokenizer.h"
#include "pf_json.h"
#include "qwen4_sample.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { S_USER, S_MODEL, S_SYSTEM, S_TOOL, S_TEXT, S_THINK, S_END, S_STOP, S_XML, S_INVOKE, S_COUNT };
static const char *const SPECIAL[S_COUNT] = {
    "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
    "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>", "<|content_xml|>",
    "<|content_invoke_tool_json|>"};

#define MAX_PENDING 64

struct PfInk {
    Ink2Model m;
    Ink2Tokenizer *tok;
    Ink2Gpu *gpu;
    Ink2Spec *spec;                    /* PICOFORGE_INK2_DRAFT: drafts with DSpark; NULL: plain */
    QW4Sampler sampler;
    float *logits;
    int32_t id[S_COUNT];
    bool effort_sent;
    char *pending[MAX_PENDING];        /* names of the last reply's tool calls, for the tool results */
    size_t n_pending, next_pending;
};

extern volatile sig_atomic_t qw4_stopped;

static double clock_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

bool pf_ink_detect(const char *model_path) {
    Gguf g;
    gguf_open(model_path, &g);
    bool yes = !strcmp(g.architecture, "inkling2_loop");
    gguf_close(&g);
    return yes;
}

/* build/ink2/ink2.metallib next to picoforge.metallib (an absolute path: the agent changes directory) */
static const char *metallib_path(const char *qwen4_metallib, char *out, size_t cap) {
    const char *env = getenv("PICOFORGE_INK2_METALLIB");
    if (env) return env;
    const char *slash = qwen4_metallib ? strrchr(qwen4_metallib, '/') : NULL;
    if (!slash) return "build/ink2/ink2.metallib";
    snprintf(out, cap, "%.*s/build/ink2/ink2.metallib", (int)(slash - qwen4_metallib), qwen4_metallib);
    return out;
}

PfInk *pf_ink_open(const char *model_path, const char *qwen4_metallib, uint32_t context, float temperature) {
    PfInk *k = calloc(1, sizeof *k);
    char err[256];
    if (!k) die("out of memory");
    if (ink2_model_open(model_path, &k->m, err, sizeof err)) die("%s", err);
    if (ink2_tokenizer_load(&k->m.g, &k->tok, err, sizeof err)) die("%s", err);
    char lib[4096];
    if (ink2_gpu_open(&k->gpu, &k->m, metallib_path(qwen4_metallib, lib, sizeof lib), context, err, sizeof err)) die("%s", err);
    const char *asked = getenv("PICOFORGE_INK2_DRAFT");       /* unset: auto, if the model has its .dspark file */
    int draft = ink2_spec_depth(asked);
    if (draft < -1) die("PICOFORGE_INK2_DRAFT must be auto or 0..%d", INK2_SPEC_MAX);
    err[0] = 0;
    if (draft && ink2_spec_open(&k->spec, &k->m, k->gpu, model_path, draft, err, sizeof err))
        fprintf(stderr, "inkling: no drafts: %s\n", err);
    else if (draft && !k->spec && asked && *asked)
        fprintf(stderr, "inkling: no drafts: there is no .dspark file beside the model\n");
    /* Thinking Machines' recommendation is T 1, top-p 1, no top-k (the sampler caps it at 256);
     * temperature 0 keeps greedy for tests. */
    qw4_sampler_init(&k->sampler, temperature > 0 ? 1.0f : 0.0f, QW4_SAMPLE_MAX_K, 1.0f, 0.0f, (uint64_t)time(NULL));
    k->logits = malloc(k->m.c.vocab_unpadded * sizeof *k->logits);
    if (!k->logits) die("out of memory");
    for (int i = 0; i < S_COUNT; i++)
        if ((k->id[i] = ink2_special_id(k->tok, SPECIAL[i])) < 0) die("Inkling tokenizer: no %s", SPECIAL[i]);
    return k;
}

static void clear_pending(PfInk *k) {
    for (size_t i = 0; i < k->n_pending; i++) free(k->pending[i]);
    k->n_pending = k->next_pending = 0;
}

void pf_ink_close(PfInk *k) {
    if (!k) return;
    clear_pending(k);
    ink2_spec_close(k->spec);
    ink2_gpu_close(k->gpu);
    ink2_tokenizer_free(k->tok);
    ink2_model_close(&k->m);
    free(k->logits);
    free(k);
}

void pf_ink_reset(PfInk *k) {
    ink2_gpu_reset(k->gpu);
    ink2_spec_reset(k->spec);
    k->effort_sent = false;
    clear_pending(k);
}

/* ------------------------------------------------------------ sorted compact JSON (tojson) */

static void json_string(Buf *b, const uint8_t *s, size_t n) {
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

static int by_key(const void *x, const void *y) {
    const Qwen4JsonMember *a = *(const Qwen4JsonMember *const *)x, *b = *(const Qwen4JsonMember *const *)y;
    size_t n = a->key.len < b->key.len ? a->key.len : b->key.len;
    int c = memcmp(a->key.data, b->key.data, n);
    return c ? c : (a->key.len > b->key.len) - (a->key.len < b->key.len);
}

/* json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=sorted) */
static void json_value(Buf *b, const Qwen4Json *v, bool sorted) {
    switch (v->kind) {
    case QW4_JSON_NULL: buf_str(b, "null"); break;
    case QW4_JSON_BOOL: buf_str(b, v->as.boolean ? "true" : "false"); break;
    case QW4_JSON_INT: buf_fmt(b, "%lld", (long long)v->as.integer); break;
    case QW4_JSON_FLOAT: buf_fmt(b, "%.17g", v->as.number); break;
    case QW4_JSON_STRING: json_string(b, v->as.string.data, v->as.string.len); break;
    case QW4_JSON_ARRAY:
        buf_str(b, "[");
        for (size_t i = 0; i < v->as.array.count; i++) { if (i) buf_str(b, ","); json_value(b, &v->as.array.items[i], sorted); }
        buf_str(b, "]");
        break;
    case QW4_JSON_OBJECT: {
        size_t n = v->as.object.count;
        const Qwen4JsonMember **m = malloc((n ? n : 1) * sizeof *m);
        if (!m) die("out of memory");
        for (size_t i = 0; i < n; i++) m[i] = &v->as.object.items[i];
        if (sorted) qsort(m, n, sizeof *m, by_key);
        buf_str(b, "{");
        for (size_t i = 0; i < n; i++) {
            if (i) buf_str(b, ",");
            json_string(b, m[i]->key.data, m[i]->key.len);
            buf_str(b, ":");
            json_value(b, m[i]->value, sorted);
        }
        buf_str(b, "}");
        free(m);
        break;
    }
    }
}

static const Qwen4Json *member(const Qwen4Json *o, const char *key) {
    if (!o || o->kind != QW4_JSON_OBJECT) return NULL;
    for (size_t i = 0; i < o->as.object.count; i++)
        if (o->as.object.items[i].key.len == strlen(key) && !memcmp(o->as.object.items[i].key.data, key, strlen(key)))
            return o->as.object.items[i].value;
    return NULL;
}

/* The template's spec per tool: {description, name, parameters, type}, then the list sorted-dumped.
 * Missing description/parameters become "" and {} as in the template. */
void pf_ink_tools_json(const Qwen4Json *tools, Buf *out) {
    size_t n = tools->as.array.count;
    Qwen4Json *specs = calloc(n ? n : 1, sizeof *specs);
    Qwen4JsonMember *fields = calloc(n ? 4 * n : 1, sizeof *fields);
    Qwen4Json *values = calloc(n ? 4 * n : 1, sizeof *values);
    if (!specs || !fields || !values) die("out of memory");
    static const Qwen4Json empty_object = {.kind = QW4_JSON_OBJECT}, function = {.kind = QW4_JSON_STRING,
        .as.string = {(const uint8_t *)"function", 8}}, empty_string = {.kind = QW4_JSON_STRING};
    for (size_t i = 0; i < n; i++) {
        const Qwen4Json *t = &tools->as.array.items[i], *fn = member(t, "function") ? member(t, "function") : t;
        const Qwen4Json *desc = member(fn, "description"), *params = member(fn, "parameters"), *type = member(t, "type");
        const Qwen4Json *name = member(fn, "name");
        values[4 * i] = desc && !(desc->kind == QW4_JSON_STRING && !desc->as.string.len) ? *desc : empty_string;
        values[4 * i + 1] = name ? *name : empty_string;
        values[4 * i + 2] = params && !(params->kind == QW4_JSON_OBJECT && !params->as.object.count) ? *params : empty_object;
        values[4 * i + 3] = type && !(type->kind == QW4_JSON_STRING && !type->as.string.len) ? *type : function;
        static const char *const keys[4] = {"description", "name", "parameters", "type"};
        for (int f = 0; f < 4; f++)
            fields[4 * i + (size_t)f] = (Qwen4JsonMember){{(const uint8_t *)keys[f], strlen(keys[f])}, &values[4 * i + (size_t)f]};
        specs[i] = (Qwen4Json){.kind = QW4_JSON_OBJECT, .as.object = {&fields[4 * i], 4}};
    }
    Qwen4Json list = {.kind = QW4_JSON_ARRAY, .as.array = {specs, n}};
    json_value(out, &list, true);
    free(specs); free(fields); free(values);
}

/* ------------------------------------------------------------ rendering turns */

typedef struct { int32_t *ids; size_t n, cap; bool full; } Ids;

static void put(Ids *o, int32_t id) {
    if (o->n >= o->cap) { o->full = true; return; }
    o->ids[o->n++] = id;
}

static void text(PfInk *k, Ids *o, const char *s, size_t len) {
    if (o->full) return;
    long got = ink2_encode(k->tok, s, len, 0, o->ids + o->n, o->cap - o->n);
    if (got < 0) { o->full = true; return; }
    o->n += (size_t)got;
}

static void message(PfInk *k, Ids *o, int role, const char *name, const char *content) {
    put(o, k->id[role]);
    if (name) text(k, o, name, strlen(name));
    put(o, k->id[S_TEXT]);
    text(k, o, content, strlen(content));
    put(o, k->id[S_END]);
}

static void effort(PfInk *k, Ids *o, bool thinking) {
    /* "medium" (0.7) as the Qwen path's default; thinking off: "none" (0, which still reasons a little) */
    message(k, o, S_SYSTEM, NULL, thinking ? "Thinking effort level: 0.7" : "Thinking effort level: 0");
    k->effort_sent = true;
}

/* A reply that was cut does not end with the stop token: close it as the template would. */
static void close_reply(PfInk *k, Ids *o, int32_t last) {
    if (last == k->id[S_STOP]) return;
    put(o, k->id[S_END]);
    put(o, k->id[S_STOP]);
}

size_t pf_ink_append(PfInk *k, PfSession *s, const PfMsg *msgs, size_t n) {
    Ids o = {s->ids + s->n, 0, s->run.capacity - s->n, false};
    bool first = s->n == 0;
    if (s->n) close_reply(k, &o, s->ids[s->n - 1]);
    if (first) {
        k->effort_sent = false;
        if (s->has_tools) {
            Buf json = {0};
            pf_ink_tools_json(&s->tools, &json);
            put(&o, k->id[S_SYSTEM]);
            text(k, &o, "tool_declare", 12);
            put(&o, k->id[S_XML]);
            text(k, &o, json.p, json.n);
            put(&o, k->id[S_END]);
            buf_free(&json);
        }
        if (s->system && *s->system) message(k, &o, S_SYSTEM, NULL, s->system);
    }
    for (size_t i = 0; i < n; i++) {
        const PfMsg *m = &msgs[i];
        if (!strcmp(m->role, "system")) { message(k, &o, S_SYSTEM, NULL, m->content); continue; }
        if (!k->effort_sent) effort(k, &o, s->thinking);
        if (!strcmp(m->role, "user")) message(k, &o, S_USER, NULL, m->content);
        else if (!strcmp(m->role, "tool")) {
            const char *name = k->next_pending < k->n_pending ? k->pending[k->next_pending++] : NULL;
            message(k, &o, S_TOOL, name, m->content);
        } else {                                        /* assistant text (compaction summaries) */
            message(k, &o, S_MODEL, NULL, m->content);
            put(&o, k->id[S_STOP]);
        }
    }
    if (!k->effort_sent) effort(k, &o, s->thinking);
    if (o.full) {
        if (s->note) s->note(s->note_ctx, "the context is full: /reset, or restart with a larger -c\n");
        return 0;
    }
    (void)first;
    return o.n;
}

/* ------------------------------------------------------------ generation -> canonical text */

typedef void (*TextFn)(void *, const uint8_t *, size_t);
typedef void (*ProgressFn)(void *, size_t, size_t, size_t);

typedef struct {
    PfInk *k;
    TextFn text; void *ctx;
    Buf out, name, call;                /* the reply; a tool call's name and JSON while they arrive */
    enum { HEAD, NAME, THINK, TEXT, CALL } mode;
    bool think_closed;                  /* "</think>" emitted: the canonical reply is REASONING</think>ANSWER */
} Conv;

static void emit(Conv *c, const char *s, size_t n) {
    buf_add(&c->out, s, n);
    if (c->text) c->text(c->ctx, (const uint8_t *)s, n);
}
static void emits(Conv *c, const char *s) { emit(c, s, strlen(s)); }

/* {"name": N, "args": {...}} -> <tool_call><function=N><parameter=K>V</parameter>...</function></tool_call> */
static void finish_call(Conv *c) {
    PfArena arena = {0};
    char err[128];
    Qwen4Json *v = pf_json_parse(&arena, c->call.p ? c->call.p : "", c->call.n, err, sizeof err);
    const Qwen4Json *name = v ? pf_json_get(v, "name") : NULL, *args = v ? pf_json_get(v, "args") : NULL;
    Buf b = {0};
    if (name && name->kind == QW4_JSON_STRING) {
        buf_str(&b, "<tool_call>\n<function=");
        buf_add(&b, name->as.string.data, name->as.string.len);
        buf_str(&b, ">\n");
        for (size_t i = 0; args && args->kind == QW4_JSON_OBJECT && i < args->as.object.count; i++) {
            const Qwen4JsonMember *m = &args->as.object.items[i];
            buf_str(&b, "<parameter=");
            buf_add(&b, m->key.data, m->key.len);
            buf_str(&b, ">\n");
            if (m->value->kind == QW4_JSON_STRING) buf_add(&b, m->value->as.string.data, m->value->as.string.len);
            else json_value(&b, m->value, false);
            buf_str(&b, "\n</parameter>\n");
        }
        buf_str(&b, "</function>\n</tool_call>\n");
        if (c->k->n_pending < MAX_PENDING) {
            char *n = malloc(name->as.string.len + 1);
            if (!n) die("out of memory");
            memcpy(n, name->as.string.data, name->as.string.len);
            n[name->as.string.len] = 0;
            c->k->pending[c->k->n_pending++] = n;
        }
    } else {                                            /* unparsable: keep the model's text visible */
        buf_str(&b, c->call.p ? c->call.p : "");
        buf_str(&b, "\n");
    }
    emit(c, b.p ? b.p : "", b.n);
    buf_free(&b);
    pf_arena_free(&arena);
}

static void convert(Conv *c, int32_t id) {
    PfInk *k = c->k;
    if (id == k->id[S_MODEL]) { c->mode = NAME; c->name.n = 0; return; }
    /* Qwen's canonical reply has no opening tag (its prompt ends with "<think>\n"): reasoning,
     * "</think>", then the answer; a reply with no reasoning still gets an empty "</think>". */
    if (id == k->id[S_THINK]) { c->mode = THINK; return; }
    if (id == k->id[S_TEXT] || id == k->id[S_INVOKE]) {
        if (!c->think_closed) { emits(c, "</think>\n\n"); c->think_closed = true; }
        if (id == k->id[S_TEXT]) c->mode = TEXT;
        else { c->mode = CALL; c->call.n = 0; if (c->call.p) c->call.p[0] = 0; }
        return;
    }
    if (id == k->id[S_END]) {
        if (c->mode == THINK) { emits(c, "\n</think>\n\n"); c->think_closed = true; }
        else if (c->mode == CALL) finish_call(c);
        c->mode = HEAD;
        return;
    }
    if (ink2_is_special(k->tok, id)) return;
    size_t len;
    const unsigned char *b = ink2_token_bytes(k->tok, id, &len);
    if (!b) return;
    if (c->mode == CALL) buf_add(&c->call, b, len);
    else if (c->mode == NAME) buf_add(&c->name, b, len);
    else if (c->mode == THINK || c->mode == TEXT) emit(c, (const char *)b, len);
}

/* one prefill block is the engine's largest (2048 tokens by default): a stop takes effect between two */

/* ids[held..total) into the cache; false if stopped or failed (a failed block may have left half
 * its state behind: the cache starts over). *done counts the tokens that went in. */
static bool prefill(PfInk *k, const int32_t *ids, size_t held, size_t total, float *logits, ProgressFn progress, void *ctx,
                    size_t *done) {
    for (*done = 0; held + *done < total && !qw4_stopped;) {
        size_t left = total - held - *done, block = ink2_gpu_chunk(k->gpu), n = left < block ? left : block;
        if (ink2_gpu_forward(k->gpu, ids + held + *done, n, n == left ? logits : NULL, NULL,
                             k->spec ? ink2_spec_progress : NULL, k->spec)) {
            fprintf(stderr, "inkling: the prefill failed\n");
            pf_ink_reset(k);
            return false;
        }
        *done += n;
        if (progress) progress(ctx, *done, total - held, 0);
    }
    return !qw4_stopped;
}

/* Prefill ids[held..total) (the cache already holds ids[0..held)), then generate into ids[total..)
 * up to `limit` tokens; the canonical text streams through text() and is returned in *reply. */
static size_t generate(PfInk *k, int32_t *ids, size_t held, size_t total, size_t limit, TextFn text,
                       ProgressFn progress, void *ctx, PfReplyStats *stats, Buf *reply) {
    *stats = (PfReplyStats){0};
    clear_pending(k);
    double t0 = clock_s();
    size_t done;
    bool ready = prefill(k, ids, held, total, k->logits, progress, ctx, &done);
    double t1 = clock_s();
    stats->prefilled = done;
    stats->prefill_s = t1 - t0;
    if (!ready) { stats->cancelled = qw4_stopped; stats->length = !qw4_stopped; return 0; }
    Conv c = {k, text, ctx, {0}, {0}, {0}, HEAD, false};
    size_t made = 0;
    while (made < limit) {
        if (qw4_stopped) { stats->cancelled = true; break; }
        int32_t id = qw4_sample(&k->sampler, k->logits, k->m.c.vocab_unpadded);
        ids[total + made++] = id;
        convert(&c, id);
        if (progress) progress(ctx, total - held, total - held, made);
        if (made == limit || ink2_spec_step(k->spec, k->gpu, id, k->logits)) { stats->length = true; break; }
        if (id == k->id[S_STOP] || id == ink2_eos_id(k->tok)) break;
    }
    if (ink2_spec_settle(k->spec)) {
        fprintf(stderr, "inkling: the decode failed\n");
        pf_ink_reset(k);                               /* the next turn reads the conversation again */
    }
    if (c.mode == THINK) emits(&c, "\n</think>\n\n");   /* cut inside the reasoning: close it */
    stats->generated = made;
    stats->decode_s = clock_s() - t1;
    buf_free(&c.name);
    buf_free(&c.call);
    *reply = c.out;
    return made;
}

char *pf_ink_reply(PfInk *k, PfSession *s, size_t added, const PfStream *stream, PfReplyStats *stats) {
    PfReplyStats none;
    if (!stats) stats = &none;
    size_t total = s->n + added, held = ink2_gpu_position(k->gpu);
    if (held > s->n) { pf_ink_reset(k); held = 0; }     /* the transcript moved back (compaction): start over */
    size_t room = s->run.capacity - total, limit = s->max_new && s->max_new < room ? s->max_new : room;
    Buf out = {0};
    size_t made = generate(k, s->ids, held, total, limit, stream ? stream->text : NULL, stream ? stream->progress : NULL,
                           stream ? stream->ctx : NULL, stats, &out);
    s->n = total + made;
    if (stats->cancelled && !made) { buf_free(&out); return NULL; }
    char *reply = strdup(out.p ? out.p : "");
    buf_free(&out);
    return reply;
}

/* ------------------------------------------------------------ pf-server */

static const char *str(const Qwen4Json *v, size_t *n) {
    if (!v || v->kind != QW4_JSON_STRING) { *n = 0; return ""; }
    *n = v->as.string.len;
    return (const char *)v->as.string.data;
}

/* One normalized assistant message as the template renders it. */
static void assistant(PfInk *k, Ids *o, const Qwen4Json *m) {
    size_t rn, cn;
    const char *r = str(pf_json_get(m, "reasoning_content"), &rn), *c = str(pf_json_get(m, "content"), &cn);
    const Qwen4Json *calls = pf_json_get(m, "tool_calls");
    size_t ncalls = calls && calls->kind == QW4_JSON_ARRAY ? calls->as.array.count : 0;
    if (rn) { put(o, k->id[S_MODEL]); put(o, k->id[S_THINK]); text(k, o, r, rn); put(o, k->id[S_END]); }
    if (cn || !(ncalls || rn)) { put(o, k->id[S_MODEL]); put(o, k->id[S_TEXT]); text(k, o, c, cn); put(o, k->id[S_END]); }
    for (size_t i = 0; i < ncalls; i++) {
        const Qwen4Json *fn = pf_json_get(&calls->as.array.items[i], "function"), *args = pf_json_get(fn, "arguments");
        size_t nn;
        const char *name = str(pf_json_get(fn, "name"), &nn);
        put(o, k->id[S_MODEL]);
        text(k, o, name, nn);
        put(o, k->id[S_INVOKE]);
        /* {"name":NAME,"args":{KEY:VALUE,...}}: keys sorted (dictsort), values compact, unsorted */
        Buf b = {0};
        buf_str(&b, "{\"name\":");
        json_string(&b, (const uint8_t *)name, nn);
        buf_str(&b, ",\"args\":{");
        size_t na = args && args->kind == QW4_JSON_OBJECT ? args->as.object.count : 0;
        const Qwen4JsonMember **sorted = malloc((na ? na : 1) * sizeof *sorted);
        if (!sorted) die("out of memory");
        for (size_t j = 0; j < na; j++) sorted[j] = &args->as.object.items[j];
        qsort(sorted, na, sizeof *sorted, by_key);
        for (size_t j = 0; j < na; j++) {
            if (j) buf_str(&b, ",");
            json_string(&b, sorted[j]->key.data, sorted[j]->key.len);
            buf_str(&b, ":");
            json_value(&b, sorted[j]->value, false);
        }
        free(sorted);
        buf_str(&b, "}}");
        text(k, o, b.p, b.n);
        buf_free(&b);
        put(o, k->id[S_END]);
    }
    put(o, k->id[S_STOP]);
}

/* messages[from..to) rendered after what o holds; the effort message goes before the first
 * non-system message when `effort_due`. Tool results take the names of the calls before them
 * (those of messages[from-1] for the first ones). */
static void render_list(PfInk *k, Ids *o, const Qwen4Json *msgs, size_t from, size_t to, bool thinking, bool effort_due) {
    const Qwen4Json *last_calls = from ? pf_json_get(&msgs->as.array.items[from - 1], "tool_calls") : NULL;
    size_t next_call = 0;
    for (size_t i = from; i < to; i++) {
        const Qwen4Json *m = &msgs->as.array.items[i], *role = pf_json_get(m, "role");
        size_t cn;
        const char *c = str(pf_json_get(m, "content"), &cn);
        if (pf_json_is(role, "system")) {
            put(o, k->id[S_SYSTEM]); put(o, k->id[S_TEXT]); text(k, o, c, cn); put(o, k->id[S_END]);
            continue;
        }
        if (effort_due) { effort(k, o, thinking); effort_due = false; }
        if (pf_json_is(role, "assistant")) {
            assistant(k, o, m);
            last_calls = pf_json_get(m, "tool_calls");
            next_call = 0;
        } else if (pf_json_is(role, "tool")) {
            put(o, k->id[S_TOOL]);
            if (last_calls && last_calls->kind == QW4_JSON_ARRAY && next_call < last_calls->as.array.count) {
                size_t nn;
                const char *name = str(pf_json_get(pf_json_get(&last_calls->as.array.items[next_call++], "function"), "name"), &nn);
                text(k, o, name, nn);
            }
            put(o, k->id[S_TEXT]); text(k, o, c, cn); put(o, k->id[S_END]);
        } else {
            put(o, k->id[S_USER]); put(o, k->id[S_TEXT]); text(k, o, c, cn); put(o, k->id[S_END]);
        }
    }
    if (effort_due) effort(k, o, thinking);
}

size_t pf_ink_render(PfInk *k, const Qwen4Json *messages, const Qwen4Json *tools, bool thinking, int32_t *out, size_t cap) {
    Ids o = {out, 0, cap, false};
    if (tools && tools->kind == QW4_JSON_ARRAY && tools->as.array.count) {
        Buf json = {0};
        pf_ink_tools_json(tools, &json);
        put(&o, k->id[S_SYSTEM]);
        text(k, &o, "tool_declare", 12);
        put(&o, k->id[S_XML]);
        text(k, &o, json.p, json.n);
        put(&o, k->id[S_END]);
        buf_free(&json);
    }
    render_list(k, &o, messages, 0, messages->as.array.count, thinking, true);
    return o.full ? 0 : o.n;
}

size_t pf_ink_position(const PfInk *k) { return ink2_gpu_position(k->gpu); }

int pf_ink_state_write(PfInk *k, FILE *f) { return ink2_gpu_state_write(k->gpu, f); }
int pf_ink_state_read(PfInk *k, FILE *f) {
    ink2_spec_reset(k->spec);                          /* the file has no drafter context: it starts from the next block */
    return ink2_gpu_state_read(k->gpu, f);
}
const Gguf *pf_ink_gguf(const PfInk *k) { return &k->m.g; }
bool pf_ink_dense8(const PfInk *k) { return k->m.rounded != NULL; }

void pf_ink_sampler(PfInk *k, float temperature, float top_p, int top_k, float min_p) {
    qw4_sampler_init(&k->sampler, temperature < 0 ? 1.0f : temperature, top_k < 0 ? 0 : (uint32_t)top_k,
                     top_p < 0 ? 1.0f : top_p, min_p < 0 ? 0.0f : min_p, (uint64_t)time(NULL) ^ arc4random());
}

/* Where the cache is: behind `held` it catches up from there, past it it starts over. */
static size_t catch_up(PfInk *k, size_t held) {
    size_t at = ink2_gpu_position(k->gpu);
    if (at <= held) return at;
    pf_ink_reset(k);
    return 0;
}

bool pf_ink_prefill(PfInk *k, const int32_t *ids, size_t held, size_t upto, ProgressFn progress, void *ctx, size_t *prefilled) {
    return prefill(k, ids, catch_up(k, held), upto, NULL, progress, ctx, prefilled);
}

size_t pf_ink_generate(PfInk *k, int32_t *ids, size_t held, size_t total, size_t limit,
                       void (*textfn)(void *, const uint8_t *, size_t), void (*progress)(void *, size_t, size_t, size_t),
                       void *ctx, PfReplyStats *stats) {
    Buf out = {0};
    size_t made = generate(k, ids, catch_up(k, held), total, limit, textfn, progress, ctx, stats, &out);
    buf_free(&out);
    return made;
}

size_t pf_ink_system_end(const PfInk *k, const int32_t *ids, size_t n) {
    for (size_t i = 0; i < n; i++) if (ids[i] == k->id[S_USER]) return i;
    return 0;
}

const char *pf_ink_token_text(const PfInk *k, int32_t id, size_t *len) {
    *len = 0;
    const unsigned char *b = ink2_token_bytes(k->tok, id, len);
    return b ? (const char *)b : "";
}

size_t pf_ink_render_reply(PfInk *k, const Qwen4Json *message, int32_t *out, size_t cap) {
    Ids o = {out, 0, cap, false};
    assistant(k, &o, message);
    return o.full ? 0 : o.n;
}

size_t pf_ink_render_after(PfInk *k, const Qwen4Json *messages, size_t at, int32_t *out, size_t n, size_t cap) {
    Ids o = {out, n, cap, false};
    close_reply(k, &o, n ? out[n - 1] : -1);
    render_list(k, &o, messages, at + 1, messages->as.array.count, false, false);
    return o.full ? 0 : o.n;
}

void pf_ink_reply_key(const Qwen4Json *message, Buf *out) {
    size_t n;
    const char *c = str(pf_json_get(message, "content"), &n);
    while (n && strchr(" \t\r\n", *c)) { c++; n--; }
    while (n && strchr(" \t\r\n", c[n - 1])) n--;
    json_string(out, (const uint8_t *)c, n);
    const Qwen4Json *calls = pf_json_get(message, "tool_calls");
    for (size_t i = 0; calls && calls->kind == QW4_JSON_ARRAY && i < calls->as.array.count; i++) {
        const Qwen4Json *fn = pf_json_get(&calls->as.array.items[i], "function");
        const Qwen4Json *name = pf_json_get(fn, "name"), *args = pf_json_get(fn, "arguments");
        if (name) json_value(out, name, true);
        if (args) json_value(out, args, true);
    }
}

/* ------------------------------------------------------------ the backend table (pf_backend.h) */

static void be_close(void *k) { pf_ink_close(k); }
static void be_reset(void *k) { pf_ink_reset(k); }
static size_t be_append(void *k, PfSession *s, const PfMsg *m, size_t n) { return pf_ink_append(k, s, m, n); }
static char *be_reply(void *k, PfSession *s, size_t added, const PfStream *st, PfReplyStats *rs) {
    return pf_ink_reply(k, s, added, st, rs);
}
static size_t be_render(void *k, const Qwen4Json *m, const Qwen4Json *t, bool thinking, int32_t *out, size_t cap) {
    return pf_ink_render(k, m, t, thinking, out, cap);
}
static size_t be_position(const void *k) { return pf_ink_position(k); }
static int be_state_write(void *k, FILE *f) { return pf_ink_state_write(k, f); }
static int be_state_read(void *k, FILE *f) { return pf_ink_state_read(k, f); }
static void be_sampler(void *k, float t, float p, int tk, float mp) { pf_ink_sampler(k, t, p, tk, mp); }
static bool be_prefill(void *k, const int32_t *ids, size_t held, size_t upto, PfProgressFn progress, void *ctx, size_t *done) {
    return pf_ink_prefill(k, ids, held, upto, progress, ctx, done);
}
static size_t be_generate(void *k, int32_t *ids, size_t held, size_t total, size_t limit, bool thinking, PfTextFn text,
                          PfProgressFn progress, void *ctx, PfReplyStats *st) {
    (void)thinking;                                     /* Inkling's reply always opens with its reasoning part */
    return pf_ink_generate(k, ids, held, total, limit, text, progress, ctx, st);
}
static size_t be_system_end(const void *k, const int32_t *ids, size_t n) { return pf_ink_system_end(k, ids, n); }
static const char *be_token_text(const void *k, int32_t id, size_t *len) { return pf_ink_token_text(k, id, len); }
static size_t be_render_reply(void *k, const Qwen4Json *m, int32_t *out, size_t cap) { return pf_ink_render_reply(k, m, out, cap); }
static size_t be_render_after(void *k, const Qwen4Json *m, size_t at, int32_t *out, size_t n, size_t cap) {
    return pf_ink_render_after(k, m, at, out, n, cap);
}
static uint64_t be_model_id(const void *k) {
    const Gguf *g = pf_ink_gguf(k);
    uint64_t id = fnv1a(g->header, g->data_offset < g->header_size ? g->data_offset : g->header_size);
    return pf_ink_dense8(k) ? id ^ 0x38746962386e6564ull : id;   /* "den8bit8": states of the 8-bit model apart */
}

const PfBackend pf_ink_backend = {"Inkling 2", be_close, be_reset, be_append, be_reply, be_render, be_position,
    be_state_write, be_state_read, be_sampler, be_prefill, be_generate, be_system_end, be_token_text, be_render_reply,
    be_render_after, pf_ink_reply_key, be_model_id};
