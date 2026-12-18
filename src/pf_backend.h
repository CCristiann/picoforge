/* pf_backend.h — an engine other than Qwen's behind pf_session (pf-agent) and pf-server.
 *
 * The command layer speaks one canonical text format (Qwen's, the first engine's): reasoning, then
 * "</think>", then the answer, tool calls as <tool_call><function=NAME><parameter=KEY>VALUE
 * </parameter></function></tool_call>. A backend renders conversations into its model's own chat
 * template (straight to token ids) and turns what the model generates back into that text, so
 * pf-agent's and pf-api's parsers work unchanged. Inkling 2 (pf_ink.c) and Mistral 5 (pf_m5.c)
 * implement it; the Qwen engine is wired in directly. Every function takes the backend's context. */
#ifndef PICOFORGE_PF_BACKEND_H
#define PICOFORGE_PF_BACKEND_H
#include "pf_json.h"
#include "pf_util.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

struct PfSession;
struct PfMsg;
struct PfStream;
struct PfReplyStats;

typedef void (*PfTextFn)(void *, const uint8_t *, size_t);
typedef void (*PfProgressFn)(void *, size_t prefilled, size_t prompt, size_t generated);

typedef struct {
    const char *name;                                  /* for messages: "Inkling 2", "Mistral 5" */
    void (*close)(void *);
    void (*reset)(void *);                             /* a new conversation, nothing in the cache */
    /* pf_session_append: msgs rendered after s->ids[0..s->n) into s->ids[s->n..); the count of new
     * ids (0: error, reported through s->note). */
    size_t (*append)(void *, struct PfSession *s, const struct PfMsg *msgs, size_t n);
    /* pf_session_reply: prefill, generate, the canonical text (malloc'd) or NULL when cancelled
     * before the first token. */
    char *(*reply)(void *, struct PfSession *s, size_t added, const struct PfStream *, struct PfReplyStats *);
    /* pf-server: a whole normalized conversation (pf_api) with its tools as ids; 0 if it does not fit. */
    size_t (*render)(void *, const Qwen4Json *messages, const Qwen4Json *tools, bool thinking, int32_t *out, size_t cap);
    size_t (*position)(const void *);                  /* tokens the cache holds */
    int (*state_write)(void *, FILE *);                /* 0 on success */
    int (*state_read)(void *, FILE *);                 /* 0 on success; an empty cache if it fails */
    /* For one request; a negative value is the backend's default. */
    void (*sampler)(void *, float temperature, float top_p, int top_k, float min_p);
    /* Prefill ids[held..upto), sample nothing; false if stopped or failed. A cache behind `held`
     * catches up first, one past it starts over. *prefilled: the tokens done. */
    bool (*prefill)(void *, const int32_t *ids, size_t held, size_t upto, PfProgressFn, void *ctx, size_t *prefilled);
    /* The same up to `total`, then generate up to limit tokens into ids[total..), the canonical text
     * through textfn (thinking: the request reasons); the count generated. */
    size_t (*generate)(void *, int32_t *ids, size_t held, size_t total, size_t limit, bool thinking, PfTextFn,
                       PfProgressFn, void *ctx, struct PfReplyStats *);
    size_t (*system_end)(const void *, const int32_t *ids, size_t n);   /* tokens before the first user message */
    const char *(*token_text)(const void *, int32_t id, size_t *len);   /* a token's bytes (--trace) */
    /* One assistant message as the template renders it (tests' canned replies); 0 if it does not fit. */
    size_t (*render_reply)(void *, const Qwen4Json *message, int32_t *out, size_t cap);
    /* messages[k+1..) rendered after out[0..n), which ends with the exact tokens of messages[k] (an
     * assistant reply; one that was cut is closed first). The prompt's length, 0 if it does not fit. */
    size_t (*render_after)(void *, const Qwen4Json *messages, size_t k, int32_t *out, size_t n, size_t cap);
    /* What an assistant message says, to compare a client's copy of our reply with ours. */
    void (*reply_key)(const Qwen4Json *message, Buf *out);
    uint64_t (*model_id)(const void *);                /* a saved state belongs to this model */
} PfBackend;

#endif
