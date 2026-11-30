/* pf_ink.h — the Inkling 2 backend of pf_session (pf-agent) and of pf-server.
 *
 * The command layer speaks one canonical text format (Qwen's, the first engine's): reasoning in
 * <think>...</think>, tool calls as <tool_call><function=NAME><parameter=KEY>VALUE</parameter>
 * </function></tool_call>. This adapter renders conversations into Inkling's own chat template
 * (roles and content markers as special tokens, tools declared as sorted compact JSON) and turns
 * what the model generates back into that canonical text, so pf-agent's and pf-api's parsers work
 * unchanged. Experimental looped-model branch. */
#ifndef PICOFORGE_PF_INK_H
#define PICOFORGE_PF_INK_H
#include "pf_session.h"

typedef struct PfInk PfInk;

bool pf_ink_detect(const char *model_path);            /* the GGUF's architecture is inkling2_loop */
/* qwen4_metallib: the absolute path of picoforge.metallib; Inkling's library is build/ink2/ next to it */
PfInk *pf_ink_open(const char *model_path, const char *qwen4_metallib, uint32_t context, float temperature);   /* dies on failure */
void pf_ink_close(PfInk *);
void pf_ink_reset(PfInk *);                            /* a new conversation, nothing in the cache */

/* pf_session_append for Inkling: msgs rendered after s->ids[0..s->n) into s->ids[s->n..); the
 * count of new ids (0: error, reported through s->note). */
size_t pf_ink_append(PfInk *, PfSession *s, const PfMsg *msgs, size_t n);
/* pf_session_reply for Inkling: prefill ids[held..s->n+added), generate, return the canonical text
 * (malloc'd) or NULL when cancelled before the first token. */
char *pf_ink_reply(PfInk *, PfSession *s, size_t added, const PfStream *, PfReplyStats *);

/* pf-server: a whole normalized conversation (pf_api) with its tools as Inkling ids; 0 if it does
 * not fit. Tool results take the names of the assistant's calls before them, in order. */
size_t pf_ink_render(PfInk *, const Qwen4Json *messages, const Qwen4Json *tools, bool thinking, int32_t *out, size_t cap);
size_t pf_ink_position(const PfInk *);                 /* tokens the cache holds */
/* Prefill ids[held..total) and generate up to limit tokens into ids[total..); held must be the cache
 * position (else the cache restarts). Canonical text through textfn; the count generated. */
size_t pf_ink_generate(PfInk *, int32_t *ids, size_t held, size_t total, size_t limit,
                       void (*textfn)(void *, const uint8_t *, size_t), void (*progress)(void *, size_t, size_t, size_t),
                       void *ctx, PfReplyStats *);
/* Our reply as the client sends it back (message rendered by the template) and as generated, after
 * prompt[0..at); pf_ink_substitute swaps the first for the second in a next prompt that starts with
 * the same prompt[0..at), so the cache stays valid. Returns the prompt's new length. */
void pf_ink_remember(PfInk *, const Qwen4Json *message, const int32_t *prompt, const int32_t *generated, size_t count, size_t at);
size_t pf_ink_substitute(PfInk *, int32_t *ids, size_t n, size_t cap);

/* Tool definitions (OpenAI format) as the template's tool_declare JSON: sorted keys, ","/":". */
void pf_ink_tools_json(const Qwen4Json *tools, Buf *out);

#endif
