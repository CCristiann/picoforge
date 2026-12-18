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
extern const PfBackend pf_ink_backend;                 /* the functions below, for pf_session and pf-server */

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
/* The state on disk (ink2_gpu_state_write/read: 0 on success, an empty cache if the read fails),
 * and the file's header, which says which model it belongs to. */
int pf_ink_state_write(PfInk *, FILE *);
int pf_ink_state_read(PfInk *, FILE *);
const Gguf *pf_ink_gguf(const PfInk *);
/* PICOFORGE_INK2_DENSE8 made another model of the file: its saved states are not the file's. */
bool pf_ink_dense8(const PfInk *);
/* For one request: what it leaves out (negative) is Thinking Machines' T 1, top-p 1, no top-k. */
void pf_ink_sampler(PfInk *, float temperature, float top_p, int top_k, float min_p);
/* Prefill ids[held..upto) and sample nothing; false if stopped (between two blocks) or failed. A
 * cache behind `held` catches up first, one past it starts over. *prefilled: the tokens done. */
bool pf_ink_prefill(PfInk *, const int32_t *ids, size_t held, size_t upto,
                    void (*progress)(void *, size_t, size_t, size_t), void *ctx, size_t *prefilled);
/* The same up to `total`, then generate up to limit tokens into ids[total..). Canonical text
 * through textfn; the count generated. */
size_t pf_ink_generate(PfInk *, int32_t *ids, size_t held, size_t total, size_t limit,
                       void (*textfn)(void *, const uint8_t *, size_t), void (*progress)(void *, size_t, size_t, size_t),
                       void *ctx, PfReplyStats *);
/* The tokens before the first user message: tools, system prompt and effort. 0 if there is none. */
size_t pf_ink_system_end(const PfInk *, const int32_t *ids, size_t n);
const char *pf_ink_token_text(const PfInk *, int32_t id, size_t *len);   /* a token's bytes (--trace) */
/* One assistant message as the template renders it (tests' canned replies); the length, 0 if it does not fit. */
size_t pf_ink_render_reply(PfInk *, const Qwen4Json *message, int32_t *out, size_t cap);
/* messages[k+1..) rendered after out[0..n), which ends with the exact tokens of messages[k] (an
 * assistant reply; one that was cut is closed first). The prompt's length, 0 if it does not fit. */
size_t pf_ink_render_after(PfInk *, const Qwen4Json *messages, size_t k, int32_t *out, size_t n, size_t cap);
/* What an assistant message says, to compare a client's copy of our reply with ours: the trimmed
 * content and the tool calls (sorted keys). No reasoning: clients drop it, or add a newline. */
void pf_ink_reply_key(const Qwen4Json *message, Buf *out);

/* Tool definitions (OpenAI format) as the template's tool_declare JSON: sorted keys, ","/":". */
void pf_ink_tools_json(const Qwen4Json *tools, Buf *out);

#endif
