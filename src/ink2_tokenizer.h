/* Inkling 2 tokenizer: byte-level BPE (200058 ids) with an o200k-style pre-tokenizer and
 * `ignore_merges` (a pre-token that is itself a vocabulary entry is emitted whole).
 * Tables come from the GGUF (tools/ink2/convert.py copies tokenizer.json into it). */
#ifndef PICOFORGE_INK2_TOKENIZER_H
#define PICOFORGE_INK2_TOKENIZER_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

typedef struct Ink2Tokenizer Ink2Tokenizer;

/* 0 on success, else a message in err. *out is freed with ink2_tokenizer_free. */
int ink2_tokenizer_load(const Gguf *g, Ink2Tokenizer **out, char *err, size_t errcap);
void ink2_tokenizer_free(Ink2Tokenizer *t);

/* Length in bytes (>= 1) of the pre-token starting at p, p < end. No vocabulary needed. */
size_t ink2_pretoken_len(const char *p, const char *end);

/* Ids of `text`. Special tokens (<|...|>) are matched literally only when `specials` is set,
 * as Transformers does for chat-formatted text. Returns the count, or -1 when cap is too small. */
long ink2_encode(const Ink2Tokenizer *t, const char *text, size_t len, int specials, int32_t *out, size_t cap);

/* Id of a special token by its text ("<|message_user|>"), or -1. */
int32_t ink2_special_id(const Ink2Tokenizer *t, const char *text);
/* The bytes a token stands for (special tokens: their text). NULL for an invalid id. */
const unsigned char *ink2_token_bytes(const Ink2Tokenizer *t, int32_t id, size_t *len);
uint32_t ink2_vocab_size(const Ink2Tokenizer *t);
/* 1 for an added token (<|...|>: roles, content markers, unused slots), never printed as text. */
int ink2_is_special(const Ink2Tokenizer *t, int32_t id);
int32_t ink2_eos_id(const Ink2Tokenizer *t);

#endif
