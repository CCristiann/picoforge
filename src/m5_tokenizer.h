/* Mistral 5 tokenizer (Tekken v15): byte-level BPE over tiktoken ranks, 1000 control ids first.
 * Tables come from the GGUF (tools/m5/convert.py turns tekken.json into tokens and merges). */
#ifndef PICOFORGE_M5_TOKENIZER_H
#define PICOFORGE_M5_TOKENIZER_H
#include "gguf.h"
#include <stddef.h>
#include <stdint.h>

typedef struct M5Tokenizer M5Tokenizer;

int m5_tokenizer_load(const Gguf *g, M5Tokenizer **out, char *err, size_t errcap);
void m5_tokenizer_free(M5Tokenizer *t);
/* Length in bytes (>= 1) of the pre-token starting at p, p < end. */
size_t m5_pretoken_len(const char *p, const char *end);
/* Ids of `text`; control tokens ([INST], <s>, ...) are matched literally only when `specials`.
 * Returns the count, or -1 when cap is too small. */
long m5_encode(const M5Tokenizer *t, const char *text, size_t len, int specials, int32_t *out, size_t cap);
int32_t m5_special_id(const M5Tokenizer *t, const char *text);
const unsigned char *m5_token_bytes(const M5Tokenizer *t, int32_t id, size_t *len);
int m5_is_control(const M5Tokenizer *t, int32_t id);   /* never printed as text */
int32_t m5_eos_id(const M5Tokenizer *t);
#endif
