/* Character classes of Inkling 2's pre-tokenizer regex (generated table in ink2_unicode.c). */
#ifndef PICOFORGE_INK2_UNICODE_H
#define PICOFORGE_INK2_UNICODE_H

enum {
    INK2_CC_L = 1,    /* \p{L} */
    INK2_CC_N = 2,    /* \p{N} */
    INK2_CC_UP = 4,   /* [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]: may start a capitalised word */
    INK2_CC_LO = 8,   /* [\p{Ll}\p{Lm}\p{Lo}\p{M}]: continues a word */
    INK2_CC_WS = 16,  /* \s */
};

/* Bitmask of the classes codepoint cp belongs to. */
unsigned ink2_char_class(unsigned cp);

#endif
