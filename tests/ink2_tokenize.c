/* Test driver for the Inkling 2 tokenizer. Reads text from stdin.
 *   ink2_tokenize pretok                -> byte length of each pre-token, one per line
 *   ink2_tokenize encode GGUF [special] -> token ids, one per line */
#include "ink2_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *slurp(size_t *n) {
    size_t cap = 1 << 16, len = 0;
    char *b = malloc(cap);
    for (size_t got; b && (got = fread(b + len, 1, cap - len, stdin)) > 0;) {
        len += got;
        if (len == cap) b = realloc(b, cap *= 2);
    }
    *n = len;
    return b;
}

int main(int argc, char **argv) {
    size_t n;
    char *text = slurp(&n);
    if (!text) return 2;
    if (argc == 2 && !strcmp(argv[1], "pretok")) {
        for (const char *p = text, *end = text + n; p < end;) {
            size_t k = ink2_pretoken_len(p, end);
            printf("%zu\n", k);
            p += k;
        }
        free(text);
        return 0;
    }
    if (argc < 3 || strcmp(argv[1], "encode")) { fprintf(stderr, "usage: see the source\n"); return 2; }
    Gguf g;
    gguf_open(argv[2], &g);
    Ink2Tokenizer *t;
    char err[256];
    if (ink2_tokenizer_load(&g, &t, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    size_t cap = n + 16;
    int32_t *ids = malloc(cap * sizeof *ids);
    long count = ink2_encode(t, text, n, argc > 3 && !strcmp(argv[3], "special"), ids, cap);
    if (count < 0) { fprintf(stderr, "encode failed\n"); return 1; }
    for (long i = 0; i < count; i++) printf("%d\n", ids[i]);
    free(ids);
    ink2_tokenizer_free(t);
    gguf_close(&g);
    free(text);
    return 0;
}
