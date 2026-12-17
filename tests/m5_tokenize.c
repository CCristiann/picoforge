/* m5_tokenize GGUF [--specials] < text: the ids of stdin, comma-separated (compared with the
 * reference tokenizer by tools/m5/check_tokenizer.py). */
#include "m5_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: m5_tokenize GGUF [--specials] < text\n"); return 2; }
    Gguf g;
    gguf_open(argv[1], &g);
    M5Tokenizer *t;
    char err[256];
    if (m5_tokenizer_load(&g, &t, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    size_t cap = 1 << 20, n = 0;
    char *text = malloc(cap);
    for (size_t got; (got = fread(text + n, 1, cap - n, stdin)) > 0;) {
        n += got;
        if (n == cap) text = realloc(text, cap *= 2);
    }
    int32_t *ids = malloc((n + 16) * sizeof *ids);
    long k = m5_encode(t, text, n, argc > 2 && !strcmp(argv[2], "--specials"), ids, n + 16);
    if (k < 0) { fprintf(stderr, "encode failed\n"); return 1; }
    for (long i = 0; i < k; i++) printf(i ? ",%d" : "%d", ids[i]);
    printf("\n");
    m5_tokenizer_free(t);
    gguf_close(&g);
    return 0;
}
