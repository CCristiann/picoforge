/* ink2_f8_round IN OUT: IN is uint16 BF16 weights (a multiple of 32); OUT gets the rounded BF16
 * weights, then one head byte per block, then one code byte per weight (tests/test_ink2_f8.py). */
#include "ink2_f8.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: ink2_f8_round IN OUT\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fseek(f, 0, SEEK_END)) { perror(argv[1]); return 1; }
    size_t n = (size_t)ftell(f) / 2, blocks = n / INK2_F8_BLOCK;
    rewind(f);
    uint16_t *in = malloc(n * 2 + 1), *out = malloc(n * 2 + 1);
    uint8_t *head = malloc(blocks + 1), *codes = calloc(n + 1, 1);
    if (!in || !out || !head || !codes || n % INK2_F8_BLOCK || fread(in, 2, n, f) != n) { fprintf(stderr, "bad input\n"); return 1; }
    fclose(f);
    size_t stay = ink2_f8_round(in, blocks, head, codes, out);
    f = fopen(argv[2], "wb");
    if (!f || fwrite(out, 2, n, f) != n || fwrite(head, 1, blocks, f) != blocks || fwrite(codes, 1, n, f) != n || fclose(f)) { perror(argv[2]); return 1; }
    printf("%zu\n", stay);
    free(in); free(out); free(head); free(codes);
    return 0;
}
