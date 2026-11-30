/* ink2_pack.h — BF16 matrices in 12.25 bits per weight, without loss, for the decode matvec.
 *
 * Decode is limited by the bytes it reads, and two thirds of them are BF16 weights: 1 sign bit, 8
 * exponent bits, 7 mantissa bits. Near weights have near exponents (DFloat11, arXiv 2504.11651,
 * finds 2.6 bits of information in the 8), so a block of 32 weights stores its largest exponent
 * once, in a byte, and each weight the 4-bit distance from it. A block with a weight that does not
 * fit (0.3% of the blocks of Inkling 2 Mini; also any zero) stores 0 as its exponent, and the GPU
 * reads its original BF16 weights. Every weight is recovered bit for bit.
 *
 * Layout: the exponent bytes [rows, cols / 32]; then, for each 8 weights, 3 words: their 8 bytes
 * of sign | mantissa, and their 8 distances (the first weight in the low bits). */
#ifndef PICOFORGE_INK2_PACK_H
#define PICOFORGE_INK2_PACK_H
#include "ink2_ops.h"
#include <stdbool.h>
#include <stddef.h>

/* A BF16 matrix worth packing: at least 64K weights, and cols a multiple of 256, as ink2_matvec8's
 * steps (the packed kernel keeps its order of sums, so its results are the same bits). */
bool ink2_pack_fits(const Ink2Mat *w);
size_t ink2_pack_head_bytes(const Ink2Mat *w);
size_t ink2_pack_data_bytes(const Ink2Mat *w);
/* Pack w, in parallel. Returns the number of blocks read from the BF16 weights. */
size_t ink2_pack(const Ink2Mat *w, uint8_t *head, uint32_t *data);

#endif
