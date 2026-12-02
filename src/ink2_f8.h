/* ink2_f8.h — dense weights in 8 bits ("f5o2"): another model, opt-in (principle 2).
 *
 * The lossless packing of the BF16 matrices ends at about 12 bits per weight. This format rounds
 * them. A block of 32 weights stores its largest exponent `top` once; a weight keeps its sign, 2
 * bits of distance d from that exponent and 5 mantissa bits:
 *
 *   d = 0, 1, 2   (1 + m / 32) 2^(top - d - 127)        the three binades under the largest weight
 *   d = 3         m / 32 2^(top - 2 - 127)              the rest, on the step of the last binade
 *
 * Every such value is an exact BF16 number, and that is why this format and not a scaled int8,
 * which measured the same quality (bench/ink2/dense8_20261202): the rounded matrices can be
 * written back as BF16, so the reference, the CPU path and every kernel run the rounded model as
 * they run the original, and a kernel that reads the bytes is a lossless packing of it, checked
 * bit for bit.
 *
 * A block whose largest exponent is under 16 or is 255 (infinity, NaN) keeps its BF16 weights:
 * its head byte is 0. */
#ifndef PICOFORGE_INK2_F8_H
#define PICOFORGE_INK2_F8_H
#include <stddef.h>
#include <stdint.h>

enum { INK2_F8_BLOCK = 32 };

/* The BF16 bits that a code of a block with head `top` stands for. */
uint16_t ink2_f8_value(uint8_t top, uint8_t code);
/* Round `blocks` blocks of BF16 weights to nearest (ties to even), in parallel. head [blocks];
 * codes [blocks * 32] (not written for a block that stays); out [blocks * 32], the rounded weights
 * as BF16, or NULL. `in` and `out` may be the same. Returns the number of blocks that stay. */
size_t ink2_f8_round(const uint16_t *in, size_t blocks, uint8_t *head, uint8_t *codes, uint16_t *out);

#endif
