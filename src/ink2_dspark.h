/* DSpark, the draft model of Inkling 2 Mini (tools/ink2/dspark.py is its FP32 reference): its
 * metadata and weights, from the GGUF that tools/ink2/convert_dspark.py writes. A draft only changes
 * the speed, never the tokens: the target verifies every one. */
#ifndef PICOFORGE_INK2_DSPARK_H
#define PICOFORGE_INK2_DSPARK_H
#include "gguf.h"
#include "ink2_config.h"

enum { INK2_DSPARK_LAYERS = 8, INK2_DSPARK_VISITS = 4, INK2_DSPARK_BLOCK = 8 };

typedef struct {
    uint32_t layers, hidden, heads, kv_heads, head_dim, ffn, window, block, rank, vocab;
    uint32_t visits[INK2_DSPARK_VISITS];    /* target states: the input of application v, or, for v = all of them, the final one */
    uint8_t local[INK2_DSPARK_LAYERS];      /* layers that see only the last `window` context tokens */
    float eps, rope_base;
} Ink2DsparkConfig;

typedef struct {
    Ink2DsparkConfig c;
    Gguf g;
} Ink2Dspark;

/* Opens the file and checks every tensor, and that the drafter fits `target` (whose schedule has
 * `steps` layer applications; first_of_pass[v] != 0: application v restarts from the pre-loop
 * state, so its input is not the output of v - 1 and cannot be visited). 0, or -1 with a message.
 * Like gguf_open, exits on a file that is not a valid GGUF. */
int ink2_dspark_open(const char *path, const Ink2Config *target, size_t steps, const uint8_t *first_of_pass,
                     Ink2Dspark *d, char *err, size_t errcap);
void ink2_dspark_close(Ink2Dspark *d);

#endif
