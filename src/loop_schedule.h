/* The order in which a looped transformer applies its stored layers, independent of any model.
 *
 * A looped model keeps L layers but runs the block [start, end) `passes` times: the layers before
 * the block once, the block pass 0, 1, ..., then the layers after it once. Each application has its
 * own cache slot (keys/values, convolution states), because pass p of layer i sees different inputs
 * than pass p-1. Slots follow Transformers' Inkling2Loop numbering (b62646bb, `cache_offset`): a
 * layer's first application uses slot = layer, extra passes are appended after the L stored layers.
 * A model's own code decides what happens at `first_of_pass` (Inkling restores the pre-loop state
 * and computes the messages of the previous pass); this table only says when. */
#ifndef PICOFORGE_LOOP_SCHEDULE_H
#define PICOFORGE_LOOP_SCHEDULE_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint16_t layer;          /* stored layer whose weights this application uses */
    uint16_t pass;           /* 0 outside the block and on its first pass */
    uint16_t slot;           /* cache slot of this application */
    uint8_t first_of_pass;   /* 1 on the block's first layer in passes >= 1 */
    uint8_t in_loop;         /* 1 when start <= layer < end */
} LoopStep;

/* Number of applications, layers + (passes - 1) * (end - start); fills out[] when it fits in cap.
 * Returns 0 for an invalid shape (end <= start, end > layers, passes 0, or a count past 65535). */
size_t loop_schedule(uint32_t layers, uint32_t start, uint32_t end, uint32_t passes, LoopStep *out, size_t cap);

#endif
