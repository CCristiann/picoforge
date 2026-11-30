#include "loop_schedule.h"

size_t loop_schedule(uint32_t layers, uint32_t start, uint32_t end, uint32_t passes, LoopStep *out, size_t cap) {
    if (end <= start || end > layers || passes == 0) return 0;
    uint64_t block = end - start;
    uint64_t total = layers + (uint64_t)(passes - 1) * block;
    if (total > 65535) return 0;                       /* layer, pass and slot are 16-bit */
    size_t n = 0;
    for (uint32_t layer = 0; layer < start; layer++, n++)
        if (n < cap) out[n] = (LoopStep){(uint16_t)layer, 0, (uint16_t)layer, 0, 0};
    for (uint32_t pass = 0; pass < passes; pass++)
        for (uint32_t layer = start; layer < end; layer++, n++) {
            /* pass 0 keeps the layer's own slot; pass p >= 1 uses layers + (p-1)*block + (layer-start) */
            uint64_t slot = pass == 0 ? layer : layers + (uint64_t)(pass - 1) * block + (layer - start);
            if (n < cap)
                out[n] = (LoopStep){(uint16_t)layer, (uint16_t)pass, (uint16_t)slot,
                                    (uint8_t)(pass > 0 && layer == start), 1};
        }
    for (uint32_t layer = end; layer < layers; layer++, n++)
        if (n < cap) out[n] = (LoopStep){(uint16_t)layer, 0, (uint16_t)layer, 0, 0};
    return n;
}
