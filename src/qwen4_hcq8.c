/* HC Q8_0 pass of the weight catalog (PICOFORGE_HC_Q8): kept out of qwen4_weights.c, which the
 * catalog tests link without the GPU weight store. */
#include "qwen4_text_internal.h"
#include "qwen4_packed.h"
#include <math.h>

/* HC Q8_0 (PICOFORGE_HC_Q8=1, a model change, off by default): every F16 hyper-connection down and
 * up matrix is rewritten in Q8_0 at load (blocks of 32 along a row, ggml's rule: d = amax / 127 as
 * F16, codes round(x / d) half away from zero) into the weight store's overlay, and its catalog
 * record and binding point there. The inject vectors and the norms stay F16 and F32. Quality on
 * Qwen4-35B (bench/qwen4-35b/hc_q8_20261210): KL to BF16 0.0760 -> 0.0767. */
static float f16_bits_to_f32(uint16_t h) {   /* ggml's conversions (MIT), as tools/quant/qw4q.c */
    uint32_t w = (uint32_t)h << 16, sign = w & 0x80000000u, two_w = w + w, bits;
    float normalized, denormalized; uint32_t nb = (two_w >> 4) + (0xE0u << 23), db = (two_w >> 17) | (126u << 23);
    memcpy(&normalized, &nb, 4); memcpy(&denormalized, &db, 4);
    normalized *= 0x1.0p-112f; denormalized -= 0.5f;
    memcpy(&bits, two_w < (1u << 27) ? &denormalized : &normalized, 4);
    bits |= sign; float out; memcpy(&out, &bits, 4); return out;
}
static uint16_t f32_to_f16_bits(float f) {
    float base = (fabsf(f) * 0x1.0p+112f) * 0x1.0p-110f;
    uint32_t w, out; memcpy(&w, &f, 4);
    const uint32_t shl1_w = w + w, sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    uint32_t bb = (bias >> 1) + 0x07800000u; float bf; memcpy(&bf, &bb, 4);
    base = bf + base; memcpy(&out, &base, 4);
    const uint32_t nonsign = ((out >> 13) & 0x00007C00u) + (out & 0x00000FFFu);
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}
static bool hc_q8_name(const char *n) {
    static const char *const ends[] = {"hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight",
        "hc_ffn_up.weight", "hc_head_down.weight", "hc_head_up.weight", "output_hc_down.weight", "output_hc_up.weight"};
    size_t ln = strlen(n);
    for (size_t i = 0; i < sizeof ends / sizeof *ends; i++) {
        size_t le = strlen(ends[i]);
        if (ln >= le && !strcmp(n + ln - le, ends[i])) return true;
    }
    return false;
}
Qwen4Status qwen4_weights_hc_q8(Qwen4Weights *cat, GpuWeightStore *store, size_t *converted, Qwen4Error *e) {
    size_t n_items; const GgufPlan *plan;
    Qwen4Tensor *items = qwen4_weights_records(cat, &n_items, &plan);
    if (!items || !store || !plan) return qw4a_error(e, QW4_INVALID_ARGUMENT, "hc q8", "attached catalog required");
    size_t total = 0, count = 0;
    for (size_t i = 0; i < n_items; i++) {
        const Qwen4Tensor *t = items + i;
        if (!t->gpu || t->storage.type != 1 || !hc_q8_name(t->storage.name)) continue;
        if (t->storage.rank != 2 || t->storage.shape[0] % 32) return qw4a_error(e, QW4_SHAPE, t->storage.name, "HC Q8_0 row");
        total += t->storage.shape[0] / 32 * 34 * t->storage.shape[1]; count++;
    }
    if (converted) *converted = count;
    if (!count) return qw4a_error(e, QW4_OK, NULL, NULL);
    unsigned char *dst = gpu_weights_overlay_begin(store, total, count);
    size_t offset = 0;
    for (size_t i = 0; i < n_items; i++) {
        Qwen4Tensor *t = items + i;
        if (!t->gpu || t->storage.type != 1 || !hc_q8_name(t->storage.name)) continue;
        Qwen4CpuSpan src;
        Qwen4Status s = qwen4_weights_cpu_span(store, t->gpu, &src, e);
        if (s) return s;
        const size_t k = t->storage.shape[0], rows = t->storage.shape[1], row_bytes = k / 32 * 34;
        for (size_t r = 0; r < rows; r++)
            for (size_t b = 0; b < k / 32; b++) {
                float x[32], amax = 0;
                for (size_t j = 0; j < 32; j++) {
                    const unsigned char *h = src.data + 2 * (r * k + b * 32 + j);
                    x[j] = f16_bits_to_f32((uint16_t)(h[0] | h[1] << 8));
                    if (fabsf(x[j]) > amax) amax = fabsf(x[j]);
                }
                const float d = amax / 127.0f, id = d != 0 ? 1.0f / d : 0.0f;
                unsigned char *q = dst + offset + r * row_bytes + b * 34;
                const uint16_t hd = f32_to_f16_bits(d);
                q[0] = (unsigned char)(hd & 255); q[1] = (unsigned char)(hd >> 8);
                for (size_t j = 0; j < 32; j++) q[2 + j] = (unsigned char)(int8_t)roundf(x[j] * id);
            }
        const size_t bytes = row_bytes * rows;
        const GgufBinding *b = gpu_weights_overlay_add(store, t->gpu, 8, offset, bytes);
        const GgufFormat *f = gguf_format(8);
        t->storage = b->tensor;
        t->block_elems = f->block; t->block_bytes = f->bytes; t->row_bytes = row_bytes;
        t->plane_bytes = row_bytes * rows; t->gpu = b;
        offset += bytes;
    }
    return qw4a_error(e, QW4_OK, NULL, NULL);
}
