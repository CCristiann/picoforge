/* qwen4_ui.c — the Qwen3.8 summary of the chat (chat_ui.c has its pieces): the model and its expert
 * storage, the GPU memory, and the session settings. */
#include "chat.h"
#include "qwen4_run.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const GgufTensor *tensor(const Gguf *g, const char *name) {
    for (size_t i = 0; i < g->tensor_count; i++) if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}
static const char *format(const GgufTensor *t) {
    const GgufFormat *f = t ? gguf_format(t->type) : NULL;
    return f ? f->name : "?";
}
/* The expert storage of layer 0, which every trunk layer shares: "512 experts per layer in
 * IQ2_XXS/Q2_K", or for a picoforge mixed file "512 experts per layer: 486 in IQ2_XXS/Q2_K, 26 in
 * Q4_K/MXFP4" (the hot ones, tools/quant/build_mixed.py). */
static void experts(const Gguf *g, char *out, size_t cap) {
    const GgufTensor *gate = tensor(g, "blk.0.ffn_gate_exps.weight"), *down = tensor(g, "blk.0.ffn_down_exps.weight");
    const GgufTensor *hot = tensor(g, "blk.0.ffn_gate_exps_hot.weight"), *hot_down = tensor(g, "blk.0.ffn_down_exps_hot.weight");
    if (!gate || !down || gate->rank < 3) { snprintf(out, cap, "experts ?"); return; }
    size_t cold = gate->shape[2], hot_n = hot && hot->rank >= 3 ? hot->shape[2] : 0;
    if (!hot_n) snprintf(out, cap, "%zu experts per layer in %s/%s", cold, format(gate), format(down));
    else snprintf(out, cap, "%zu experts per layer: %zu in %s/%s, %zu in %s/%s", cold + hot_n, cold, format(gate),
                  format(down), hot_n, format(hot), format(hot_down));
}
void qw4_ui_summary(FILE *f, const QW4Run *r, const char *path, bool thinking, double load_s, bool color) {
    char line[512], ex[192], ctx[16];
    chat_ui_title(f, path, color);
    experts(&r->g, ex, sizeof ex);
    snprintf(line, sizeof line, "%.1f GiB · %u layers · %s", (double)r->g.file_size / 1073741824.0, r->c->trunk_blocks, ex);
    chat_ui_row(f, color, "model", line);
    uint64_t used, budget; qw4_run_memory(r, &used, &budget);
    snprintf(line, sizeof line, "%.1f of %.1f GiB in use · %s · loaded in %.1f s", (double)used / 1073741824.0,
             (double)budget / 1073741824.0, r->pool ? "routed experts streamed from the SSD" : "all weights resident", load_s);
    chat_ui_row(f, color, "GPU", line);
    const char *precision = getenv("PICOFORGE_PREFILL_PRECISION");
    chat_count(ctx, sizeof ctx, r->capacity);
    snprintf(line, sizeof line, "context %s · MTP %s · thinking %s · power %d%% · prefill %s, chunk %u", ctx,
             r->mtp ? "on" : "off", thinking ? "on" : "off", r->power, precision && *precision ? precision : "fp32",
             r->chunk < r->capacity ? r->chunk : r->capacity);
    chat_ui_row(f, color, "session", line);
    chat_ui_sampling(f, color, &r->sampler);
    chat_ui_hints(f, color);
}
