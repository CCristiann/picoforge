/* Each MTLBuffer owns its own mmap. Retained command-buffer references keep
 * that mapping alive even after the store and GGUF header have been closed. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "common.h"
#include "gguf.h"
#include "qwen4_packed.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* R5.1b: pool[m] are the expert-pool regions (gate, up, down) as no-copy buffers, listed after
 * the file views as buffer ids view_count+m; streamed[] are the virtual bindings of the streamed
 * expert tensors into them (slot s of a tensor at s * expert bytes). */
enum { GPU_WEIGHTS_PREFIX_MAX = 4 };
struct GpuWeightStore { GgufPlan plan; void **buffers; void *device; void *pool[3]; GgufBinding *streamed; uint32_t slots;
                        GgufBinding prefix[GPU_WEIGHTS_PREFIX_MAX]; size_t prefix_count;
                        void *overlay; GgufBinding *overlay_bind; size_t overlay_count, overlay_cap; };
static _Atomic size_t live_mapped_bytes;

size_t gpu_weights_live_mapped_bytes(void) { return atomic_load(&live_mapped_bytes); }
const GgufPlan *gpu_weights_plan(const GpuWeightStore *s) { return &s->plan; }

GpuWeightStore *gpu_weights_open(void *device, const Gguf *g, size_t cap) { return gpu_weights_open_ex(device, g, cap, 0); }
GpuWeightStore *gpu_weights_open_ex(void *device, const Gguf *g, size_t cap, uint32_t stream_layers) {
    struct stat file;
    if (fstat(g->fd, &file) || !S_ISREG(file.st_mode) || file.st_size < 0 ||
        (size_t)file.st_size != g->file_size) die("gguf: file size changed before Metal mapping");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    if (!dev || !dev.hasUnifiedMemory) die("gguf: weight views require unified Metal memory");
    size_t max_buffer = dev.maxBufferLength;
    if (cap > max_buffer) die("gguf: requested view exceeds maxBufferLength");
    if (!cap) cap = max_buffer;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) die("gguf: cannot query host page size");
    GpuWeightStore *s = calloc(1, sizeof *s);
    if (!s) die("gguf: weight-store allocation failed");
    s->device = device;
    gguf_plan_ex(g, (size_t)page, cap, stream_layers, &s->plan);
    size_t planned = 0;
    for (size_t i = 0; i < s->plan.view_count; i++) planned = gguf_add(planned, s->plan.views[i].bytes);
    if (planned > dev.recommendedMaxWorkingSetSize)
        die("gguf: resident views exceed recommended GPU working set before runtime buffers");
    s->buffers = calloc(s->plan.view_count, sizeof *s->buffers);
    if (!s->buffers) die("gguf: buffer-list allocation failed");
    for (size_t i = 0; i < s->plan.view_count; i++) {
        const GgufView *v = &s->plan.views[i];
        void *map = mmap(NULL, v->bytes, PROT_READ, MAP_SHARED, g->fd, (off_t)v->file_offset);
        if (map == MAP_FAILED) die("gguf: resident-view mapping failed");
        id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:map length:v->bytes
            options:MTLResourceStorageModeShared deallocator:^(void *pointer, NSUInteger length) {
                munmap(pointer, length);
                atomic_fetch_sub(&live_mapped_bytes, (size_t)length);
            }];
        if (!buffer) { munmap(map, v->bytes); die("gguf: Metal rejected a resident view"); }
        atomic_fetch_add(&live_mapped_bytes, v->bytes);
        buffer.label = [NSString stringWithFormat:@"picoforge_weights_%zu", i];
        s->buffers[i] = (__bridge_retained void *)buffer;
    }
    return s;
}

const GgufBinding *gpu_weights_find(const GpuWeightStore *s, const char *name) {
    for (size_t i = 0; i < s->plan.weight_count; i++)
        if (!strcmp(s->plan.weights[i].tensor.name, name)) return &s->plan.weights[i];
    return NULL; /* includes the intentionally disk-only n-gram table */
}

void gpu_weights_attach_pool(GpuWeightStore *s, void *const region[3], const size_t region_bytes[3], uint32_t slots) {
    if (!s->plan.streamed_count || s->streamed || !slots) die("gguf: expert pool attach without streamed tensors");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)s->device;
    for (int m = 0; m < 3; m++) {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:region[m] length:region_bytes[m]
            options:MTLResourceStorageModeShared deallocator:nil];   /* the pool owns the memory */
        if (!b) die("gguf: Metal rejected an expert-pool region");
        b.label = [NSString stringWithFormat:@"picoforge_expert_pool_%d", m];
        s->pool[m] = (__bridge_retained void *)b;
    }
    s->streamed = calloc(s->plan.streamed_count, sizeof *s->streamed);
    if (!s->streamed) die("gguf: streamed-binding allocation failed");
    for (size_t i = 0; i < s->plan.streamed_count; i++) {
        const GgufTensor *t = &s->plan.streamed[i];
        static const char *const kind[3] = {"_gate_exps.", "_up_exps.", "_down_exps."};
        int m = -1;
        for (int k = 0; k < 3; k++) if (strstr(t->name, kind[k])) m = k;
        if (m < 0 || t->rank != 3 || !t->shape[2] || t->bytes % t->shape[2]) die("gguf: streamed tensor shape: %s", t->name);
        const size_t expert = t->bytes / t->shape[2];
        if ((size_t)slots * expert > region_bytes[m]) die("gguf: expert pool smaller than its slots: %s", t->name);
        GgufBinding *b = &s->streamed[i];
        *b = (GgufBinding){*t, s->plan.view_count + (size_t)m, 0, &s->plan};
        b->tensor.shape[2] = slots; b->tensor.bytes = (size_t)slots * expert;
    }
    s->slots = slots;
}
/* Decode VIII: the first `rows` rows of a resident 2-D tensor (GGUF shape [k, n]: rows of k
 * elements, n of them, each row_bytes = bytes / n) as a binding of its own, in the same buffer at
 * the same offset; the MTP drafts read a prefix of the LM head through it. The record lives in the
 * store (a short append-only list), so qwen4_weights_cpu_span accepts it like a catalog entry. The
 * same tensor and rows return the same record. NULL: not a live resident 2-D tensor, rows not in
 * [1, n), or the list is full. */
const GgufBinding *gpu_weights_prefix(const GpuWeightStore *cs, const GgufBinding *b, size_t rows) {
    GpuWeightStore *s = (GpuWeightStore *)cs;   /* the list is bookkeeping, the weights stay read-only */
    bool live = false;
    for (size_t i = 0; s && b && i < s->plan.weight_count; i++) if (b == &s->plan.weights[i]) live = true;
    if (!live || b->tensor.rank != 2 || !rows || rows >= b->tensor.shape[1] || b->tensor.bytes % b->tensor.shape[1])
        return NULL;
    const size_t row_bytes = b->tensor.bytes / b->tensor.shape[1];
    for (size_t i = 0; i < s->prefix_count; i++)
        if (!strcmp(s->prefix[i].tensor.name, b->tensor.name) && s->prefix[i].tensor.shape[1] == rows) return &s->prefix[i];
    if (s->prefix_count == GPU_WEIGHTS_PREFIX_MAX) return NULL;
    GgufBinding *p = &s->prefix[s->prefix_count++];
    *p = *b;
    p->tensor.shape[1] = rows; p->tensor.bytes = rows * row_bytes;
    return p;
}
/* HC Q8_0 (PICOFORGE_HC_Q8): tensors the loader rewrites in another format live in one shared
 * buffer after the views and the pool (buffer id view_count + 3). begin allocates it and returns
 * its host memory for the caller to fill; add registers a binding for `bytes` at `offset` with the
 * base tensor's name and shape and the new type. The records are allocated at begin and never
 * move, so their addresses can be handed out. */
void *gpu_weights_overlay_begin(GpuWeightStore *s, size_t bytes, size_t tensors) {
    if (s->overlay || !bytes || !tensors) die("gguf: overlay begun twice or empty");
    id<MTLDevice> dev = (__bridge id<MTLDevice>)s->device;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) die("gguf: overlay buffer allocation failed");
    b.label = @"picoforge_weight_overlay";
    s->overlay = (__bridge_retained void *)b;
    s->overlay_bind = calloc(tensors, sizeof *s->overlay_bind);
    if (!s->overlay_bind) die("gguf: overlay records allocation failed");
    s->overlay_cap = tensors;
    return b.contents;
}
const GgufBinding *gpu_weights_overlay_add(GpuWeightStore *s, const GgufBinding *base, uint32_t type,
                                           size_t offset, size_t bytes) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)s->overlay;
    if (!b || s->overlay_count == s->overlay_cap || offset > b.length || bytes > b.length - offset)
        die("gguf: overlay binding outside its buffer");
    GgufBinding *r = &s->overlay_bind[s->overlay_count++];
    *r = *base;
    r->tensor.type = type; r->tensor.bytes = bytes; r->tensor.file_offset = 0;
    r->buffer_id = s->plan.view_count + 3; r->offset = offset; r->owner = &s->plan;
    return r;
}
void *gpu_weights_overlay_buffer(const GpuWeightStore *s) { return s ? s->overlay : NULL; }
const GgufBinding *gpu_weights_streamed(const GpuWeightStore *s, const char *name) {
    for (size_t i = 0; s->streamed && i < s->plan.streamed_count; i++)
        if (!strcmp(s->streamed[i].tensor.name, name)) return &s->streamed[i];
    return NULL;
}
uint32_t gpu_weights_stream_slots(const GpuWeightStore *s) { return s->slots; }
size_t gpu_weights_pool_buffers(const GpuWeightStore *s, void *out[3]) {
    for (int m = 0; m < 3; m++) out[m] = s->pool[m];
    return s->pool[0] ? 3 : 0;
}

void *gpu_weights_buffer(const GpuWeightStore *s, const GgufBinding *b) {
    if (b && b->owner == &s->plan && s->overlay && b->buffer_id == s->plan.view_count + 3) {
        id<MTLBuffer> o = (__bridge id<MTLBuffer>)s->overlay;
        if (b->offset > o.length || b->tensor.bytes > o.length - b->offset) die("gguf: overlay binding exceeds its buffer");
        return s->overlay;
    }
    if (b && b->owner == &s->plan && s->pool[0] && b->buffer_id >= s->plan.view_count && b->buffer_id < s->plan.view_count + 3) {
        id<MTLBuffer> pool = (__bridge id<MTLBuffer>)s->pool[b->buffer_id - s->plan.view_count];
        if (b->offset || b->tensor.bytes > pool.length) die("gguf: streamed binding exceeds its pool");
        return s->pool[b->buffer_id - s->plan.view_count];
    }
    if (!b || b->owner != &s->plan || b->buffer_id >= s->plan.view_count)
        die("gguf: binding belongs to a different store");
    const GgufView *v = &s->plan.views[b->buffer_id];
    if (b->offset > v->bytes || b->tensor.bytes > v->bytes - b->offset)
        die("gguf: binding exceeds its view");
    return s->buffers[b->buffer_id]; /* borrowed; the command encoder retains it */
}

Qwen4Status qwen4_weights_cpu_span(const GpuWeightStore *s,
        const GgufBinding *b, Qwen4CpuSpan *out, Qwen4Error *err) {
    Qwen4Status status = QW4_OK;
    if (err) memset(err, 0, sizeof *err);
    if (out) *out = (Qwen4CpuSpan){0};
    if (!s || !b || !out) status = QW4_INVALID_ARGUMENT;
    else if (b->owner != &s->plan) status = QW4_OWNER;
    else {
        /* Accept a live catalog record, not a forged/copy-by-value binding. */
        bool found = false;
        for (size_t i = 0; i < s->plan.weight_count; i++)
            if (b == &s->plan.weights[i]) { found = true; break; }
        for (size_t i = 0; s->streamed && !found && i < s->plan.streamed_count; i++)
            if (b == &s->streamed[i]) found = true;   /* R5.1b: a virtual binding into the expert pool */
        for (size_t i = 0; !found && i < s->prefix_count; i++)
            if (b == &s->prefix[i]) found = true;     /* Decode VIII: a row prefix of a resident tensor */
        for (size_t i = 0; !found && i < s->overlay_count; i++)
            if (b == &s->overlay_bind[i]) found = true;   /* HC Q8_0: a tensor rewritten at load */
        if (!found) status = QW4_OWNER;
        else if (s->overlay && b->buffer_id == s->plan.view_count + 3) {
            id<MTLBuffer> o = (__bridge id<MTLBuffer>)s->overlay;
            if (b->offset > o.length || b->tensor.bytes > o.length - b->offset) status = QW4_RANGE;
            else *out = (Qwen4CpuSpan){(const unsigned char *)o.contents + b->offset, b->tensor.bytes};
        }
        else if (b->buffer_id >= s->plan.view_count && b->buffer_id < s->plan.view_count + 3 && s->pool[0]) {
            id<MTLBuffer> pool = (__bridge id<MTLBuffer>)s->pool[b->buffer_id - s->plan.view_count];
            if (b->offset || b->tensor.bytes > pool.length) status = QW4_RANGE;
            else *out = (Qwen4CpuSpan){(const unsigned char *)pool.contents, b->tensor.bytes};
        }
        else if (b->buffer_id >= s->plan.view_count) status = QW4_RANGE;
        else {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)s->buffers[b->buffer_id];
            size_t bytes = (size_t)buffer.length;
            if (b->offset > bytes || b->tensor.bytes > bytes - b->offset)
                status = QW4_RANGE;
            else *out = (Qwen4CpuSpan){(const unsigned char *)buffer.contents + b->offset,
                                       b->tensor.bytes};
        }
    }
    if (err) {
        err->code = status;
        if (status != QW4_OK) {
            snprintf(err->subject, sizeof err->subject, "weight CPU span");
            snprintf(err->detail, sizeof err->detail, "invalid argument, owner or bounds");
        }
    }
    return status;
}

void gpu_weights_close(GpuWeightStore *s) {
    if (!s) return;
    for (size_t i = 0; i < s->plan.view_count; i++) CFRelease(s->buffers[i]);
    for (int m = 0; m < 3; m++) if (s->pool[m]) CFRelease(s->pool[m]);
    if (s->overlay) CFRelease(s->overlay);
    free(s->buffers); free(s->streamed); free(s->overlay_bind);
    gguf_plan_free(&s->plan);
    free(s);
}
