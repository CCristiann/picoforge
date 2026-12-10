/* Bounded GGUF v3 decoding. This interface does not imply model inference. */
#ifndef PICOFORGE_GGUF_H
#define PICOFORGE_GGUF_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const unsigned char *data;
    size_t size, pos;
} GgufCursor;

size_t gguf_add(size_t a, size_t b);
size_t gguf_mul(size_t a, size_t b);
const unsigned char *gguf_bytes(GgufCursor *c, size_t n);
uint64_t gguf_uint(GgufCursor *c, size_t width);
const unsigned char *gguf_string(GgufCursor *c, size_t *length);
void gguf_name(GgufCursor *c, char *out, size_t capacity);
void gguf_skip_value(GgufCursor *c, uint32_t type);

typedef struct { uint32_t id; const char *name; size_t block, bytes; } GgufFormat;
typedef struct {
    char name[128];
    uint32_t type, rank;
    size_t shape[4], file_offset, bytes;
} GgufTensor;
typedef struct { char name[128]; uint32_t type; size_t offset, bytes; } GgufMetadata;
typedef struct {
    int fd;
    char architecture[32];           /* general.architecture: one of those in gguf.c */
    void *header;                    /* owns only a bounded, CPU-only mapping */
    size_t header_size, file_size, data_offset, tensor_count, metadata_count;
    GgufTensor *tensors;              /* owned, sorted by file offset */
    GgufMetadata *metadata;           /* owned; values borrow header bytes */
} Gguf;

const GgufFormat *gguf_format(uint32_t id);
void gguf_open(const char *path, Gguf *g);
void gguf_close(Gguf *g);
void gguf_inspect(const Gguf *g);
/* The metadata value `key`: false (or -1) if it is missing or of another type. gguf_u32s reads an
 * array of at most `most` uint32 values and returns its length. */
bool gguf_u32(const Gguf *g, const char *key, uint32_t *out);
bool gguf_f32(const Gguf *g, const char *key, float *out);
long gguf_u32s(const Gguf *g, const char *key, uint32_t *out, size_t most);
/* The bytes of the string `key` (not NUL-terminated, inside the mapped header), or NULL. */
const char *gguf_text(const Gguf *g, const char *key, size_t *length);

typedef struct { size_t file_offset, bytes; } GgufView;
typedef struct GgufPlan GgufPlan;
typedef struct {
    GgufTensor tensor;               /* copy: physical shape and packed format */
    size_t buffer_id, offset;        /* one tensor always fits in one view */
    const GgufPlan *owner;           /* borrowed; valid until the plan is freed */
} GgufBinding;
struct GgufPlan {
    const Gguf *source;              /* identity witness only; never dereferenced */
    GgufView *views;
    GgufBinding *weights;            /* plan owns descriptors; no header borrows */
    size_t view_count, weight_count, page_size, file_size;
    GgufTensor disk_table;           /* bytes == 0 when absent; never GPU-bound */
    GgufTensor *streamed;            /* R5.1b: routed-expert tensors kept out of every view (read by pread) */
    size_t streamed_count;
};
void gguf_plan(const Gguf *g, size_t page_size, size_t buffer_limit, GgufPlan *plan);
/* stream_layers > 0: the gate/up/down expert tensors of blk.0 .. blk.(stream_layers-1) get no view
 * (their interior pages are never mapped) and are listed in plan->streamed. 0 = gguf_plan. */
void gguf_plan_ex(const Gguf *g, size_t page_size, size_t buffer_limit, uint32_t stream_layers, GgufPlan *plan);
/* The streamed tensor of `layer`, matrix 0 gate, 1 up, 2 down; NULL if that tensor is not streamed. */
const GgufTensor *gguf_plan_streamed(const GgufPlan *plan, uint32_t layer, int matrix);
void gguf_plan_free(GgufPlan *plan);

typedef struct GpuWeightStore GpuWeightStore;
/* device is the borrowed Metal device from metal_device(). Zero cap means the
 * device limit. Command buffers must retain resources through completion. */
GpuWeightStore *gpu_weights_open(void *device, const Gguf *g, size_t buffer_cap);
GpuWeightStore *gpu_weights_open_ex(void *device, const Gguf *g, size_t buffer_cap, uint32_t stream_layers);
/* R5.1b: the expert pool's three regions (gate, up, down; page-aligned, owned by the caller and
 * outliving the store) become GPU buffers, and each streamed tensor gets a virtual binding into its
 * region with `slots` experts: a kernel reads slot s where the resident tensor has expert s. */
void gpu_weights_attach_pool(GpuWeightStore *store, void *const region[3], const size_t region_bytes[3], uint32_t slots);
const GgufBinding *gpu_weights_streamed(const GpuWeightStore *store, const char *name);   /* NULL: resident */
uint32_t gpu_weights_stream_slots(const GpuWeightStore *store);                           /* 0: no pool */
size_t gpu_weights_pool_buffers(const GpuWeightStore *store, void *buffers[3]);           /* 3 or 0 */
const GgufPlan *gpu_weights_plan(const GpuWeightStore *store);
const GgufBinding *gpu_weights_find(const GpuWeightStore *store, const char *name);
const GgufBinding *gpu_weights_prefix(const GpuWeightStore *store, const GgufBinding *b, size_t rows); /* first rows of a 2-D tensor */
/* Tensors rewritten at load in another format (PICOFORGE_HC_Q8): one shared buffer, bindings into it. */
void *gpu_weights_overlay_begin(GpuWeightStore *store, size_t bytes, size_t tensors);
const GgufBinding *gpu_weights_overlay_add(GpuWeightStore *store, const GgufBinding *base, uint32_t type,
                                           size_t offset, size_t bytes);
void *gpu_weights_overlay_buffer(const GpuWeightStore *store);
void *gpu_weights_buffer(const GpuWeightStore *store, const GgufBinding *binding);
void gpu_weights_close(GpuWeightStore *store);
size_t gpu_weights_live_mapped_bytes(void); /* virtual map spans, NOT physical RAM */
#endif
