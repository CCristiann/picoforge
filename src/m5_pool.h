/* m5_pool.h — the routed experts of Mistral 5 Nano kept in a bounded pool of slots, read from the
 * GGUF when missing (the Qwen R5 design, for two matrices per expert: w1 and w2).
 *
 * Region m (0: w1, 1: w2) holds `slots` expert slices back to back, so a kernel that reads expert
 * slot s at s * bytes[m] reads the pool as it would read the full tensor. Experts acquired for the
 * current token stay pinned until released; the least recently used unpinned slot is evicted on a
 * miss. Misses of one acquire are read in parallel. Plain C, no Metal: the regions are anonymous
 * page-aligned mappings, wrapped by the caller as no-copy MTLBuffers. */
#ifndef PICOFORGE_M5_POOL_H
#define PICOFORGE_M5_POOL_H
#include <stddef.h>
#include <stdint.h>

typedef struct M5Pool M5Pool;
typedef struct { uint64_t hits, misses, evictions, bytes_read, acquire_ns, prefetched; } M5PoolStats;

/* offsets[l * 2 + m]: file offset of MoE layer l's tensor m; bytes[m]: one expert's slice. */
M5Pool *m5_pool_create(int fd, const uint64_t *offsets, uint32_t layers, uint32_t experts,
                       const size_t bytes[2], uint32_t slots);
void m5_pool_destroy(M5Pool *);
/* Makes the n experts of `layer` resident and pins them; slots[i] is where experts[i] lives
 * (n is at most the slot count).
 * Returns 0, or -1 when no slot can be freed or a read fails (nothing stays pinned). */
int m5_pool_acquire(M5Pool *, uint32_t layer, const int32_t *experts, size_t n, uint32_t *slots);
void m5_pool_release(M5Pool *, const uint32_t *slots, size_t n);
/* The same, but the slots become the first to evict: a prefill runs the layers in a cycle, so the
 * layer just finished is the one needed furthest ahead (keeping it, as LRU does, evicts what the
 * next command needs first once its experts outnumber the slots). */
void m5_pool_release_first(M5Pool *, const uint32_t *slots, size_t n);
/* Makes up to 64 experts of `layer` resident without keeping them pinned (evicting as an acquire
 * does); returns how many it read. Holds the pool's lock while it reads, so an acquire of the same
 * experts waits for those reads instead of repeating them. */
uint32_t m5_pool_prefetch(M5Pool *, uint32_t layer, const int32_t *experts, size_t n);
void *m5_pool_region(const M5Pool *, int matrix, size_t *bytes);
uint32_t m5_pool_slots(const M5Pool *);
/* Warm-up: loads up to `count` (<= 16) missing experts of `layer` from `first` into free slots,
 * never evicting; returns how many. m5_pool_used: slots holding an expert. Thread-safe, as are
 * acquire and release. */
uint32_t m5_pool_warm(M5Pool *, uint32_t layer, uint32_t first, uint32_t count);
uint32_t m5_pool_used(M5Pool *);
M5PoolStats m5_pool_stats(const M5Pool *);
#endif
