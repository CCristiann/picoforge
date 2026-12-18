/* m5_pool.c — see m5_pool.h. One owner per slot, a direct (layer, expert) -> slot table, an LRU
 * list of unpinned slots. */
#include "m5_pool.h"
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define NONE 0xffffffffu

struct M5Pool {
    int fd;
    uint32_t layers, experts, slots;
    const uint64_t *offsets;
    uint64_t *offset_copy;
    size_t bytes[2], region_bytes[2];
    uint8_t *region[2];
    uint32_t *where;              /* [layers * experts] -> slot, NONE if absent */
    uint32_t *owner;              /* [slots] -> layer * experts + expert, NONE if free */
    uint32_t *pins;               /* [slots] */
    uint32_t *prev, *next;        /* LRU list of unpinned slots holding an expert; head = evicted first */
    uint32_t *free_slots, n_free; /* slots that hold no expert */
    uint32_t head, tail, used;    /* used: slots that hold an expert */
    pthread_mutex_t lock;         /* the warm-up thread and the decode share the pool */
    M5PoolStats stats;
};

static void lru_remove(M5Pool *p, uint32_t s) {
    if (p->prev[s] != NONE) p->next[p->prev[s]] = p->next[s]; else if (p->head == s) p->head = p->next[s];
    if (p->next[s] != NONE) p->prev[p->next[s]] = p->prev[s]; else if (p->tail == s) p->tail = p->prev[s];
    p->prev[s] = p->next[s] = NONE;
}

static void lru_push_front(M5Pool *p, uint32_t s) {      /* evicted first */
    p->next[s] = p->head;
    p->prev[s] = NONE;
    if (p->head != NONE) p->prev[p->head] = s; else p->tail = s;
    p->head = s;
}
static void lru_push(M5Pool *p, uint32_t s) {            /* most recent at the tail */
    p->prev[s] = p->tail;
    p->next[s] = NONE;
    if (p->tail != NONE) p->next[p->tail] = s; else p->head = s;
    p->tail = s;
}

M5Pool *m5_pool_create(int fd, const uint64_t *offsets, uint32_t layers, uint32_t experts,
                       const size_t bytes[2], uint32_t slots) {
    M5Pool *p = calloc(1, sizeof *p);
    if (!p || !slots) { free(p); return NULL; }
    p->fd = fd; p->layers = layers; p->experts = experts; p->slots = slots;
    p->offset_copy = malloc((size_t)layers * 2 * sizeof(uint64_t));
    p->where = malloc((size_t)layers * experts * sizeof(uint32_t));
    p->owner = malloc(slots * sizeof(uint32_t));
    p->pins = calloc(slots, sizeof(uint32_t));
    p->prev = malloc(slots * sizeof(uint32_t));
    p->next = malloc(slots * sizeof(uint32_t));
    p->free_slots = malloc(slots * sizeof(uint32_t));
    if (!p->offset_copy || !p->where || !p->owner || !p->pins || !p->prev || !p->next || !p->free_slots) { m5_pool_destroy(p); return NULL; }
    memcpy(p->offset_copy, offsets, (size_t)layers * 2 * sizeof(uint64_t));
    p->offsets = p->offset_copy;
    const size_t page = (size_t)getpagesize();
    for (int m = 0; m < 2; m++) {
        p->bytes[m] = bytes[m];
        p->region_bytes[m] = (bytes[m] * slots + page - 1) / page * page;
        void *r = mmap(NULL, p->region_bytes[m], PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (r == MAP_FAILED) { m5_pool_destroy(p); return NULL; }
        p->region[m] = r;
    }
    memset(p->where, 0xff, (size_t)layers * experts * sizeof(uint32_t));
    pthread_mutex_init(&p->lock, NULL);
    p->head = p->tail = NONE;
    for (uint32_t s = 0; s < slots; s++) { p->owner[s] = NONE; p->prev[s] = p->next[s] = NONE; p->free_slots[slots - 1 - s] = s; }
    p->n_free = slots;
    return p;
}

void m5_pool_destroy(M5Pool *p) {
    if (!p) return;
    if (p->offset_copy) pthread_mutex_destroy(&p->lock);
    for (int m = 0; m < 2; m++) if (p->region[m]) munmap(p->region[m], p->region_bytes[m]);
    free(p->offset_copy); free(p->where); free(p->owner); free(p->pins); free(p->prev); free(p->next); free(p->free_slots);
    free(p);
}

typedef struct { M5Pool *p; uint32_t layer; const uint32_t *slot, *expert; size_t n; int failed; } Reads;

static void read_one(void *ctx, size_t i) {
    Reads *r = ctx;
    const size_t m = i % 2, k = i / 2;
    M5Pool *p = r->p;
    uint8_t *dst = p->region[m] + (size_t)r->slot[k] * p->bytes[m];
    const uint64_t src = p->offsets[r->layer * 2 + m] + (uint64_t)r->expert[k] * p->bytes[m];
    size_t done = 0;
    while (done < p->bytes[m]) {
        const ssize_t got = pread(p->fd, dst + done, p->bytes[m] - done, (off_t)(src + done));
        if (got <= 0) { __atomic_store_n(&r->failed, 1, __ATOMIC_RELAXED); return; }
        done += (size_t)got;
    }
}

static int acquire_locked(M5Pool *p, uint32_t layer, const int32_t *experts, size_t n, uint32_t *slots);

int m5_pool_acquire(M5Pool *p, uint32_t layer, const int32_t *experts, size_t n, uint32_t *slots) {
    pthread_mutex_lock(&p->lock);
    const int rc = acquire_locked(p, layer, experts, n, slots);
    pthread_mutex_unlock(&p->lock);
    return rc;
}

static void release_locked(M5Pool *p, const uint32_t *slots, size_t n, int front);

static int acquire_locked(M5Pool *p, uint32_t layer, const int32_t *experts, size_t n, uint32_t *slots) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint32_t *miss_slot = malloc((n ? n : 1) * sizeof(uint32_t)), *miss_expert = malloc((n ? n : 1) * sizeof(uint32_t));
    size_t misses = 0, pinned = 0;
    if (!miss_slot || !miss_expert) { free(miss_slot); free(miss_expert); return -1; }
    for (size_t i = 0; i < n; i++) {
        const uint32_t e = (uint32_t)experts[i], key = layer * p->experts + e;
        uint32_t s = p->where[key];
        if (s == NONE) {
            if (p->n_free) {
                s = p->free_slots[--p->n_free];
                p->used++;
            } else {
                s = p->head;                              /* the first unpinned slot in eviction order */
                if (s == NONE) goto fail;
                lru_remove(p, s);
                p->where[p->owner[s]] = NONE;
                p->stats.evictions++;
            }
            p->owner[s] = key;
            p->where[key] = s;
            miss_slot[misses] = s;
            miss_expert[misses++] = e;
            p->stats.misses++;
        } else {
            if (!p->pins[s]) lru_remove(p, s);
            p->stats.hits++;
        }
        p->pins[s]++;
        slots[i] = s;
        pinned = i + 1;
    }
    if (misses) {
        Reads r = {p, layer, miss_slot, miss_expert, misses, 0};
        dispatch_apply_f(misses * 2, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &r, read_one);
        p->stats.bytes_read += misses * (p->bytes[0] + p->bytes[1]);
        if (r.failed) {
            for (size_t i = 0; i < misses; i++) { p->where[p->owner[miss_slot[i]]] = NONE; p->owner[miss_slot[i]] = NONE; p->used--; }
            goto fail;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    p->stats.acquire_ns += (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ull + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
    free(miss_slot); free(miss_expert);
    return 0;
fail:
    release_locked(p, slots, pinned, 0);
    free(miss_slot); free(miss_expert);
    return -1;
}

void m5_pool_release(M5Pool *p, const uint32_t *slots, size_t n) {
    pthread_mutex_lock(&p->lock);
    release_locked(p, slots, n, 0);
    pthread_mutex_unlock(&p->lock);
}

uint32_t m5_pool_prefetch(M5Pool *p, uint32_t layer, const int32_t *experts, size_t n) {
    uint32_t slots[64];
    if (n > 64) n = 64;
    pthread_mutex_lock(&p->lock);
    const uint64_t before = p->stats.misses;
    const int rc = acquire_locked(p, layer, experts, n, slots);
    if (!rc) release_locked(p, slots, n, 0);
    const uint32_t read = (uint32_t)(p->stats.misses - before);
    p->stats.prefetched += rc ? 0 : read;
    pthread_mutex_unlock(&p->lock);
    return read;
}

void m5_pool_release_first(M5Pool *p, const uint32_t *slots, size_t n) {
    pthread_mutex_lock(&p->lock);
    release_locked(p, slots, n, 1);
    pthread_mutex_unlock(&p->lock);
}

static void release_locked(M5Pool *p, const uint32_t *slots, size_t n, int front) {
    for (size_t i = 0; i < n; i++) {
        const uint32_t s = slots[i];
        if (!p->pins[s] || --p->pins[s]) continue;
        if (p->owner[s] == NONE) p->free_slots[p->n_free++] = s;   /* a read that failed */
        else if (front) lru_push_front(p, s);
        else lru_push(p, s);
    }
}

void *m5_pool_region(const M5Pool *p, int matrix, size_t *bytes) {
    if (bytes) *bytes = p->region_bytes[matrix];
    return p->region[matrix];
}

uint32_t m5_pool_slots(const M5Pool *p) { return p->slots; }

/* Fills free slots only (never evicts): `count` experts of `layer` starting at expert `first`.
 * Returns how many it loaded, 0 when the pool is full. */
uint32_t m5_pool_warm(M5Pool *p, uint32_t layer, uint32_t first, uint32_t count) {
    int32_t ids[16];
    uint32_t slots[16], n = 0;
    pthread_mutex_lock(&p->lock);
    for (uint32_t e = first; e < first + count && e < p->experts && n < 16; e++)
        if (p->where[layer * p->experts + e] == NONE && p->used + n < p->slots) ids[n++] = (int32_t)e;
    if (n && acquire_locked(p, layer, ids, n, slots) == 0) release_locked(p, slots, n, 0);
    else n = 0;
    pthread_mutex_unlock(&p->lock);
    return n;
}

uint32_t m5_pool_used(M5Pool *p) {
    pthread_mutex_lock(&p->lock);
    const uint32_t u = p->used;
    pthread_mutex_unlock(&p->lock);
    return u;
}
M5PoolStats m5_pool_stats(const M5Pool *p) { return p->stats; }
