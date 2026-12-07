/* pf_cache.c — see pf_cache.h. */
#include "pf_cache.h"
#include "pf_ink.h"
#include "common.h"
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <unistd.h>

typedef struct {
    char magic[8];                    /* "PFKVC02"; "PFKVC01" ends before `parent` */
    uint32_t capacity, mtp;
    uint64_t n, model_id, last_count;
    uint64_t parent;                  /* tokens of the entry this one is written against; 0: none */
} Header;

/* The model and the hash of the token ids name the file: one prefix of one model is one file,
 * and models sharing the directory never replace each other's entries. */
static void entry_path(const PfCache *c, const PfSession *s, const int32_t *ids, size_t n, char out[PATH_MAX]) {
    snprintf(out, PATH_MAX, "%s/%016llx-%016llx-%zu.pfc", c->dir, (unsigned long long)s->model_id,
             (unsigned long long)fnv1a(ids, n*sizeof *ids), n);
}

bool pf_cache_open(PfCache *c, const char *dir, uint64_t budget, uint64_t free_bytes, size_t min_tokens) {
    *c = (PfCache){.budget = budget, .free = free_bytes, .min_tokens = min_tokens};
    const char *env = getenv("PICOFORGE_KV_CACHE"), *home = getenv("HOME");
    if (dir) snprintf(c->dir, sizeof c->dir, "%s", dir);
    else if (env && *env) snprintf(c->dir, sizeof c->dir, "%s", env);
    else if (home && *home) {
        snprintf(c->dir, sizeof c->dir, "%s/.picoforge", home); mkdir(c->dir, 0700);
        snprintf(c->dir, sizeof c->dir, "%s/.picoforge/kv-cache", home);
    } else return false;
    c->on = !mkdir(c->dir, 0700) || errno == EEXIST;
    return c->on;
}

/* The header and ids of an entry that fits this graph, or NULL. */
static FILE *entry_open(const PfSession *s, const char *path, Header *h, int32_t **ids) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    setvbuf(f, NULL, _IOFBF, 1u << 20);
    *ids = NULL;
    h->parent = 0;
    bool old = fread(h, offsetof(Header, parent), 1, f) == 1 && !memcmp(h->magic, "PFKVC01", 8);
    if (!old && (memcmp(h->magic, "PFKVC02", 8) || fread(&h->parent, sizeof h->parent, 1, f) != 1)) { fclose(f); return NULL; }
    if (h->capacity != s->run.capacity || h->mtp != (uint32_t)s->run.mtp || h->model_id != s->model_id || !h->n ||
        h->n > h->capacity || h->parent >= h->n || (h->parent && s->ink)) { fclose(f); return NULL; }
    *ids = malloc(h->n*sizeof **ids);
    if (!*ids) die("out of memory");
    if (fread(*ids, sizeof **ids, h->n, f) != h->n) { free(*ids); *ids = NULL; fclose(f); return NULL; }
    return f;
}

/* The entry that holds exactly ids[0..n), opened after its ids, or NULL. */
static FILE *entry_find(const PfCache *c, const PfSession *s, const int32_t *ids, size_t n, Header *h) {
    char path[PATH_MAX]; int32_t *saved;
    entry_path(c, s, ids, n, path);
    FILE *f = entry_open(s, path, h, &saved);
    bool same = f && h->n == n && !memcmp(saved, ids, n*sizeof *ids);
    if (f) free(saved);
    if (f && !same) { fclose(f); f = NULL; }
    return f;
}

/* An entry is written against a parent, an earlier entry of the same conversation: only the
 * state blocks that differ are stored (qwen4_gpu_state_write), so a conversation checkpointed
 * several times costs about its own length once. The parent is named by its token count: its
 * tokens are the first `parent` of ours. Loading needs the whole chain of ancestors.
 *
 * Eviction goes by age, so an ancestor must never be older than its descendants: whenever an
 * entry is saved or loaded its ancestors are touched after it (chain_close). */
typedef FILE *Chain[QW4_STATE_BASES+1];
static void chain_close(Chain chain, bool touch) {
    for (int i = 0; chain[i]; i++) { if (touch) futimes(fileno(chain[i]), NULL); fclose(chain[i]); }
    chain[0] = NULL;
}
/* The entry of ids[0..n) and its ancestors, each opened at its state; *first: the entry's
 * header. False (nothing open) if one is missing or the chain is longer than the engine reads.
 * n 0: an empty chain. */
static bool chain_open(const PfCache *c, const PfSession *s, const int32_t *ids, size_t n, Chain chain, Header *first) {
    int k = 0; Header h;
    for (chain[0] = NULL; n; n = h.parent) {
        FILE *f = k < QW4_STATE_BASES ? entry_find(c, s, ids, n, &h) : NULL;
        if (!f) { chain_close(chain, false); return false; }
        if (!k) *first = h;
        chain[k++] = f; chain[k] = NULL;
    }
    return true;
}

/* The engine's state, whichever engine it is; on a failed read the graph is empty. */
static bool state_write(PfSession *s, FILE *f, Chain bases, Qwen4Error *e) {
    return s->ink ? !pf_ink_state_write(s->ink, f) : !qwen4_gpu_state_write(s->run.graph, f, bases, e);
}
static bool state_read(PfSession *s, FILE *f, Chain bases, Qwen4Error *e) {
    if (!s->ink) return !qwen4_gpu_state_read(s->run.graph, f, bases, e);
    if (!pf_ink_state_read(s->ink, f)) return true;
    snprintf(e->detail, sizeof e->detail, "damaged, or truncated");
    return false;
}

/* Free bytes on the cache's disk (as much as asked for if unknown: then only the budget counts). */
static uint64_t disk_free(const PfCache *c) {
    struct statvfs v;
    return statvfs(c->dir, &v) ? c->free : (uint64_t)v.f_bavail*v.f_frsize;
}
/* Oldest first (by mtime: a load touches its file) until the directory fits its budget and the
 * disk has its free space. */
typedef struct { char name[96]; off_t size; time_t when; size_t n; } Item;
/* Of two entries of the same second the longer goes first: it may be written against the other. */
static int by_age(const void *x, const void *y) {
    const Item *a = x, *b = y;
    return a->when != b->when ? (a->when < b->when ? -1 : 1) : a->n > b->n ? -1 : a->n < b->n;
}
static void evict(const PfCache *c) {
    DIR *d = opendir(c->dir); struct dirent *e; Item *all = NULL; size_t n = 0; uint64_t total = 0, avail = disk_free(c);
    while (d && (e = readdir(d))) {
        size_t len = strlen(e->d_name); char path[PATH_MAX]; struct stat st;
        if (len < 5 || len >= sizeof all->name || strcmp(e->d_name+len-4, ".pfc")) continue;
        snprintf(path, sizeof path, "%s/%s", c->dir, e->d_name);
        if (stat(path, &st)) continue;
        Item *grown = realloc(all, (n+1)*sizeof *all);
        if (!grown) die("out of memory");
        all = grown; snprintf(all[n].name, sizeof all[n].name, "%s", e->d_name);
        const char *dash = strrchr(e->d_name, '-');
        all[n].size = st.st_size; all[n].when = st.st_mtime; all[n].n = dash ? strtoull(dash+1, NULL, 10) : 0;
        total += (uint64_t)st.st_size; n++;
    }
    if (d) closedir(d);
    qsort(all, n, sizeof *all, by_age);
    for (size_t i = 0; i+1 < n && (total > c->budget || avail < c->free); i++) {   /* the newest entry stays, whatever its size */
        char path[PATH_MAX]; snprintf(path, sizeof path, "%s/%s", c->dir, all[i].name);
        if (!unlink(path)) { total -= (uint64_t)all[i].size; avail += (uint64_t)all[i].size; }
    }
    free(all);
}

/* The longest entry that is a prefix of ids[0..limit), longer than `more_than` tokens and with
 * all its ancestors in place: its token count, or 0. */
static size_t longest(const PfCache *c, const PfSession *s, const int32_t *ids, size_t limit, size_t more_than) {
    DIR *d = opendir(c->dir); struct dirent *e; size_t best = 0;
    char model[20]; snprintf(model, sizeof model, "%016llx-", (unsigned long long)s->model_id);
    while (d && (e = readdir(d))) {
        size_t len = strlen(e->d_name), n; Chain chain; Header h;
        /* The name carries the model and the length: most entries are ruled out without opening them. */
        const char *dash = strrchr(e->d_name, '-');
        if (len < 5 || strcmp(e->d_name+len-4, ".pfc") || strncmp(e->d_name, model, 17) || !dash ||
            sscanf(dash+1, "%zu", &n) != 1 || n <= more_than || n <= best || n > limit) continue;
        if (chain_open(c, s, ids, n, chain, &h)) { chain_close(chain, false); best = n; }
    }
    if (d) closedir(d);
    return best;
}

/* The entry of s->ids[0..n) written against the entry of its first `parent` tokens (0: whole). */
static bool entry_write(const PfCache *c, PfSession *s, size_t n, size_t parent, long long *bytes) {
    Chain bases; Header ph;
    if (!chain_open(c, s, s->ids, parent, bases, &ph)) return false;
    char path[PATH_MAX], tmp[PATH_MAX+16]; entry_path(c, s, s->ids, n, path);
    snprintf(tmp, sizeof tmp, "%s.XXXXXX", path);
    int fd = mkstemp(tmp); FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
    if (!f) { if (fd >= 0) { close(fd); unlink(tmp); } chain_close(bases, false); return false; }
    setvbuf(f, NULL, _IOFBF, 8u << 20);
    Header h = {.magic = "PFKVC02", .capacity = s->run.capacity, .mtp = s->run.mtp, .n = n,
                .model_id = s->model_id, .last_count = s->run.last_count, .parent = parent};
    Qwen4Error e = {0};
    bool ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(s->ids, sizeof *s->ids, n, f) == n &&
              state_write(s, f, bases, &e) && !fflush(f);
    *bytes = ftello(f);
    ok = !fclose(f) && ok && !rename(tmp, path);   /* never half an entry under its real name */
    if (!ok) unlink(tmp);
    chain_close(bases, ok);
    return ok;
}

bool pf_cache_save(const PfCache *c, PfSession *s, size_t n) {
    if (!c->on || n < c->min_tokens || pf_cache_has(c, s, s->ids, n)) return false;
    if (disk_free(c) < c->free) evict(c);
    uint64_t avail = disk_free(c);
    if (avail < c->free) {
        char why[160];
        snprintf(why, sizeof why, "kv cache: %zu tokens not saved: %.1f GiB free on the disk, %.1f to leave free\n", n,
                 (double)avail/1073741824.0, (double)c->free/1073741824.0);
        if (s->note) s->note(s->note_ctx, why);
        return false;
    }
    double start = qw4_now(); long long bytes = 0;
    size_t parent = s->ink ? 0 : longest(c, s, s->ids, n-1, 0);     /* Inkling's state has no blocks to share yet */
    bool ok = entry_write(c, s, n, parent, &bytes);
    if (!ok && parent) ok = entry_write(c, s, n, parent = 0, &bytes);   /* a damaged ancestor: whole */
    if (!ok) { if (s->note) s->note(s->note_ctx, "kv cache: saving failed\n"); return false; }
    char msg[256], shared[96] = "";
    if (parent) snprintf(shared, sizeof shared, ", the rest shared with the checkpoint of %zu", parent);
    snprintf(msg, sizeof msg, "kv cache: saved %zu tokens (%.0f MiB in %.2f s%s)\n", n, (double)bytes/1048576.0, qw4_now()-start, shared);
    if (s->note) s->note(s->note_ctx, msg);
    evict(c);
    return true;
}

bool pf_cache_has(const PfCache *c, const PfSession *s, const int32_t *ids, size_t n) {
    if (!c->on) return false;
    Header h; FILE *f = entry_find(c, s, ids, n, &h);
    if (f) fclose(f);
    return f != NULL;
}

size_t pf_cache_load(const PfCache *c, PfSession *s, const int32_t *ids, size_t limit, size_t better_than) {
    if (!c->on) return 0;
    size_t n = longest(c, s, ids, limit, better_than);
    Chain chain; Header h; Qwen4Error err = {0}; double start = qw4_now();
    if (!n || !chain_open(c, s, ids, n, chain, &h)) return 0;
    bool ok = state_read(s, chain[0], chain+1, &err);         /* on failure the graph is reset */
    char msg[256], path[PATH_MAX]; entry_path(c, s, ids, n, path);
    if (!ok) {
        chain_close(chain, false);
        s->run.last_count = 0;
        snprintf(msg, sizeof msg, "kv cache: cannot load %s: %s\n", path, err.detail);
        if (s->note) s->note(s->note_ctx, msg);
        unlink(path);
        return 0;
    }
    s->run.last_count = (size_t)h.last_count;
    utimes(path, NULL);                                       /* recently used: evicted last; */
    fclose(chain[0]);
    chain_close(chain+1, true);                               /* its ancestors after it */
    snprintf(msg, sizeof msg, "kv cache: loaded %zu tokens in %.2f s\n", n, qw4_now()-start);
    if (s->note) s->note(s->note_ctx, msg);
    return n;
}
