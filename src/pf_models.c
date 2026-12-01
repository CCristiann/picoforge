/* pf_models.c — see pf_models.h. Plain C: a directory scan, a name match, a terminal prompt. */
#define _DARWIN_C_SOURCE   /* strcasestr, realpath */
#include "pf_models.h"
#include "common.h"

#include <dirent.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

/* handle: what `-m` shows and takes ("q2", "q2-code5"); alias: one more short form ("ink", "code5");
 * family: the first word of the name, lowercase; cut: length of the words the family shares. */
typedef struct { char *name, *path; char handle[96], alias[32], family[32]; size_t cut; double gib; } Model;
typedef struct { Model *at; size_t n, cap; char dir[PATH_MAX]; } Models;

/* $PICOFORGE_MODELS, else models/ beside the real binary (so it works from any working directory). */
static void models_dir(const char *argv0, char *out) {
    const char *env = getenv("PICOFORGE_MODELS");
    if (env && *env) { snprintf(out, PATH_MAX, "%s", env); return; }
    char exe[PATH_MAX], real[PATH_MAX]; uint32_t size = sizeof exe;
    const char *bin = _NSGetExecutablePath(exe, &size) == 0 && realpath(exe, real) ? real : argv0;
    const char *slash = strrchr(bin, '/');
    snprintf(out, PATH_MAX, "%.*smodels", slash ? (int)(slash - bin + 1) : 0, bin);
}

static void add(Models *m, const char *path, const char *file) {
    size_t len = strlen(file);
    struct stat st;
    if (len <= 5 || strcmp(file + len - 5, ".gguf") || stat(path, &st) || !S_ISREG(st.st_mode)) return;
    if (m->n == m->cap) {
        m->cap = m->cap ? 2 * m->cap : 8;
        if (!(m->at = realloc(m->at, m->cap * sizeof *m->at))) die("model list allocation");
    }
    Model *x = &m->at[m->n++];
    x->path = strdup(path); x->name = strndup(file, len - 5); x->gib = (double)st.st_size / (1u << 30);
    if (!x->path || !x->name) die("model list allocation");
}
/* The .gguf files of `dir` (depth 1 = also one level of subdirectories). */
static void scan(Models *m, const char *dir, int depth) {
    DIR *d = opendir(dir);
    if (!d) return;
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char path[PATH_MAX]; struct stat st;
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        if (depth && !stat(path, &st) && S_ISDIR(st.st_mode)) scan(m, path, depth - 1);
        else add(m, path, e->d_name);
    }
    closedir(d);
}
static int by_name(const void *a, const void *b) { return strcasecmp(((const Model *)a)->name, ((const Model *)b)->name); }
/* `query` is one or more whole words of `name`: "q4" is in ...-Q2-Code5-Q4 but "4" and "q" are not. */
static int has_words(const char *name, const char *query) {
    size_t n = strlen(query);
    for (const char *at = name; (at = strcasestr(at, query)); at++)
        if ((at == name || at[-1] == '-') && (at[n] == 0 || at[n] == '-')) return 1;
    return 0;
}
static void lower_copy(char *dst, size_t cap, const char *src) {
    snprintf(dst, cap, "%s", src);
    for (char *c = dst; *c; c++) if (*c >= 'A' && *c <= 'Z') *c = (char)(*c - 'A' + 'a');
}
/* Short names for a model that is alone in its family; the file name is too long to type. */
static const struct { const char *family, *alias; } ALIASES[] = { {"inkling", "ink"} };

/* Handles are made inside a family (the first word of the name: Qwen3.8, Inkling), so a model of
 * another family never takes away a short name. In a family of several models the handle is the
 * name without the words they all share, keeping at least one word of each: Qwen3.8-Flash-Next-Q2
 * and Qwen3.8-Flash-Next-Q2-Code5 are "q2" and "q2-code5". A lone model keeps its whole name and
 * gets an alias ("ink"). Words are the parts between '-'. */
static void handles(Models *m) {
    for (size_t i = 0; i < m->n; i++) {
        Model *x = &m->at[i];
        char word[sizeof x->family]; snprintf(word, sizeof word, "%.*s", (int)strcspn(x->name, "-"), x->name);
        lower_copy(x->family, sizeof x->family, word);
    }
    for (size_t i = 0; i < m->n; i++) {
        Model *x = &m->at[i];
        size_t members = 0;
        for (size_t j = 0; j < m->n; j++) members += !strcmp(m->at[j].family, x->family);
        x->alias[0] = 0; x->cut = 0;
        if (members == 1) {
            lower_copy(x->handle, sizeof x->handle, x->name);
            for (size_t k = 0; k < sizeof ALIASES / sizeof *ALIASES; k++)   /* the short name leads, the family word follows */
                if (!strcmp(x->family, ALIASES[k].family)) snprintf(x->handle, sizeof x->handle, "%s", ALIASES[k].alias);
            if (strcmp(x->family, x->handle)) snprintf(x->alias, sizeof x->alias, "%s", x->family);
            continue;
        }
        for (size_t p = 1;; p++) {
            int shared = 1;
            for (size_t j = 0; j < m->n && shared; j++)
                if (!strcmp(m->at[j].family, x->family))
                    shared = strlen(m->at[j].name) > p && !strncasecmp(m->at[j].name, x->name, p);
            if (!shared) break;
            if (x->name[p - 1] == '-') x->cut = p;
        }
        lower_copy(x->handle, sizeof x->handle, x->name + x->cut);
    }
    /* "q2-code5" is also "code5" while that word belongs to this model only */
    for (size_t i = 0; i < m->n; i++) {
        Model *x = &m->at[i];
        const char *last = strrchr(x->handle, '-');
        if (!last || x->alias[0]) continue;
        size_t users = 0;
        for (size_t j = 0; j < m->n; j++) users += has_words(m->at[j].name, last + 1) ? 1u : 0u;
        if (users == 1) snprintf(x->alias, sizeof x->alias, "%s", last + 1);
    }
}
static Models find(const char *argv0) {
    Models m = {0};
    models_dir(argv0, m.dir);
    scan(&m, m.dir, 1);
    if (m.n) { qsort(m.at, m.n, sizeof *m.at, by_name); handles(&m); }
    return m;
}
/* Colours only for a terminal that wants them (https://no-color.org). */
typedef struct { const char *bold, *dim, *name, *alias, *size, *head, *off; } Style;
static Style style(FILE *f) {
    const char *term = getenv("TERM");
    if (!isatty(fileno(f)) || getenv("NO_COLOR") || (term && !strcmp(term, "dumb"))) return (Style){"", "", "", "", "", "", ""};
    return (Style){"\x1b[1m", "\x1b[2m", "\x1b[1;36m", "\x1b[32m", "\x1b[33m", "\x1b[1;35m", "\x1b[0m"};
}
/* A table grouped by family: number, the name -m takes, its short form, size, file. */
static void print(FILE *f, const Models *m) {
    Style c = style(f);
    int nw = 4, aw = 5;
    for (size_t i = 0; i < m->n; i++) {
        if ((int)strlen(m->at[i].handle) > nw) nw = (int)strlen(m->at[i].handle);
        if ((int)strlen(m->at[i].alias) > aw) aw = (int)strlen(m->at[i].alias);
    }
    size_t dir = strlen(m->dir);
    fprintf(f, "    %s%-*s  %-*s  %10s  %s%s\n", c.dim, nw, "name", aw, "or", "size", "file", c.off);
    for (size_t i = 0; i < m->n; i++) {
        const Model *x = &m->at[i];
        if (!i || strcmp(x->family, m->at[i - 1].family)) {   /* family header: the words its models share */
            int len = x->cut ? (int)x->cut - 1 : (int)strcspn(x->name, "-");
            fprintf(f, "\n  %s%.*s%s\n", c.head, len, x->name, c.off);
        }
        const char *file = !strncmp(x->path, m->dir, dir) && x->path[dir] == '/' ? x->path + dir + 1 : x->path;
        fprintf(f, " %s%2zu%s %s%-*s%s  %s%-*s%s  %s%6.1f GiB%s  %s%s%s\n", c.dim, i + 1, c.off,
                c.name, nw, x->handle, c.off, c.alias, aw, x->alias, c.off, c.size, x->gib, c.off, c.dim, file, c.off);
    }
}
static char *pick(Models *m, size_t i) {
    char *path = m->at[i].path; m->at[i].path = NULL;
    for (size_t j = 0; j < m->n; j++) { free(m->at[j].name); free(m->at[j].path); }
    free(m->at);
    return path;
}
static _Noreturn void fail(const Models *m, const char *why) {
    Style c = style(stderr);
    fprintf(stderr, "%spicoforge:%s %s\n", c.bold, c.off, why);
    if (m->n) { fprintf(stderr, "\nmodels in %s%s%s\n", c.dim, m->dir, c.off); print(stderr, m); fputc('\n', stderr); }
    else fprintf(stderr, "no .gguf model in %s (set PICOFORGE_MODELS or pass -m FILE.gguf)\n", m->dir);
    exit(2);
}

/* Four rules, from strict to loose; the first that matches anything decides, and it must match one
 * model only: the full name, the handle or alias, whole words of the name, any part of the name. So
 * "q2" is the Q2 even beside Q2-Code5, "ink" is Inkling, and "code" picks Q2-Code5 while it is the
 * only coding model. */
static char *by_short_name(Models *m, const char *query) {
    for (int rule = 0; rule < 4; rule++) {
        size_t found = 0, hits = 0;
        for (size_t i = 0; i < m->n; i++) {
            const char *name = m->at[i].name;
            int match = rule == 0 ? !strcasecmp(name, query)
                      : rule == 1 ? !strcasecmp(m->at[i].handle, query) || (*m->at[i].alias && !strcasecmp(m->at[i].alias, query))
                      : rule == 2 ? has_words(name, query) : strcasestr(name, query) != NULL;
            if (match) { found = i; hits++; }
        }
        if (hits == 1) {
            if (rule >= 2) fprintf(stderr, "picoforge: -m %s is %s\n", query, m->at[found].name);
            return pick(m, found);
        }
        if (hits) {
            char why[PATH_MAX + 64];
            snprintf(why, sizeof why, "\"%s\" matches %zu models: use more of the name", query, hits);
            fail(m, why);
        }
    }
    char why[PATH_MAX + 64];
    snprintf(why, sizeof why, "no model matches \"%s\"", query);
    fail(m, why);
}
/* Several models and nobody said which: ask, but only when a person is at the terminal. */
static char *ask(Models *m) {
    if (!isatty(STDIN_FILENO) || !isatty(STDERR_FILENO)) fail(m, "several models: choose one with -m NAME");
    Style c = style(stderr);
    fprintf(stderr, "%sWhich model?%s\n", c.bold, c.off); print(stderr, m); fputc('\n', stderr);
    for (;;) {
        fprintf(stderr, "number or name: ");
        char line[256];
        if (!fgets(line, sizeof line, stdin)) exit(2);
        line[strcspn(line, "\r\n")] = 0;
        char *end; long k = strtol(line, &end, 10);
        if (*line && !*end && k >= 1 && (size_t)k <= m->n) return pick(m, (size_t)k - 1);
        if (*line && *end) return by_short_name(m, line);
    }
}

char *pf_models_pick(const char *arg, const char *argv0) {
    if (!arg || !*arg) arg = getenv("PICOFORGE_MODEL");
    struct stat st;
    if (arg && *arg && !stat(arg, &st) && S_ISREG(st.st_mode)) {
        char *path = strdup(arg);
        if (!path) die("model path allocation");
        return path;
    }
    Models m = find(argv0);
    if (arg && *arg) {
        if (strchr(arg, '/')) { char why[PATH_MAX + 32]; snprintf(why, sizeof why, "no such model file: %s", arg); fail(&m, why); }
        return by_short_name(&m, arg);
    }
    if (m.n == 1) return pick(&m, 0);
    if (!m.n) fail(&m, "no model given");
    return ask(&m);
}

int pf_models_list(const char *argv0) {
    Models m = find(argv0);
    if (!m.n) fail(&m, "no models");
    Style c = style(stdout);
    printf("%spicoforge models%s  %s%s%s\n", c.bold, c.off, c.dim, m.dir, c.off);
    print(stdout, &m);
    printf("\n%sPick one with%s -m %s%s%s%s", c.dim, c.off, c.name, m.at[0].handle, c.off, c.dim);
    if (m.n > 1) printf(", -m %s", m.at[m.n - 1].handle);
    printf("  (or a path, or any unique part of a name)%s\n", c.off);
    free(pick(&m, 0));
    return 0;
}
