/* m5_tokenizer.c — text <-> ids for Mistral 5 (Tekken v15).
 *
 * The string and merge tables are the generic byte-level BPE tables of qwen4_bpe.c; the merges are
 * derived from the tiktoken ranks by tools/m5/convert.py. What is specific here:
 * 1. The pre-tokenizer, Tekken's split pattern (tekken.json config.pattern):
 *      [^\r\n\p{L}\p{N}]?[UP]*[LO]+ | [^\r\n\p{L}\p{N}]?[UP]+[LO]* | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
 *    | \p{N}{1,2} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 *    the same as Inkling's (src/ink2_tokenizer.c, whose matching code this follows) without the
 *    contraction suffix, and with digit runs grouped in threes from the right.
 * 2. ignore_merges, as tiktoken: a pre-token that is a vocabulary entry is emitted whole.
 * 3. Control tokens: matched literally in chat-formatted text only. */
#include "m5_tokenizer.h"
#include "ink2_unicode.h"
#include "qwen4_text_internal.h"

#include <stdarg.h>

static const char M5_REGEX[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

typedef struct { int32_t id; size_t len; const unsigned char *text; } Special;

struct M5Tokenizer {
    Tokenizer bpe;
    uint32_t vocab;
    int32_t eos;
    Special *specials;          /* text borrows `special_blob` */
    size_t n_specials;
    unsigned char *special_blob;
};

static int fail(char *err, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

/* ------------------------------------------------------------ pre-tokenizer */

/* Next codepoint at p (p < end). Invalid UTF-8 counts as one byte with no class, so malformed
 * input still advances; Transformers only ever sees valid text. */
static const char *next_cp(const char *p, const char *end, unsigned *cls, unsigned *cp) {
    unsigned c;
    int k = qw4a_utf8((const uint8_t *)p, (size_t)(end - p), &c);
    if (k <= 0) { *cp = 0xFFFFFFFFu; *cls = 0; return p + 1; }
    *cp = c;
    *cls = ink2_char_class(c);
    return p + k;
}

static int is_nl(unsigned cp) { return cp == '\r' || cp == '\n'; }

/* [^\r\n\p{L}\p{N}] at p: the end of that one character, or p if it is not one. */
static const char *prefix(const char *p, const char *end) {
    unsigned cls, cp;
    const char *q = next_cp(p, end, &cls, &cp);
    return (cp != 0xFFFFFFFFu && !is_nl(cp) && !(cls & (INK2_CC_L | INK2_CC_N))) ? q : p;
}

/* End of the greedy run of characters having class bit `bit`, starting at p. */
static const char *run(const char *p, const char *end, unsigned bit) {
    while (p < end) {
        unsigned cls, cp;
        const char *q = next_cp(p, end, &cls, &cp);
        if (!(cls & bit)) break;
        p = q;
    }
    return p;
}

/* Start of the UTF-8 character ending at q (q > p, inside a run of valid characters). */
static const char *back(const char *p, const char *q) {
    do q--; while (q > p && ((unsigned char)*q & 0xC0) == 0x80);
    return q;
}

/* Alternative 1: prefix? UP* LO+  (0: no match) */
static size_t alt_lower(const char *p, const char *end) {
    const char *with = prefix(p, end);
    const char *starts[2] = {with, p};
    for (int s = 0; s < (with == p ? 1 : 2); s++) {
        const char *q = starts[s];
        const char *u = run(q, end, INK2_CC_UP);
        for (const char *k = u;; k = back(q, k)) {      /* UP* gives back one character at a time */
            const char *l = run(k, end, INK2_CC_LO);
            if (l > k) return (size_t)(l - p);
            if (k == q) break;
        }
    }
    return 0;
}

/* Alternative 2: prefix? UP+ LO* */
static size_t alt_upper(const char *p, const char *end) {
    const char *with = prefix(p, end);
    const char *starts[2] = {with, p};
    for (int s = 0; s < (with == p ? 1 : 2); s++) {
        const char *q = starts[s];
        const char *u = run(q, end, INK2_CC_UP);
        if (u > q) return (size_t)(run(u, end, INK2_CC_LO) - p);
    }
    return 0;
}

size_t m5_pretoken_len(const char *p, const char *end) {
    size_t n;
    if ((n = alt_lower(p, end)) || (n = alt_upper(p, end))) return n;
    unsigned cls, cp;
    /* 3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): a digit run of L characters starts with its
     *    ((L - 1) % 3) + 1 first ones, so the rest splits in threes ("2026" -> "2", "026"). */
    {
        const char *q = p;
        const char *ends[4] = {p, p, p, p};
        size_t len = 0;
        while (q < end) {
            const char *r = next_cp(q, end, &cls, &cp);
            if (!(cls & INK2_CC_N)) break;
            q = r;
            len++;
            if (len <= 3) ends[len] = q;
        }
        if (len) return (size_t)(ends[(len - 1) % 3 + 1] - p);
    }
    /* 4. " ?[^\s\p{L}\p{N}]+[\r\n/]*" */
    {
        const char *q = (*p == ' ') ? p + 1 : p, *r = q;
        while (r < end) {
            const char *s = next_cp(r, end, &cls, &cp);
            if (cls & (INK2_CC_WS | INK2_CC_L | INK2_CC_N)) break;
            r = s;
        }
        if (r > q) {
            while (r < end && (*r == '\r' || *r == '\n' || *r == '/')) r++;
            return (size_t)(r - p);
        }
    }
    /* the whitespace run, measured once for alternatives 5-7 */
    const char *ws_end = p, *last_nl_end = NULL, *last_ws_start = NULL;
    for (const char *r = p; r < end;) {
        const char *s = next_cp(r, end, &cls, &cp);
        if (!(cls & INK2_CC_WS)) break;
        last_ws_start = r;
        if (is_nl(cp)) last_nl_end = s;
        r = ws_end = s;
    }
    if (last_nl_end) return (size_t)(last_nl_end - p);           /* 5. \s*[\r\n]+ */
    if (ws_end > p) {                                             /* 6. \s+(?!\S), then 7. \s+ */
        if (ws_end == end || last_ws_start == p) return (size_t)(ws_end - p);
        return (size_t)(last_ws_start - p);
    }
    /* A lone character none of the alternatives takes (an invalid byte): its own pre-token. */
    return (size_t)(next_cp(p, end, &cls, &cp) - p);
}

/* -------------------------------------------------------------------- BPE */

/* One pre-token's bytes -> ids, best-ranked merge first (qwen4_bpe.c explains why the order is
 * the definition). ignore_merges: a whole pre-token in the vocabulary is emitted directly. */
static long bpe_word(const Tokenizer *t, const unsigned char *b, size_t n, int32_t *out, size_t cap) {
    int whole = tokenizer_find(t, b, (int)n);
    if (whole >= 0) {
        if (cap < 1) return -1;
        out[0] = whole;
        return 1;
    }
    int *start = malloc(n * sizeof *start), *len = malloc(n * sizeof *len), *id = malloc(n * sizeof *id);
    if (!start || !len || !id) { free(start); free(len); free(id); return -1; }
    size_t m = 0;
    for (size_t i = 0; i < n; i++, m++) {
        start[m] = (int)i;
        len[m] = 1;
        id[m] = tokenizer_find(t, b + i, 1);
    }
    for (;;) {
        size_t best = m;
        int best_rank = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            int r = tokenizer_rank(t, id[i], id[i + 1]);
            if (r >= 0 && (best == m || r < best_rank)) { best = i; best_rank = r; }
        }
        if (best == m) break;
        int merged = tokenizer_find(t, b + start[best], len[best] + len[best + 1]);
        if (merged < 0) { m = (size_t)-1; break; }          /* a merge whose result is not a token */
        len[best] += len[best + 1];
        id[best] = merged;
        memmove(&start[best + 1], &start[best + 2], (m - best - 2) * sizeof *start);
        memmove(&len[best + 1], &len[best + 2], (m - best - 2) * sizeof *len);
        memmove(&id[best + 1], &id[best + 2], (m - best - 2) * sizeof *id);
        m--;
    }
    long count = (m == (size_t)-1 || m > cap) ? -1 : (long)m;
    for (long i = 0; i < count; i++) out[i] = id[i];
    free(start); free(len); free(id);
    return count;
}

static long encode_plain(const M5Tokenizer *t, const char *p, const char *end, int32_t *out, size_t cap) {
    size_t n = 0;
    while (p < end) {
        size_t part = m5_pretoken_len(p, end);
        long got = bpe_word(&t->bpe, (const unsigned char *)p, part, out + n, cap - n);
        if (got < 0) return -1;
        n += (size_t)got;
        p += part;
    }
    return (long)n;
}

long m5_encode(const M5Tokenizer *t, const char *text, size_t len, int specials, int32_t *out, size_t cap) {
    const char *p = text, *end = text + len, *plain = text;
    size_t n = 0;
    while (specials && p < end) {
        const Special *hit = NULL;
        if (*p == '<' || *p == '[')
            for (size_t i = 0; i < t->n_specials; i++) {
                const Special *s = &t->specials[i];
                if (s->len <= (size_t)(end - p) && !memcmp(p, s->text, s->len) && (!hit || s->len > hit->len)) hit = s;
            }
        if (!hit) { p++; continue; }
        long got = encode_plain(t, plain, p, out + n, cap - n);
        if (got < 0 || (size_t)got + n >= cap) return -1;
        n += (size_t)got;
        out[n++] = hit->id;
        p += hit->len;
        plain = p;
    }
    long got = encode_plain(t, plain, end, out + n, cap - n);
    return got < 0 ? -1 : (long)n + got;
}

/* ------------------------------------------------------------------ loading */

/* A GGUF array of strings as Qwen4Bytes views into the header (borrowed). */
static long strings(const Gguf *g, const char *key, Qwen4Bytes **out) {
    for (size_t i = 0; i < g->metadata_count; i++) {
        const GgufMetadata *m = &g->metadata[i];
        if (strcmp(m->name, key)) continue;
        if (m->type != 9 || m->bytes < 12) return -1;
        const uint8_t *p = (const uint8_t *)g->header + m->offset, *end = p + m->bytes;
        uint32_t et = (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
        uint64_t count = 0;
        for (int b = 7; b >= 0; b--) count = count << 8 | p[4 + b];
        if (et != 8 || count > 2000000) return -1;
        *out = calloc(count ? count : 1, sizeof **out);
        if (!*out) return -1;
        p += 12;
        for (uint64_t k = 0; k < count; k++) {
            uint64_t n = 0;
            if (end - p < 8) { free(*out); return -1; }
            for (int b = 7; b >= 0; b--) n = n << 8 | p[b];
            p += 8;
            if ((uint64_t)(end - p) < n) { free(*out); return -1; }
            (*out)[k] = (Qwen4Bytes){p, (size_t)n};
            p += n;
        }
        return (long)count;
    }
    return -1;
}

static const GgufMetadata *meta(const Gguf *g, const char *key, uint32_t type) {
    for (size_t i = 0; i < g->metadata_count; i++)
        if (!strcmp(g->metadata[i].name, key)) return g->metadata[i].type == type ? &g->metadata[i] : NULL;
    return NULL;
}

int m5_tokenizer_load(const Gguf *g, M5Tokenizer **out, char *err, size_t cap) {
    *out = NULL;
    const GgufMetadata *re = meta(g, "tokenizer.picoforge.pre_regex", 8);
    const GgufMetadata *im = meta(g, "tokenizer.picoforge.ignore_merges", 7);
    const GgufMetadata *eos = meta(g, "tokenizer.ggml.eos_token_id", 4);
    if (!re || !im || !eos) return fail(err, cap, "m5 tokenizer: missing pre_regex/ignore_merges/eos metadata");
    const uint8_t *rs = (const uint8_t *)g->header + re->offset + 8;
    if (re->bytes - 8 != strlen(M5_REGEX) || memcmp(rs, M5_REGEX, re->bytes - 8))
        return fail(err, cap, "m5 tokenizer: the GGUF's split regex is not the one this pre-tokenizer implements");
    if (!((const uint8_t *)g->header)[im->offset])
        return fail(err, cap, "m5 tokenizer: expected ignore_merges");
    Qwen4Bytes *tokens = NULL, *merges = NULL;
    long nt = strings(g, "tokenizer.ggml.tokens", &tokens), nm = strings(g, "tokenizer.ggml.merges", &merges);
    const GgufMetadata *types = meta(g, "tokenizer.ggml.token_type", 9);
    const uint8_t *tp = types ? (const uint8_t *)g->header + types->offset : NULL;
    if (nt <= 0 || nm < 0 || !tp || tp[0] != 4 || types->bytes != 12 + 4 * (size_t)nt) {
        free(tokens); free(merges);
        return fail(err, cap, "m5 tokenizer: token, type or merge table");
    }
    tp += 12;                                     /* uint32 per token; 3 control, 4 user-defined */
    M5Tokenizer *t = calloc(1, sizeof *t);
    if (!t) { free(tokens); free(merges); return fail(err, cap, "m5 tokenizer: out of memory"); }
    t->vocab = (uint32_t)nt;
    const uint8_t *e = (const uint8_t *)g->header + eos->offset;
    t->eos = (int32_t)((uint32_t)e[0] | (uint32_t)e[1] << 8 | (uint32_t)e[2] << 16 | (uint32_t)e[3] << 24);
    /* Control and user-defined tokens (types 3 and 4: <s>, [INST], [THINK], ...) keep their
     * literal text for matching in chat-formatted input; the BPE tables hold them too. */
    size_t blob = 0;
    for (long i = 0; i < nt; i++)
        if (tp[4 * i] == 3 || tp[4 * i] == 4) {
            t->n_specials++;
            blob += tokens[i].len;
        }
    t->specials = calloc(t->n_specials ? t->n_specials : 1, sizeof *t->specials);
    t->special_blob = malloc(blob ? blob : 1);
    Qwen4Error qe;
    int rc = (!t->specials || !t->special_blob) ? fail(err, cap, "m5 tokenizer: out of memory")
           : qw4a_bpe_load(&t->bpe, tokens, (size_t)nt, merges, (size_t)nm, &qe)
               ? fail(err, cap, "m5 tokenizer: %s: %s", qe.subject, qe.detail) : 0;
    if (!rc) {
        size_t k = 0, at = 0;
        for (long i = 0; i < nt; i++) {
            Qwen4Bytes s = tokens[i];
            if (tp[4 * i] != 3 && tp[4 * i] != 4) continue;
            memcpy(t->special_blob + at, s.data, s.len);
            t->specials[k++] = (Special){(int32_t)i, s.len, t->special_blob + at};
            at += s.len;
        }
    }
    free(tokens);
    free(merges);
    if (rc) { m5_tokenizer_free(t); return rc; }
    *out = t;
    return 0;
}

void m5_tokenizer_free(M5Tokenizer *t) {
    if (!t) return;
    tokenizer_free(&t->bpe);
    free(t->specials);
    free(t->special_blob);
    free(t);
}

int32_t m5_special_id(const M5Tokenizer *t, const char *text) {
    size_t n = strlen(text);
    for (size_t i = 0; i < t->n_specials; i++)
        if (t->specials[i].len == n && !memcmp(t->specials[i].text, text, n)) return t->specials[i].id;
    return -1;
}

const unsigned char *m5_token_bytes(const M5Tokenizer *t, int32_t id, size_t *len) {
    if (id < 0 || (uint32_t)id >= t->vocab) return NULL;
    *len = (size_t)(t->bpe.offset[id + 1] - t->bpe.offset[id]);
    return t->bpe.blob + t->bpe.offset[id];
}


int m5_is_control(const M5Tokenizer *t, int32_t id) {
    for (size_t i = 0; i < t->n_specials; i++) if (t->specials[i].id == id) return 1;
    return 0;
}
int32_t m5_eos_id(const M5Tokenizer *t) { return t->eos; }
