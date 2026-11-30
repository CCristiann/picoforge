/* chat_ui.c — what the chat shows on a terminal: the rows of a summary of the model and the session
 * (each engine fills its own), and one line of numbers after each reply. Only for a terminal:
 * through a pipe the chat prints plain lines, which the tests read. Colors are the 256-color
 * palette of pf-agent's status line, so the two programs look alike. */
#include "chat.h"

#include <string.h>
#include <unistd.h>

#define LABEL "\x1b[38;5;245m"
#define VALUE "\x1b[38;5;252m"
#define ACCENT "\x1b[1;38;5;81m"
#define OFF "\x1b[0m"

/* 412, 8.2K, 100K: the counts of pf-agent's footer; a context of 8192 or 131072 tokens is 8K, 128K. */
void chat_count(char *out, size_t cap, size_t n) {
    if (n < 1000) snprintf(out, cap, "%zu", n);
    else if (n % 1024 == 0) snprintf(out, cap, "%zuK", n / 1024);
    else if (n < 100000) snprintf(out, cap, "%.1fK", (double)n / 1000.0);
    else snprintf(out, cap, "%zuK", n / 1000);
}
void chat_ui_row(FILE *f, bool color, const char *label, const char *value) {
    fprintf(f, color ? " " LABEL "%-9s" VALUE " %s" OFF "\n" : " %-9s %s\n", label, value);
}

void chat_ui_title(FILE *f, const char *path, bool color) {
    const char *slash = strrchr(path, '/'), *file = slash ? slash + 1 : path;
    size_t stem = strlen(file) > 5 && !strcmp(file + strlen(file) - 5, ".gguf") ? strlen(file) - 5 : strlen(file);
    fprintf(f, color ? "\n " ACCENT "picoforge" OFF LABEL " · " OFF ACCENT "%.*s" OFF "\n" : "\n picoforge · %.*s\n", (int)stem, file);
}

void chat_ui_sampling(FILE *f, bool color, const QW4Sampler *s) {
    char line[160];
    if (s->temperature > 0) {
        int n = snprintf(line, sizeof line, "temperature %.2g · top-k %u · top-p %.2g", s->temperature, s->top_k, s->top_p);
        if (s->min_p > 0 && n > 0) snprintf(line + n, sizeof line - (size_t)n, " · min-p %.2g", s->min_p);
    }
    else snprintf(line, sizeof line, "greedy (temperature 0)");
    chat_ui_row(f, color, "sampling", line);
}

void chat_ui_hints(FILE *f, bool color) {
    fputs(color ? " " LABEL "/help commands · /info this summary · Ctrl+C stops a reply · Ctrl+D quits" OFF "\n\n"
                : " /help commands · /info this summary · Ctrl+C stops a reply · Ctrl+D quits\n\n", f);
}

/* "▕██████░░░░▏ 1.2K/8.2K 15%": purple, then orange past 60%, red past 85% (as pf-agent). */
static void bar(FILE *f, size_t used, size_t cap) {
    const int cells = 20;
    double frac = cap ? (double)used / (double)cap : 0;
    int full = (int)(frac * cells + 0.5); if (full > cells) full = cells;
    const char *fill = frac > 0.85 ? "\x1b[38;5;203m" : frac > 0.6 ? "\x1b[38;5;214m" : "\x1b[38;5;177m";
    fputs(LABEL "\xe2\x96\x95", f);
    for (int i = 0; i < cells; i++) {
        fputs(i < full ? fill : "\x1b[38;5;240m", f);
        fputs(i < full ? "\xe2\x96\x88" : "\xe2\x96\x91", f);   /* full block, light shade */
    }
    char u[16], c[16]; chat_count(u, sizeof u, used); chat_count(c, sizeof c, cap);
    fprintf(f, LABEL "\xe2\x96\x8f" VALUE " %s/%s %.0f%%" OFF, u, c, frac * 100);
}

static void terminal_stats(FILE *f, const ChatStats *s) {
    char p[16], g[16]; chat_count(p, sizeof p, s->prefilled); chat_count(g, sizeof g, s->generated);
    fputs("  " LABEL "prefill" VALUE, f);
    fprintf(f, " %.0f t/s " LABEL "(%s tok)" VALUE, s->prefill_s > 0 ? (double)s->prefilled / s->prefill_s : 0.0, p);
    fprintf(f, LABEL " · decode" VALUE " %.1f t/s " LABEL "(%s tok, %.1f s)",
            s->decode_s > 0 && s->generated > 1 ? (double)(s->generated - 1) / s->decode_s : 0.0, g,
            s->decode_s > 0 ? s->decode_s : 0.0);
    if (s->accepted >= 0) fprintf(f, " · MTP" VALUE " %.0f%%" LABEL " of drafts accepted", 100.0 * s->accepted);
    if (s->cancelled) fputs(" · \x1b[38;5;214minterrupted" LABEL, f);
    fputs("  ", f);
    bar(f, s->used, s->capacity);
    fputc('\n', f);
}

void chat_stats(const ChatStats *s) {
    if (isatty(STDERR_FILENO)) terminal_stats(stderr, s);
    else fprintf(stderr, "picoforge: prefill %.2f t/s, generation %.2f t/s, context %zu/%zu%s\n",
                 s->prefill_s > 0 ? (double)s->prefilled / s->prefill_s : 0.0,
                 s->decode_s > 0 && s->generated > 1 ? (double)(s->generated - 1) / s->decode_s : 0.0,
                 s->used, s->capacity, s->cancelled ? " [interrupted]" : "");
}
