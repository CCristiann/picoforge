/* chat.h — the terminal chat of pf, the same for every engine. chat_loop.c reads the lines, the
 * pastes, the commands and Ctrl+C; chat_ui.c prints the summary rows and the numbers of a reply.
 * An engine (qwen4_repl.c, ink2_run.c) gives its own operations: it keeps the conversation and
 * prints the reply. */
#ifndef PICOFORGE_CHAT_H
#define PICOFORGE_CHAT_H
#include "qwen4_sample.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    void *ctx;                                          /* passed to every operation */
    uint32_t min_context, max_context;                  /* what /ctx accepts */
    int *power;                                         /* GPU duty cycle in percent, changed by /power */
    void (*summary)(void *ctx, FILE *, bool color);     /* at start on a terminal, and /info */
    void (*message)(void *ctx, const char *text);       /* one user message and its reply */
    void (*think)(void *ctx, bool on);
    void (*reset)(void *ctx);                           /* a new conversation */
    void (*resize)(void *ctx, uint32_t tokens);         /* /ctx: says what it did */
    void (*power_changed)(void *ctx);
    bool (*command)(void *ctx, const char *cmd);        /* other commands: false if unknown; may be NULL */
    const char *help;                                   /* their lines in /help; may be NULL */
} ChatEngine;

/* Reads stdin until /quit or the end. Ctrl+C raises qw4_stopped, which the engine checks (and
 * clears when a reply starts); it never ends the program. */
void chat_loop(const ChatEngine *);

typedef struct {                                        /* the numbers of one reply */
    size_t prefilled, generated, used, capacity;        /* tokens; used and capacity: the context */
    double prefill_s, decode_s;                         /* decode_s: the generated - 1 steps after the first token */
    double accepted;                                    /* the share of MTP drafts accepted; < 0: no drafts */
    bool cancelled;
} ChatStats;
/* On stderr: numbers and the context bar on a terminal, one plain line otherwise. */
void chat_stats(const ChatStats *);

/* The pieces of a summary. */
void chat_ui_title(FILE *, const char *model_path, bool color);
void chat_ui_row(FILE *, bool color, const char *label, const char *value);
void chat_ui_sampling(FILE *, bool color, const QW4Sampler *);
void chat_ui_hints(FILE *, bool color);
void chat_count(char *out, size_t cap, size_t n);       /* 412, 8.2K, 100K */
#endif
