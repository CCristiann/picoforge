/* Interactive multi-turn chat (its loop and commands: chat_loop.c), the shape of ds4's prompt (ds4 fc80bd6, MIT,
 * ds4_cli.c:run_repl/run_chat_turn): the conversation is an array of token
 * IDs, and the graph always holds a prefix transcript[0..next_pos). A new
 * turn renders and appends only its own suffix; a reply is never
 * re-tokenized, so the history is exactly what the model saw. The GDN state
 * cannot rewind to an arbitrary position, so a rollback is reset + replay. */
#include "chat.h"
#include "qwen4_run.h"
#include <stdlib.h>
#include <unistd.h>

typedef struct {
    QW4Run *r; int32_t *ids, *generated; size_t n;  /* transcript ids[0..n) */
    bool thinking; uint32_t max_new; int32_t im_end; const char *ids_path;
    const char *path; double load_s;         /* for the summary */
    size_t replays;                          /* resets + replays so far (tests) */
} Chat;

/* The test oracle: the whole conversation as IDs, and how much the graph holds. */
static void dump_ids(const Chat *ch) {
    if (!ch->ids_path) return;
    FILE *f=fopen(ch->ids_path,"w"); if (!f) die("cannot open token IDs output");
    fputs("{\"ids\":[",f);
    for (size_t i=0;i<ch->n;i++) fprintf(f,"%s%d",i ? "," : "",ch->ids[i]);
    fprintf(f,"],\"kv\":%llu,\"replays\":%zu}\n",(unsigned long long)qwen4_gpu_forward_info(ch->r->graph).next_pos,ch->replays);
    if (fclose(f)) die("token IDs write failed");
}
/* Bytes of the next user turn, appended to ids[n..). The first turn is the
 * full template. A later one closes the previous reply and adds one user
 * message: it is rendered after a placeholder user message, and what the
 * template writes up to the end of the placeholder (Qwen4: its opening system
 * block too) is dropped. Returns the number of new IDs, 0 if they do not fit. */
static size_t user_turn(Chat *ch, const char *text) {
    QW4Run *r=ch->r; Qwen4Error e; size_t len=0,count=0;
    Qwen4Json role={.kind=QW4_JSON_STRING,.as.string={(const uint8_t *)"user",4}};
    Qwen4Json content={.kind=QW4_JSON_STRING,.as.string={(const uint8_t *)text,strlen(text)}};
    Qwen4JsonMember fields[]={{{(const uint8_t *)"role",4},&role},{{(const uint8_t *)"content",7},&content}};
    /* The system message goes with the first turn only (later turns render no system block). */
    const char *sys=qw4_system_prompt();
    Qwen4Json srole={.kind=QW4_JSON_STRING,.as.string={(const uint8_t *)"system",6}};
    Qwen4Json scontent={.kind=QW4_JSON_STRING,.as.string={(const uint8_t *)sys,strlen(sys)}};
    Qwen4JsonMember sfields[]={{{(const uint8_t *)"role",4},&srole},{{(const uint8_t *)"content",7},&scontent}};
    Qwen4Json dot={.kind=QW4_JSON_STRING,.as.string={(const uint8_t *)".",1}};
    Qwen4JsonMember pfields[]={{{(const uint8_t *)"role",4},&role},{{(const uint8_t *)"content",7},&dot}};
    Qwen4Json list[2]={{.kind=QW4_JSON_OBJECT,.as.object={sfields,2}},{.kind=QW4_JSON_OBJECT,.as.object={fields,2}}};
    const bool with_sys=!ch->n && *sys;
    if (ch->n) list[0]=(Qwen4Json){.kind=QW4_JSON_OBJECT,.as.object={pfields,2}};     /* the placeholder */
    const bool two=with_sys || ch->n;
    Qwen4Json messages={.kind=QW4_JSON_ARRAY,.as.array={two ? list : list+1,two ? 2 : 1}};
    Qwen4ChatOptions o={.enable_thinking=ch->thinking ? QW4_TRUE : QW4_FALSE,.add_generation_prompt=true,
        .reasoning_effort=ch->n && ch->thinking ? QW4_EFFORT_MEDIUM : QW4_EFFORT_OMITTED};
    const char *close=!ch->n ? "" : ch->ids[ch->n-1]==ch->im_end ? "\n" : "<|im_end|>\n";
    size_t skip=strlen(close),drop=0;
    if (qwen4_chat_render(r->tok,&messages,NULL,o,NULL,0,&len,&e)) { fprintf(stderr,"picoforge: %s\n",e.detail); return 0; }
    if (ch->n) {                           /* length of the template's text up to the end of the placeholder */
        Qwen4Json alone={.kind=QW4_JSON_ARRAY,.as.array={list,1}}; Qwen4ChatOptions po=o; po.add_generation_prompt=false;
        qw4_check(qwen4_chat_render(r->tok,&alone,NULL,po,NULL,0,&drop,&e),&e);
        if (drop>len) die("placeholder turn is not a prefix");
    }
    uint8_t *bytes=malloc(skip+len+1); if (!bytes) die("render allocation");
    qw4_check(qwen4_chat_render(r->tok,&messages,NULL,o,bytes+skip,len,&len,&e),&e);
    memmove(bytes+skip,bytes+skip+drop,len-drop); len-=drop;
    memcpy(bytes,close,skip);
    Qwen4Status rc=qwen4_encode(r->tok,(Qwen4Bytes){bytes,skip+len},ch->ids+ch->n,r->capacity-ch->n,&count,&e);
    free(bytes);
    if (rc && rc!=QW4_CAPACITY) { fprintf(stderr,"picoforge: cannot encode the message: %s\n",e.detail); return 0; }
    if (rc || count>=r->capacity-ch->n) {
        fprintf(stderr,"picoforge: the context is full (%zu of %u tokens)\n",ch->n,r->capacity);
        return 0;
    }
    return count;
}
/* Reply text: the <think>/</think> tags are dropped and the reasoning is
 * grey on a terminal (idea from ds4 fc80bd6, MIT, ds4_cli.c:token_printer_process).
 * A tag can arrive split across tokens, so a possible prefix waits. */
typedef QW4Printer Printer;
static const char think_open[]="<think>",think_close[]="</think>";
static bool tag_prefix(const char *p, size_t n) {
    return (n<=7 && !memcmp(p,think_open,n)) || (n<=8 && !memcmp(p,think_close,n));
}
void qw4_printer_shade(Printer *p, bool think) {
    if (p->color && think!=p->in_think) fputs(think ? "\x1b[90m" : "\x1b[0m",stdout);
    p->in_think=think;
}
void qw4_print_text(void *ctx, const uint8_t *s, size_t len) {
    Printer *p=ctx;
    for (size_t i=0;i<len;i++) {
        p->pending[p->n++]=(char)s[i];
        if (p->n==7 && !memcmp(p->pending,think_open,7)) { qw4_printer_shade(p,true); p->n=0; }
        else if (p->n==8 && !memcmp(p->pending,think_close,8)) {
            qw4_printer_shade(p,false); if (!p->newline) fputc('\n',stdout);
            p->newline=true; p->n=0;
        }
        while (p->n && !tag_prefix(p->pending,p->n)) {
            p->newline=p->pending[0]=='\n'; fputc(p->pending[0],stdout); memmove(p->pending,p->pending+1,--p->n);
        }
    }
}
void qw4_print_end(Printer *p) { fwrite(p->pending,1,p->n,stdout); p->n=0; qw4_printer_shade(p,false); fflush(stdout); }
/* Make the graph hold a prefix of ids[0..held) that the next append can extend:
 * a graph past `held`, or an MTP predictor older than the last append, starts
 * over; otherwise the predictor's pending rows (the last append's) are paired
 * with the IDs that follow them. Returns the graph position. */
static size_t chat_catch_up(QW4Run *r, const int32_t *ids, size_t held, bool *replayed) {
    Qwen4Error e; *replayed=false;
    size_t pos=(size_t)qwen4_gpu_forward_info(r->graph).next_pos;
    size_t mpos=r->mtp ? (size_t)qwen4_gpu_mtp_info(r->graph).next_pos : pos;
    if (pos>held || mpos+r->last_count<pos) {
        qw4_check(qwen4_gpu_forward_reset(r->graph,&e),&e); pos=mpos=0; r->last_count=0; *replayed=true;
    }
    if (mpos<pos) {
        Qwen4F32Mut empty=r->y; empty.dim[0]=0;
        qw4_check(qwen4_gpu_mtp(r->graph,mpos-(pos-r->last_count),ids+mpos+1,pos-mpos,empty,&e),&e);
    }
    return pos;
}
/* Prefill what the graph does not hold yet, then decode the reply. Shared
 * with pf-agent and pf-server (qwen4_run.h). The graph holds ids[0..pos); everything up
 * to `held` is the transcript, so a graph past it (a cancelled turn) replays. */
size_t qw4_chat_continue(QW4Run *r, const int32_t *ids, size_t held, size_t total, uint32_t max_new,
                         void (*print)(void *, const uint8_t *, size_t), void *print_ctx,
                         void (*progress)(void *, size_t, size_t, size_t),
                         int32_t *generated, QW4Turn *t, bool *replayed) {
    qw4_stopped=0;
    size_t pos=chat_catch_up(r,ids,held,replayed);
    size_t room=r->capacity-total; if (!max_new || max_new>room) max_new=(uint32_t)room;
    qwen4_decoder_reset(r->decoder);
    qw4_turn(r,ids+pos,total-pos,(QW4TurnOptions){.chunk=r->chunk<r->capacity ? r->chunk : r->capacity,.max_new=max_new,
        .stop_after=UINT32_MAX,.keep_predictor=true,.print=print,.print_ctx=print_ctx,.progress=progress},generated,t);
    return total-pos;
}
static void no_text(void *ctx, const uint8_t *p, size_t n) { (void)ctx; (void)p; (void)n; }
size_t qw4_chat_prefill(QW4Run *r, const int32_t *ids, size_t held, size_t upto,
                        void (*progress)(void *, size_t, size_t, size_t), void *ctx, QW4Turn *t, bool *replayed) {
    size_t pos=chat_catch_up(r,ids,held,replayed);
    if (pos>=upto) { *t=(QW4Turn){.reason="stop"}; return 0; }
    qwen4_decoder_reset(r->decoder);   /* the turn finishes the decoder, even with no token */
    qw4_turn(r,ids+pos,upto-pos,(QW4TurnOptions){.chunk=r->chunk<r->capacity ? r->chunk : r->capacity,.max_new=0,
        .stop_after=UINT32_MAX,.keep_predictor=true,.print=no_text,.print_ctx=ctx,.progress=progress},NULL,t);
    return upto-pos;
}
static void reply(Chat *ch, size_t added) {
    QW4Run *r=ch->r; size_t total=ch->n+added;
    QW4Turn t; Printer printer={.color=isatty(STDOUT_FILENO)}; qw4_printer_shade(&printer,ch->thinking);
    bool replayed; size_t prefilled=qw4_chat_continue(r,ch->ids,ch->n,total,ch->max_new,qw4_print_text,&printer,NULL,ch->generated,&t,&replayed);
    qw4_print_end(&printer);
    ch->replays+=replayed;
    fputc('\n',stdout);
    /* Stopped before the first token: drop the user turn too (as ds4). The
     * graph is then ahead of the transcript, so the next turn replays. */
    bool cancelled=!strcmp(t.reason,"cancelled");
    memcpy(ch->ids+total,ch->generated,t.got*sizeof *ch->ids);
    if (t.got || !cancelled) ch->n=total+t.got;
    chat_stats(&(ChatStats){.prefilled=prefilled,.generated=t.got,.used=ch->n,.capacity=r->capacity,
        .prefill_s=t.prefill_end-t.prefill_start,.decode_s=t.end-t.decode_start,
        .accepted=r->mtp && t.proposed ? (double)t.accepted/(double)t.proposed : -1,.cancelled=cancelled});
    dump_ids(ch);
}
/* ---- the chat's operations (chat.h) */
static void summary(void *ctx, FILE *f, bool color) {
    Chat *ch=ctx; qw4_ui_summary(f,ch->r,ch->path,ch->thinking,ch->load_s,color);
}
static void message(void *ctx, const char *text) { size_t added=user_turn(ctx,text); if (added) reply(ctx,added); }
static void think(void *ctx, bool on) { ((Chat *)ctx)->thinking=on; }
static void forget(void *ctx) {
    Chat *ch=ctx; Qwen4Error e; qw4_check(qwen4_gpu_forward_reset(ch->r->graph,&e),&e);
    ch->n=0; ch->r->last_count=0; dump_ids(ch);
}
static void power_changed(void *ctx) { QW4Run *r=((Chat *)ctx)->r; r->power_prefill_avg=r->power_decode_avg=0; }
/* A new graph for n tokens. The old one goes first, so peak memory does not
 * double; the model weights stay mapped. */
static void resize(void *ctx, uint32_t n) {
    Chat *ch=ctx;
    qw4_run_graph(ch->r,n);
    int32_t *ids=realloc(ch->ids,n*sizeof *ids); if (!ids) die("transcript allocation"); ch->ids=ids;
    ids=realloc(ch->generated,n*sizeof *ids); if (!ids) die("transcript allocation"); ch->generated=ids;
    ch->n=0; dump_ids(ch);
    printf("Context %u tokens, graph buffers %.1f MiB. New conversation.\n",n,
        (double)qwen4_gpu_forward_bytes(ch->r->graph)/1048576.0);
}
int qw4_repl(QW4Run *r, const char *path, double load_s, bool thinking, uint32_t max_new, const char *ids_path) {
    Chat ch={.r=r,.thinking=thinking,.max_new=max_new,.ids_path=ids_path,.im_end=-1,.path=path,.load_s=load_s};
    ch.ids=malloc((size_t)r->capacity*sizeof *ch.ids); ch.generated=malloc((size_t)r->capacity*sizeof *ch.ids);
    if (!ch.ids || !ch.generated) die("transcript allocation");
    Qwen4Error e; size_t one=0; int32_t probe[2];
    if (qwen4_encode(r->tok,(Qwen4Bytes){(const uint8_t *)"<|im_end|>",10},probe,2,&one,&e) || one!=1)
        die("the chat needs <|im_end|> as a single token");   /* the turn-closing rule relies on it */
    ch.im_end=probe[0];
    chat_loop(&(ChatEngine){.ctx=&ch,.min_context=2,
        .max_context=r->c->max_positions<QWEN4_MAX_CONTEXT ? r->c->max_positions : QWEN4_MAX_CONTEXT,
        .power=&r->power,.summary=summary,.message=message,.think=think,.reset=forget,.resize=resize,
        .power_changed=power_changed});
    free(ch.ids); free(ch.generated);
    return 0;
}
