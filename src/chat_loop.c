/* chat_loop.c — the terminal chat's loop (chat.h): lines, pastes, commands and Ctrl+C. */
#include "chat.h"
#include "common.h"
#include "qwen4_run.h"     /* qw4_stopped */
#include <ctype.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Ctrl+C only raises the cooperative stop flag (checked between appends).
 * SA_RESTART keeps stdout writes and the line read free of EINTR; at the
 * prompt the terminal already drops the typed line, we just redraw. */
static volatile sig_atomic_t at_prompt;
/* The prompt: bold cyan on a terminal that shows colors, plain otherwise. */
static const char *prompt="picoforge> ";
static void interrupt(int signum) {
    (void)signum; qw4_stopped=1;
    if (at_prompt) { ssize_t ignored=write(STDOUT_FILENO,"\n",1); ignored=write(STDOUT_FILENO,prompt,strlen(prompt)); (void)ignored; }
}
static void help(const ChatEngine *e) {
    puts("Commands:\n"
         "  /help          Show this help.\n"
         "  /info          Model, memory and session settings.\n"
         "  /read FILE     Send a text file as your message (a paste of several lines is one message too).\n"
         "  /ctx N         New context size (clears the conversation).\n"
         "  /reset         Start a new conversation.\n"
         "  /think, /nothink  Reasoning on or off for the next turns.");
    if (e->help) puts(e->help);
    puts("  /power [N]     GPU duty cycle 1..100 (100: full speed); no N shows it.\n"
         "  /quit, /exit   Leave (Ctrl+D too).\n"
         "  Ctrl+C         Stop the reply and come back here.\n"
         "Anything else is your next chat message.");
}
static char *trim(char *s) {
    while (isspace((unsigned char)*s)) s++;
    char *end=s+strlen(s);
    while (end>s && isspace((unsigned char)end[-1])) *--end=0;
    return s;
}
/* Text file as one message: bounded, NUL-free (UTF-8 is checked by the
 * renderer). Errors are reported, never fatal. */
static char *read_file(const char *path) {
    FILE *f=fopen(path,"rb");
    if (!f) { fprintf(stderr,"picoforge: cannot open %s: %s\n",path,strerror(errno)); return NULL; }
    size_t limit=4u<<20; char *text=malloc(limit+1); if (!text) die("file allocation");
    size_t n=fread(text,1,limit+1,f); bool bad=ferror(f) || n>limit || memchr(text,0,n); fclose(f);
    if (bad) { fprintf(stderr,"picoforge: %s must be NUL-free text <= 4 MiB\n",path); free(text); return NULL; }
    text[n]=0; return text;
}
/* A paste arrives as one message. A terminal in bracketed-paste mode (turned on below) wraps
 * it in ESC[200~ ... ESC[201~; the lines up to the end marker join the first one, and the
 * markers go. Returns the text (owned), or NULL past 4 MiB. */
static const char paste_open[]="\x1b[200~",paste_close[]="\x1b[201~";
static void drop_all(char *s, const char *what) {
    size_t n=strlen(what);
    for (char *at; (at=strstr(s,what));) memmove(at,at+n,strlen(at+n)+1);
}
static char *read_paste(const char *first, FILE *in) {
    size_t n=strlen(first),cap=n+1; char *all=malloc(cap),*line=NULL; size_t line_cap=0;
    if (!all) die("paste allocation");
    memcpy(all,first,n+1);
    while (!strstr(all,paste_close)) {
        ssize_t got=getline(&line,&line_cap,in);
        if (got<0) break;
        if (n+(size_t)got>(4u<<20)) { fprintf(stderr,"picoforge: paste longer than 4 MiB\n"); free(all); free(line); return NULL; }
        if (n+(size_t)got+1>cap) { cap=2*(n+(size_t)got+1); char *grown=realloc(all,cap); if (!grown) die("paste allocation"); all=grown; }
        memcpy(all+n,line,(size_t)got+1); n+=(size_t)got;
    }
    free(line);
    drop_all(all,paste_open); drop_all(all,paste_close);
    return all;
}
static void paste_off(void) { fputs("\x1b[?2004l",stdout); fflush(stdout); }
/* "/name" alone or followed by a space: its argument, trimmed; NULL for another command. */
static char *argument(char *cmd, const char *name) {
    size_t n=strlen(name);
    return !strncmp(cmd,name,n) && (!cmd[n] || isspace((unsigned char)cmd[n])) ? trim(cmd+n) : NULL;
}
static void power(const ChatEngine *e, const char *arg) {
    char *end; errno=0; long n=*arg ? strtol(arg,&end,10) : *e->power;
    if (*arg && (errno || *end || n<1 || n>100)) { fprintf(stderr,"picoforge: /power needs N in [1,100]\n"); return; }
    *e->power=(int)n; e->power_changed(e->ctx); printf("Power: %d%%.\n",*e->power);
}
static void resize(const ChatEngine *e, const char *arg) {
    char *end; errno=0; unsigned long n=strtoul(arg,&end,10);
    if (errno || end==arg || *end || n<e->min_context || n>e->max_context)
        fprintf(stderr,"picoforge: /ctx needs N in [%u,%u]\n",e->min_context,e->max_context);
    else e->resize(e->ctx,(uint32_t)n);
}
static void read_message(const ChatEngine *e, const char *path) {
    if (!*path) { fprintf(stderr,"picoforge: /read needs a file path\n"); return; }
    char *text=read_file(path);
    if (text) e->message(e->ctx,text);
    free(text);
}
/* One command or message; false to leave. */
static bool command(const ChatEngine *e, char *cmd, bool color) {
    char *arg;
    if (!strcmp(cmd,"/help")) help(e);
    else if (!strcmp(cmd,"/info")) e->summary(e->ctx,stdout,color);
    else if (!strcmp(cmd,"/quit") || !strcmp(cmd,"/exit")) return false;
    else if (!strcmp(cmd,"/think") || !strcmp(cmd,"/nothink")) {
        bool on=!strcmp(cmd,"/think");
        e->think(e->ctx,on); printf("Thinking %s.\n",on ? "on" : "off");
    }
    else if (!strcmp(cmd,"/reset")) { e->reset(e->ctx); puts("New conversation."); }
    else if ((arg=argument(cmd,"/power"))) power(e,arg);
    else if ((arg=argument(cmd,"/ctx"))) resize(e,arg);
    else if ((arg=argument(cmd,"/read"))) read_message(e,arg);
    else if (e->command && e->command(e->ctx,cmd)) {}
    else if (*cmd=='/') fprintf(stderr,"picoforge: unknown command %s (try /help)\n",cmd);
    else e->message(e->ctx,cmd);
    return true;
}
void chat_loop(const ChatEngine *e) {
    struct sigaction action={0},old; action.sa_handler=interrupt; action.sa_flags=SA_RESTART;
    sigemptyset(&action.sa_mask); if (sigaction(SIGINT,&action,&old)) die("cannot install Ctrl+C handler");
    bool tty=isatty(STDIN_FILENO),color=tty && isatty(STDOUT_FILENO); char *line=NULL; size_t cap=0;
    if (color) prompt="\x1b[1;38;5;81m\xe2\x80\xba\x1b[0m ";   /* "› " */
    if (tty) e->summary(e->ctx,stdout,color);
    if (color) { fputs("\x1b[?2004h",stdout); atexit(paste_off); }   /* bracketed paste, off again at any exit */
    for (bool more=true;more;) {
        if (tty) { fputs(prompt,stdout); fflush(stdout); }
        at_prompt=tty; errno=0;
        ssize_t got=getline(&line,&cap,stdin);
        at_prompt=0;
        if (got<0 && errno==EINTR) { clearerr(stdin); continue; }
        if (got<0) break;
        if (got>(4<<20)) { fprintf(stderr,"picoforge: line longer than 4 MiB\n"); continue; }
        if (!strncmp(line,paste_open,strlen(paste_open))) {   /* a paste is text, even if it starts with '/' */
            char *text=read_paste(line,stdin),*msg=text ? trim(text) : NULL;
            if (msg && *msg) e->message(e->ctx,msg);
            free(text);
        } else {
            char *cmd=trim(line);
            if (*cmd) more=command(e,cmd,color);
        }
        fflush(stdout);   /* a piped stdout is fully buffered: show command output now */
    }
    if (tty) fputc('\n',stdout);
    sigaction(SIGINT,&old,NULL); free(line);
}
