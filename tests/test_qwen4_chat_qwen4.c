/* Qwen4's chat renderer against the Jinja template's own output (tools/oracle/qwen4_chat_cases.py).
 * Without arguments only the rendered bytes are compared, through a tokenizer that carries
 * nothing but the template profile. With a Qwen4 GGUF, its header must select that profile and
 * every rendered prompt must encode to the reference token ids. */
#include "qwen4_text_internal.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    const Qwen4Json *messages, *tools; Qwen4ChatOptions options;
    Qwen4Bytes expected; bool error; const int32_t *ids; size_t count;
} ChatCase;
#include "chat_qwen4_cases.inc"

int main(int argc, char **argv) {
    Qwen4Tokenizer profile_only = {.chat_profile = QW4A_CHAT_QWEN4}, *t = &profile_only;
    Gguf g; Qwen4Config *c = NULL; Qwen4Error e;
    if (argc == 2) {
        gguf_open(argv[1],&g);
        assert(qwen4_config_load(&g,&c,&e) == QW4_OK);
        Qwen4Status s = qwen4_tokenizer_load(&g,c,&t,&e);
        if (s) fprintf(stderr,"tokenizer load: %d %s %s\n",s,e.subject,e.detail);
        assert(s == QW4_OK && t->chat_profile == QW4A_CHAT_QWEN4);
    }
    size_t errors = 0;
    for (size_t i = 0; i < sizeof chats/sizeof *chats; ++i) {
        const ChatCase *test = chats+i; size_t needed;
        Qwen4Status s = qwen4_chat_render(t,test->messages,test->tools,test->options,NULL,0,&needed,&e);
        if (test->error) { assert(s != QW4_OK && !needed); ++errors; continue; }
        if (s) fprintf(stderr,"chat case %zu: status %d %s\n",i,s,e.detail);
        assert(s == QW4_OK);
        uint8_t *out = malloc(needed+1); assert(out);
        assert(qwen4_chat_render(t,test->messages,test->tools,test->options,out,needed,&needed,&e) == QW4_OK);
        if (needed != test->expected.len || memcmp(out,test->expected.data,needed)) {
            fprintf(stderr,"chat case %zu differs:\n%.*s\n--- expected ---\n%.*s\n",i,(int)needed,out,
                    (int)test->expected.len,test->expected.data);
            return 1;
        }
        if (argc == 2) {
            int32_t *ids = malloc((test->count+1)*sizeof *ids); assert(ids); size_t n;
            assert(qwen4_encode(t,(Qwen4Bytes){out,needed},ids,test->count,&n,&e) == QW4_OK);
            assert(n == test->count && !memcmp(ids,test->ids,n*sizeof *ids));
            free(ids);
        }
        free(out);
    }
    printf("Qwen4 chat OK: %zu Jinja fixtures (%zu refused by both), exact bytes%s\n",
           sizeof chats/sizeof *chats,errors,argc == 2 ? " and token ids" : "");
    if (argc == 2) { qwen4_tokenizer_free(t); qwen4_config_free(c); gguf_close(&g); }
    return 0;
}
