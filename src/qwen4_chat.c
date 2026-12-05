/* Chat rendering: one hand-written renderer per admitted template (qwen4_chat_templates.inc). */
#include "qwen4_text_internal.h"
#include "qwen4_chat_templates.inc"
#include <math.h>
#include <locale.h>
#include <xlocale.h>
#include <inttypes.h>
static bool same_text(Qwen4Bytes b, const char *const *chunks, size_t count) {
    size_t pos = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t n = strlen(chunks[i]);
        if (n > b.len-pos || memcmp(b.data+pos,chunks[i],n)) return false;
        pos += n;
    }
    return pos == b.len;
}
int qw4a_template_profile(Qwen4Bytes b) {
    if (same_text(b,template_flash_next,sizeof template_flash_next/sizeof *template_flash_next)) return QW4A_CHAT_FLASH_NEXT;
    if (same_text(b,template_qwen4,sizeof template_qwen4/sizeof *template_qwen4)) return QW4A_CHAT_QWEN4;
    return -1;
}

/* Specialized renderer of the admitted template, not a Jinja interpreter. */
typedef struct { uint8_t *data; size_t len, cap; Qwen4Status status; Qwen4Error *error; } Text;
static void fail(Text *b, Qwen4Status s, const char *detail) {
    if (!b->status) b->status = qw4a_error(b->error,s,"chat",detail);
}
static void put(Text *b, Qwen4Bytes s) {
    if (b->status || !s.len) return;
    if (s.len > 16*1024*1024-b->len) { fail(b,QW4_RANGE,"16 MiB rendering limit"); return; }
    size_t total = b->len+s.len;
    if (total > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < total) cap *= 2;
        uint8_t *p = realloc(b->data,cap);
        if (!p) { fail(b,QW4_OOM,"render allocation"); return; }
        b->data = p; b->cap = cap;
    }
    memcpy(b->data+b->len,s.data,s.len); b->len = total;
}
static void literal(Text *b, const char *s) { put(b,(Qwen4Bytes){(const uint8_t *)s,strlen(s)}); }
static bool eq(Qwen4Bytes a, const char *s) { return a.len == strlen(s) && (!a.len || !memcmp(a.data,s,a.len)); }
static const Qwen4Json *member(const Qwen4Json *v, const char *key) {
    if (!v || v->kind != QW4_JSON_OBJECT) return NULL;
    for (size_t i = 0; i < v->as.object.count; ++i)
        if (eq(v->as.object.items[i].key,key)) return v->as.object.items[i].value;
    return NULL;
}
static bool string_is(const Qwen4Json *v, const char *s) { return v && v->kind == QW4_JSON_STRING && eq(v->as.string,s); }
static bool valid_string(Qwen4Bytes s) {
    if (s.len && !s.data) return false;
    for (size_t pos = 0; pos < s.len;) {
        unsigned cp; int k = qw4a_utf8(s.data+pos,s.len-pos,&cp);
        if (k <= 0) return false;
        pos += (size_t)k;
    }
    return true;
}
typedef struct { const Qwen4Json *stack[64]; size_t nodes, bytes; } TreeCheck;
static bool tree_string(Text *b, TreeCheck *c, Qwen4Bytes s) {
    if (s.len > QW4A_TEXT_LIMIT-c->bytes) { fail(b,QW4_RANGE,"JSON text budget"); return false; }
    c->bytes += s.len;
    if (!valid_string(s)) { fail(b,QW4_FORMAT,"JSON string UTF-8"); return false; }
    return true;
}
static void validate_tree(Text *b, TreeCheck *c, const Qwen4Json *v, size_t depth) {
    if (b->status) return;
    if (!v) { fail(b,QW4_INVALID_ARGUMENT,"null JSON node"); return; }
    if (depth == 64 || ++c->nodes > 100000) { fail(b,QW4_RANGE,"JSON depth/node budget"); return; }
    for (size_t i = 0; i < depth; ++i)
        if (c->stack[i] == v) { fail(b,QW4_FORMAT,"cyclic JSON tree"); return; }
    c->stack[depth] = v;
    switch (v->kind) {
    case QW4_JSON_NULL: case QW4_JSON_BOOL: case QW4_JSON_INT: break;
    case QW4_JSON_FLOAT: if (!isfinite(v->as.number)) fail(b,QW4_NONFINITE,"JSON number"); break;
    case QW4_JSON_STRING: tree_string(b,c,v->as.string); break;
    case QW4_JSON_ARRAY:
        if (v->as.array.count > 100000 || (v->as.array.count && !v->as.array.items)) {
            fail(b,QW4_RANGE,"JSON array"); break;
        }
        for (size_t i = 0; i < v->as.array.count && !b->status; ++i)
            validate_tree(b,c,v->as.array.items+i,depth+1);
        break;
    case QW4_JSON_OBJECT:
        if (v->as.object.count > 4096 || (v->as.object.count && !v->as.object.items)) {
            fail(b,QW4_RANGE,"JSON object"); break;
        }
        for (size_t i = 0; i < v->as.object.count && !b->status; ++i) {
            const Qwen4JsonMember *m = v->as.object.items+i;
            if (!tree_string(b,c,m->key)) break;
            for (size_t j = 0; j < i; ++j) {
                Qwen4Bytes k = v->as.object.items[j].key;
                if (k.len == m->key.len && (!k.len || !memcmp(k.data,m->key.data,k.len)))
                    fail(b,QW4_FORMAT,"duplicate JSON key");
            }
            validate_tree(b,c,m->value,depth+1);
        }
        break;
    default: fail(b,QW4_TYPE,"JSON kind");
    }
}
static void quoted_string(Text *b, Qwen4Bytes s) {
    literal(b,"\"");
    for (size_t i = 0; i < s.len; ++i) {
        uint8_t x = s.data[i];
        switch (x) {
        case '"': literal(b,"\\\""); break;
        case '\\': literal(b,"\\\\"); break;
        case '\b': literal(b,"\\b"); break;
        case '\f': literal(b,"\\f"); break;
        case '\n': literal(b,"\\n"); break;
        case '\r': literal(b,"\\r"); break;
        case '\t': literal(b,"\\t"); break;
        default:
            if (x < 32) { char escape[7]; snprintf(escape,sizeof escape,"\\u%04x",x); literal(b,escape); }
            else put(b,(Qwen4Bytes){s.data+i,1});
        }
    }
    literal(b,"\"");
}
/* Python repr uses the shortest decimal round-trip, fixed for exponents
 * [-4,15], scientific otherwise. libc rounds each candidate in a private C
 * locale: no global setlocale, no dependence on a caller's decimal separator. */
static void json_float(Text *b, double x) {
    locale_t loc = newlocale(LC_NUMERIC_MASK,"C",NULL);
    if (!loc) { fail(b,QW4_OOM,"numeric locale"); return; }
    char candidate[64];
    for (int precision = 1; precision <= 17; ++precision) {
        snprintf_l(candidate,sizeof candidate,loc,"%.*e",precision-1,x);
        if (strtod_l(candidate,NULL,loc) == x) break;
    }
    freelocale(loc);
    char *exponent = strchr(candidate,'e');
    if (!exponent) { fail(b,QW4_FORMAT,"float serialization"); return; }
    int exp = (int)strtol(exponent+1,NULL,10);
    char digits[20]; size_t n = 0;
    const char *p = candidate;
    if (*p == '-') { literal(b,"-"); ++p; }
    while (p < exponent) { if (*p != '.') digits[n++] = *p; ++p; }
    if (exp < -4 || exp >= 16) {
        put(b,(Qwen4Bytes){(const uint8_t *)digits,1});
        if (n > 1) { literal(b,"."); put(b,(Qwen4Bytes){(const uint8_t *)digits+1,n-1}); }
        literal(b,exponent);
    } else if (exp >= 0) {
        size_t whole = (size_t)exp+1;
        for (size_t i = 0; i < whole; ++i)
            if (i < n) put(b,(Qwen4Bytes){(const uint8_t *)digits+i,1}); else literal(b,"0");
        literal(b,".");
        if (n > whole) put(b,(Qwen4Bytes){(const uint8_t *)digits+whole,n-whole}); else literal(b,"0");
    } else {
        literal(b,"0.");
        for (int i = -1; i > exp; --i) literal(b,"0");
        put(b,(Qwen4Bytes){(const uint8_t *)digits,n});
    }
}
static void json_value(Text *b, const Qwen4Json *v) {
    if (b->status) return;
    switch (v->kind) {
    case QW4_JSON_NULL: literal(b,"null"); break;
    case QW4_JSON_BOOL: literal(b,v->as.boolean ? "true" : "false"); break;
    case QW4_JSON_INT: { char num[32]; snprintf(num,sizeof num,"%" PRId64,v->as.integer); literal(b,num); break; }
    case QW4_JSON_FLOAT: json_float(b,v->as.number); break;
    case QW4_JSON_STRING: quoted_string(b,v->as.string); break;
    case QW4_JSON_ARRAY:
        literal(b,"[");
        for (size_t i = 0; i < v->as.array.count; ++i) {
            if (i) literal(b,", ");
            json_value(b,v->as.array.items+i);
        }
        literal(b,"]"); break;
    case QW4_JSON_OBJECT:
        literal(b,"{");
        for (size_t i = 0; i < v->as.object.count; ++i) {
            if (i) literal(b,", ");
            quoted_string(b,v->as.object.items[i].key); literal(b,": ");
            json_value(b,v->as.object.items[i].value);
        }
        literal(b,"}"); break;
    }
}
static bool python_space(unsigned cp) {
    return (cp >= 9 && cp <= 13) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 ||
        cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
static Qwen4Bytes trim(Qwen4Bytes s) {
    size_t first = s.len, last = s.len;
    for (size_t pos = 0; pos < s.len;) {
        unsigned cp; int width = qw4a_utf8(s.data+pos,s.len-pos,&cp);
        /* All strings have already passed structural UTF-8 validation. */
        if (!python_space(cp)) { if (first == s.len) first = pos; last = pos+(size_t)width; }
        pos += (size_t)width;
    }
    return (Qwen4Bytes){s.data ? s.data+first : NULL,last-first};
}
static bool fields(Text *b, const Qwen4Json *v, const char *const *allowed) {
    if (!v || v->kind != QW4_JSON_OBJECT) { fail(b,QW4_TYPE,"object schema"); return false; }
    for (size_t i = 0; i < v->as.object.count; ++i) {
        bool found = false;
        for (size_t j = 0; allowed[j]; ++j) if (eq(v->as.object.items[i].key,allowed[j])) found = true;
        if (!found) { fail(b,QW4_UNSUPPORTED,"unknown schema field"); return false; }
    }
    return true;
}
static void content(Text *b, const Qwen4Json *v, bool qwen4) {
    if (!v || v->kind == QW4_JSON_NULL) return;
    if (v->kind == QW4_JSON_STRING) { put(b,v->as.string); return; }
    if (v->kind != QW4_JSON_ARRAY) { fail(b,QW4_TYPE,"content schema"); return; }
    static const char *const allowed[] = {"text","type",NULL};
    for (size_t i = 0; i < v->as.array.count; ++i) {
        const Qwen4Json *item = v->as.array.items+i, *type = member(item,"type");
        if (member(item,"image") || member(item,"image_url") || member(item,"video") ||
            string_is(type,"image") || string_is(type,"video")) {
            fail(b,QW4_UNSUPPORTED,"multimodal content"); return;
        }
        if (!fields(b,item,allowed)) return;
        const Qwen4Json *text = member(item,"text");
        /* Flash-Next: {"text": s}, type optional. Qwen4: {"type": "text"}, text optional. */
        bool typed = string_is(type,"text"), has_text = text && text->kind == QW4_JSON_STRING;
        if (qwen4 ? !typed || (text && !has_text) : !has_text || (type && !typed)) {
            fail(b,QW4_TYPE,"text part schema"); return;
        }
        if (has_text) put(b,text->as.string);
    }
}
enum Role { SYSTEM, USER, ASSISTANT, TOOL };
typedef struct {
    Text raw; Qwen4Bytes text, reasoning; const Qwen4Json *calls, *call_id; enum Role role;
} Message;
static bool call_schema(Text *b, const Qwen4Json *call) {
    const Qwen4Json *id = member(call,"id");
    if (id && id->kind != QW4_JSON_STRING && id->kind != QW4_JSON_NULL) { fail(b,QW4_TYPE,"tool call id"); return false; }
    static const char *const wrapper[] = {"function","id","type",NULL};
    static const char *const direct[] = {"name","arguments","id","type",NULL};
    const Qwen4Json *fn = member(call,"function");
    if (fn) { if (!fields(b,call,wrapper)) return false; call = fn; }
    if (!fields(b,call,direct)) return false;
    const Qwen4Json *name = member(call,"name"), *args = member(call,"arguments");
    if (!name || name->kind != QW4_JSON_STRING || !name->as.string.len ||
        (args && args->kind != QW4_JSON_OBJECT && !string_is(args,""))) {
        fail(b,QW4_TYPE,"function name/arguments schema"); return false;
    }
    return true;
}
/* Qwen4 differences: a "developer" role (rendered as system), system messages anywhere, only the
 * assistant's text is trimmed, "reasoning" as a second name of reasoning_content. */
static void message_schema(Text *b, const Qwen4Json *v, Message *m, size_t index, bool qwen4) {
    static const char *const allowed[] = {"role","content","reasoning_content","tool_calls","name","tool_call_id",NULL};
    static const char *const allowed4[] = {"role","content","reasoning_content","reasoning","tool_calls","name","tool_call_id",NULL};
    if (!fields(b,v,qwen4 ? allowed4 : allowed)) return;
    const Qwen4Json *role = member(v,"role"), *reason = member(v,"reasoning_content");
    if (qwen4 && !reason) reason = member(v,"reasoning");
    m->call_id = member(v,"tool_call_id");
    if (m->call_id && m->call_id->kind == QW4_JSON_NULL) m->call_id = NULL;
    if (m->call_id && m->call_id->kind != QW4_JSON_STRING) { fail(b,QW4_TYPE,"tool_call_id schema"); return; }
    if (string_is(role,"system") || (qwen4 && string_is(role,"developer"))) m->role = SYSTEM;
    else if (string_is(role,"user")) m->role = USER;
    else if (string_is(role,"assistant")) m->role = ASSISTANT;
    else if (string_is(role,"tool")) m->role = TOOL;
    else { fail(b,QW4_FORMAT,"message role"); return; }
    if (m->role == SYSTEM && index && !qwen4) { fail(b,QW4_FORMAT,"system must be first"); return; }
    m->raw.error = b->error; content(&m->raw,member(v,"content"),qwen4);
    if (m->raw.status) { b->status = m->raw.status; return; }
    m->text = (Qwen4Bytes){m->raw.data,m->raw.len};
    if (!qwen4 || m->role == ASSISTANT) m->text = trim(m->text);
    if (reason && reason->kind == QW4_JSON_STRING) m->reasoning = trim(reason->as.string);
    else if (reason && reason->kind != QW4_JSON_NULL) { fail(b,QW4_TYPE,"reasoning_content schema"); return; }
    m->calls = member(v,"tool_calls");
    if (!m->calls || m->calls->kind == QW4_JSON_NULL) { m->calls = NULL; return; }
    if (m->calls->kind != QW4_JSON_ARRAY || m->role != ASSISTANT) { fail(b,QW4_TYPE,"tool_calls schema"); return; }
    for (size_t i = 0; i < m->calls->as.array.count; ++i)
        if (!call_schema(b,m->calls->as.array.items+i)) return;
}
static void tools_schema(Text *b, const Qwen4Json *tools) {
    if (!tools || tools->kind == QW4_JSON_NULL) return;
    if (tools->kind != QW4_JSON_ARRAY) { fail(b,QW4_TYPE,"tools must be an array"); return; }
    static const char *const allowed[] = {"type","function",NULL};
    static const char *const fn_fields[] = {"name","description","parameters","strict",NULL};
    for (size_t i = 0; i < tools->as.array.count; ++i) {
        const Qwen4Json *t = tools->as.array.items+i, *fn = member(t,"function");
        if (!fields(b,t,allowed) || !fields(b,fn,fn_fields)) return;
        const Qwen4Json *name = member(fn,"name"), *parameters = member(fn,"parameters");
        const Qwen4Json *description = member(fn,"description"), *strict = member(fn,"strict");
        if (!string_is(member(t,"type"),"function") || !name || name->kind != QW4_JSON_STRING ||
            !name->as.string.len || (parameters && parameters->kind != QW4_JSON_OBJECT) ||
            (description && description->kind != QW4_JSON_STRING) || (strict && strict->kind != QW4_JSON_BOOL)) {
            fail(b,QW4_TYPE,"tool definition schema"); return;
        }
    }
}
static void render_calls(Text *b, const Message *m) {
    if (!m->calls) return;
    for (size_t i = 0; i < m->calls->as.array.count; ++i) {
        const Qwen4Json *call = m->calls->as.array.items+i, *fn = member(call,"function");
        if (fn) call = fn;
        if (!i && m->text.len) literal(b,"\n\n"); else if (i) literal(b,"\n");
        literal(b,"<tool_call>\n<function="); put(b,member(call,"name")->as.string); literal(b,">\n");
        const Qwen4Json *args = member(call,"arguments");
        if (args && args->kind == QW4_JSON_OBJECT) for (size_t j = 0; j < args->as.object.count; ++j) {
            const Qwen4JsonMember *a = args->as.object.items+j;
            literal(b,"<parameter="); put(b,a->key); literal(b,">\n");
            if (a->value->kind == QW4_JSON_STRING) put(b,a->value->as.string); else json_value(b,a->value);
            literal(b,"\n</parameter>\n");
        }
        literal(b,"</function>\n</tool_call>");
    }
}
static bool tool_response(Qwen4Bytes s) {
    static const char open[] = "<tool_response>", close[] = "</tool_response>";
    return s.len >= sizeof open+sizeof close-2 && !memcmp(s.data,open,sizeof open-1) &&
        !memcmp(s.data+s.len-(sizeof close-1),close,sizeof close-1);
}

static const char reason_xhigh[] =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

static const char reason_low[] =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

static const char call_instructions[] =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

static void render(Text *b, const Message *m, size_t n, const Qwen4Json *tools,
                   Qwen4ChatOptions options, size_t last_query) {
    const char *reason = "";
    if (options.enable_thinking != QW4_FALSE) {
        if (options.reasoning_effort == QW4_EFFORT_OMITTED || options.reasoning_effort >= QW4_EFFORT_XHIGH)
            reason = reason_xhigh;
        else if (options.reasoning_effort == QW4_EFFORT_LOW) reason = reason_low;
    }
    Qwen4Bytes system = m[0].role == SYSTEM ? m[0].text : (Qwen4Bytes){NULL,0};
    bool has_tools = tools && tools->kind == QW4_JSON_ARRAY && tools->as.array.count;
    if (has_tools || *reason || system.len) {
        literal(b,"<|im_start|>system\n"); literal(b,reason);
        if (has_tools) {
            if (*reason) literal(b,"\n\n");
            literal(b,"# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for (size_t i = 0; i < tools->as.array.count; ++i) {
                literal(b,"\n"); json_value(b,tools->as.array.items+i);
            }
            literal(b,"\n</tools>"); literal(b,call_instructions);
        }
        if (system.len) {
            if (*reason || has_tools) literal(b,"\n\n");
            put(b,system);
        }
        literal(b,"<|im_end|>\n");
    }
    for (size_t i = 0; i < n; ++i) {
        const Message *msg = m+i;
        switch (msg->role) {
        case SYSTEM: break;
        case USER:
            literal(b,"<|im_start|>user\n"); put(b,msg->text); literal(b,"<|im_end|>\n"); break;
        case ASSISTANT:
            literal(b,"<|im_start|>assistant\n");
            if (options.preserve_thinking != QW4_FALSE || i > last_query) {
                literal(b,"<think>\n"); put(b,msg->reasoning); literal(b,"\n</think>\n\n");
            }
            put(b,msg->text); render_calls(b,msg); literal(b,"<|im_end|>\n"); break;
        case TOOL:
            if (i && m[i-1].role != TOOL) literal(b,"<|im_start|>user");
            literal(b,"\n<tool_response>\n"); put(b,msg->text); literal(b,"\n</tool_response>");
            if (i+1 == n || m[i+1].role != TOOL) literal(b,"<|im_end|>\n");
            break;
        }
    }
    if (options.add_generation_prompt) {
        literal(b,"<|im_start|>assistant\n");
        literal(b,options.enable_thinking == QW4_FALSE ? "<think>\n\n</think>\n\n" : "<think>\n");
    }
}

/* ---- Qwen4 ---- */
static const char tools_head4[] =
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
static const char tools_tail4[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/* The template sorts each run of consecutive tool results into the order of the calls of the
 * last assistant message, but only when every result names one of those calls (tool_call_id).
 * `order` receives the message indices in rendering order. The sort is stable, like Python's. */
static size_t call_position(const Qwen4Json *calls, const Qwen4Json *id) {
    size_t position = 0;
    for (size_t i = 0; calls && id && i < calls->as.array.count; ++i) {
        const Qwen4Json *call_id = member(calls->as.array.items+i,"id");
        if (!call_id || call_id->kind != QW4_JSON_STRING) continue;      /* calls without an id do not count */
        if (call_id->as.string.len == id->as.string.len &&
            (!id->as.string.len || !memcmp(call_id->as.string.data,id->as.string.data,id->as.string.len))) return position;
        ++position;
    }
    return SIZE_MAX;
}
static void tool_order(const Message *m, size_t n, size_t *order, size_t *position) {
    const Qwen4Json *calls = NULL;
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = 0; i < n;) {
        if (m[i].role != TOOL) { if (m[i].role == ASSISTANT) calls = m[i].calls; ++i; continue; }
        size_t end = i; bool resolved = true;
        for (; end < n && m[end].role == TOOL; ++end)
            if ((position[end] = call_position(calls,m[end].call_id)) == SIZE_MAX) resolved = false;
        for (size_t a = i+1; resolved && a < end; ++a)                   /* insertion sort of the run */
            for (size_t k = a; k > i && position[order[k-1]] > position[order[k]]; --k) {
                size_t t = order[k]; order[k] = order[k-1]; order[k-1] = t;
            }
        i = end;
    }
}
static void render_calls4(Text *b, const Message *m) {
    for (size_t i = 0; m->calls && i < m->calls->as.array.count; ++i) {
        const Qwen4Json *call = m->calls->as.array.items+i, *fn = member(call,"function");
        if (fn) call = fn;
        literal(b,"<tool_call>\n<function="); put(b,member(call,"name")->as.string); literal(b,">\n");
        const Qwen4Json *args = member(call,"arguments");
        if (args && args->kind == QW4_JSON_OBJECT) for (size_t j = 0; j < args->as.object.count; ++j) {
            const Qwen4JsonMember *a = args->as.object.items+j;
            literal(b,"<parameter="); put(b,a->key); literal(b,">\n");
            if (a->value->kind == QW4_JSON_STRING) put(b,a->value->as.string); else json_value(b,a->value);
            literal(b,"\n</parameter>\n");
        }
        literal(b,"</function>\n</tool_call>");
    }
}
/* Efforts: thinking off is "off" whatever the effort; low and xhigh are themselves; everything
 * else (omitted, medium, high) is "high", the template's default. Every turn starts with a
 * system message that states the effort; the thinking block is always opened for the model
 * (<think>) and, with thinking off, closed at once. */
static void render_qwen4(Text *b, const Message *m, size_t n, const size_t *order,
                         const Qwen4Json *tools, Qwen4ChatOptions options) {
    bool off = options.enable_thinking == QW4_FALSE;
    literal(b,"<|im_start|>system\nReasoning effort is set to ");
    literal(b,off ? "off" : options.reasoning_effort == QW4_EFFORT_LOW ? "low" :
              options.reasoning_effort == QW4_EFFORT_XHIGH ? "xhigh" : "high");
    literal(b,".");
    if (tools && tools->kind == QW4_JSON_ARRAY && tools->as.array.count) {
        literal(b,tools_head4);
        for (size_t i = 0; i < tools->as.array.count; ++i) { json_value(b,tools->as.array.items+i); literal(b,"\n"); }
        literal(b,tools_tail4);
    }
    literal(b,"<|im_end|>\n");
    size_t last_user = 0;                 /* with preserve_thinking off, reasoning before it is dropped */
    for (size_t i = 0; i < n; ++i) if (m[i].role == USER) last_user = i;
    for (size_t k = 0; k < n; ++k) {
        const Message *msg = m+order[k];
        switch (msg->role) {
        case SYSTEM: case USER:
            literal(b,msg->role == USER ? "<|im_start|>user\n" : "<|im_start|>system\n");
            put(b,msg->text); literal(b,"<|im_end|>\n"); break;
        case ASSISTANT:
            literal(b,"<|im_start|>assistant\n<think>");
            if (options.preserve_thinking != QW4_FALSE || k >= last_user) put(b,msg->reasoning);
            literal(b,"</think>"); put(b,msg->text); render_calls4(b,msg); literal(b,"<|im_end|>\n"); break;
        case TOOL:
            literal(b,"<|im_start|>tool\n"); put(b,msg->text); literal(b,"\n<|im_end|>\n"); break;
        }
    }
    if (options.add_generation_prompt) literal(b,off ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>");
}
Qwen4Status qwen4_chat_render(const Qwen4Tokenizer *tokenizer, const Qwen4Json *messages,
    const Qwen4Json *tools, Qwen4ChatOptions options, uint8_t *out, size_t cap,
    size_t *needed, Qwen4Error *e) {
    if (needed) *needed = 0;
    if (!tokenizer || !messages || !needed || (!out && cap))
        return qw4a_error(e,QW4_INVALID_ARGUMENT,"chat","null argument");
    if (options.enable_thinking < QW4_OMITTED || options.enable_thinking > QW4_TRUE ||
        options.preserve_thinking < QW4_OMITTED || options.preserve_thinking > QW4_TRUE ||
        (options.enable_thinking != QW4_FALSE &&
         (options.reasoning_effort < QW4_EFFORT_OMITTED || options.reasoning_effort > QW4_EFFORT_HIGH)))
        return qw4a_error(e,QW4_RANGE,"chat","option enum");
    Text b = {.error=e}; TreeCheck check = {0};
    validate_tree(&b,&check,messages,0);
    if (tools) validate_tree(&b,&check,tools,0);
    if (b.status) return b.status;
    if (messages->kind != QW4_JSON_ARRAY || !messages->as.array.count)
        return qw4a_error(e,QW4_FORMAT,"chat","nonempty message array required");
    tools_schema(&b,tools);
    if (b.status) return b.status;
    bool qwen4 = tokenizer->chat_profile == QW4A_CHAT_QWEN4;
    size_t n = messages->as.array.count, last_query = SIZE_MAX;
    Message *m = calloc(n,sizeof *m);
    size_t *order = calloc(2*n,sizeof *order);     /* Qwen4: rendering order, then the sort keys */
    if (!m || !order) { free(m); free(order); return qw4a_error(e,QW4_OOM,"chat","message scratch"); }
    for (size_t i = 0; i < n && !b.status; ++i) {
        message_schema(&b,messages->as.array.items+i,m+i,i,qwen4);
        if (m[i].role == USER && !tool_response(m[i].text)) last_query = i;
    }
    if (qwen4) {
        tool_order(m,n,order,order+n);
        if (!b.status) render_qwen4(&b,m,n,order,tools,options);
    } else {
        if (last_query == SIZE_MAX) fail(&b,QW4_FORMAT,"no user query");
        if (!b.status) render(&b,m,n,tools,options,last_query);
    }
    for (size_t i = 0; i < n; ++i) free(m[i].raw.data);
    free(m); free(order);
    if (!b.status) {
        *needed = b.len;
        if (out && cap < b.len) fail(&b,QW4_CAPACITY,"render capacity");
        else if (out && b.len) memcpy(out,b.data,b.len);
    }
    free(b.data);
    return b.status ? b.status : qw4a_error(e,QW4_OK,NULL,NULL);
}
