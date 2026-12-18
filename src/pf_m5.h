/* pf_m5.h — the Mistral 5 backend of pf_session (pf-agent) and of pf-server (pf_backend.h).
 *
 * Mistral's v15 chat format, as token pieces (control tokens by id, text without control parsing):
 *   <s> [SYSTEM_PROMPT]S[/SYSTEM_PROMPT] (where the system messages are)
 *   before the first user message: [AVAILABLE_TOOLS][{"type": "function", "function": {...}}, ...]
 *   [/AVAILABLE_TOOLS], then [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS] ("none"
 *   without reasoning: the model reasons when the setting is missing)
 *   user: [INST]T[/INST]   tool result: [TOOL_RESULTS]T[/TOOL_RESULTS]
 *   assistant: [THINK]R[/THINK] T [TOOL_CALLS]NAME[ARGS]{json} ... </s>
 *   the prompt ends with [THINK] when the reply reasons.
 * The order follows antirez/ds4 PR #1421 (aca9133, written at Mistral), which omits the setting
 * without reasoning; JSON as Python's json.dumps
 * (", " and ": ", keys in their order, no ASCII escaping). */
#ifndef PICOFORGE_PF_M5_H
#define PICOFORGE_PF_M5_H
#include "pf_session.h"

typedef struct PfM5 PfM5;
extern const PfBackend pf_m5_backend;

bool pf_m5_detect(const char *model_path);             /* the GGUF's architecture is nemochonk */
/* qwen4_metallib: the absolute path of picoforge.metallib; the m5 kernels are found next to it.
 * mtp: MTP drafts (the output does not change). Dies on failure. */
PfM5 *pf_m5_open(const char *model_path, const char *qwen4_metallib, uint32_t context, float temperature, bool mtp);
#endif
