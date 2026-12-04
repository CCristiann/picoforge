"""qwen4_chat_cases.py — reference renderings of Qwen4's chat template (Jinja, through Transformers).

  qwen4_chat_cases.py SOURCE_DIR > tests/fixtures/qwen4/text/chat_qwen4.json

SOURCE_DIR is the official checkpoint folder; only tokenizer-compat/ is read (the Jinja template
and the tokenizers file). Each case records the rendered text and its token ids. Only inputs the
C renderer admits are generated: text content, tool calls with dict arguments, string ids, and
never enable_thinking=False together with an effort (the template refuses that pair; the engine's
API cannot express it, thinking off always renders "off").
"""
import json
import random
import sys
from pathlib import Path


def cases():
    out = []
    user = [{"role": "user", "content": "  Ciao\n"}]

    def add(name, messages=user, **options):
        out.append({"name": name, "messages": messages, "options": {"add_generation_prompt": True, **options}})

    add("default")
    add("thinking-off", enable_thinking=False)
    add("thinking-on", enable_thinking=True)
    for effort in ("low", "high", "xhigh"):
        add("effort-" + effort, reasoning_effort=effort)
        add("effort-on-" + effort, enable_thinking=True, reasoning_effort=effort)
    add("no-generation-prompt", add_generation_prompt=False)
    add("system-untrimmed", [{"role": "system", "content": "  Regole \n"}] + user)
    add("developer-late", user + [{"role": "developer", "content": "dopo"}, {"role": "system", "content": ""}])
    add("parts", [{"role": "user", "content": [{"type": "text", "text": " Ciao"}, {"type": "text"},
                                                {"type": "text", "text": " mondo "}]}])
    add("null-content", [{"role": "user", "content": None}], enable_thinking=False)
    history = [{"role": "user", "content": "Prima"},
               {"role": "assistant", "content": " Risposta ", "reasoning_content": " Ragiono "},
               {"role": "user", "content": "Poi"},
               {"role": "assistant", "content": "Fine\n", "reasoning": "\nR\n"}]
    for preserve in (None, False, True):
        for thinking in (None, False):
            options = {} if preserve is None else {"preserve_thinking": preserve}
            if thinking is not None: options["enable_thinking"] = thinking
            add(f"history-{preserve}-{thinking}", history, **options)
            add(f"history-open-{preserve}-{thinking}", history[:3], **options)
    add("reasoning-null-wins", user + [{"role": "assistant", "content": "x", "reasoning_content": None}])
    tools = [{"type": "function", "function": {"name": "read", "description": "leggi <&> caffè \"x\"",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
             {"type": "function", "function": {"name": "now"}}]
    arguments = {"path": "a.py", "flags": [True, None, 1, 1.5, -0.0, 1e16], "nested": {"z": "è", "a": "<&>\n"}}

    def call(name, call_id=None, args=arguments):
        c = {"type": "function", "function": {"name": name, "arguments": args}}
        if call_id is not None: c["id"] = call_id
        return c

    def result(text, call_id=None):
        m = {"role": "tool", "content": text}
        if call_id is not None: m["tool_call_id"] = call_id
        return m

    asked = {"role": "assistant", "content": " Controllo ", "reasoning_content": "penso",
             "tool_calls": [call("read", "a"), call("now", "b", {}), {"name": "read", "arguments": "", "id": "c"}]}
    add("tools-only", tools=tools)
    add("tools-sorted", user + [asked, result("tre\n", "c"), result("uno", "a"), result(" due", "b")], tools=tools)
    add("tools-duplicate-id", user + [asked, result("b1", "b"), result("a1", "a"), result("b2", "b")], tools=tools)
    add("tools-unknown-id", user + [asked, result("tre", "c"), result("x", "zzz"), result("uno", "a")], tools=tools)
    add("tools-missing-id", user + [asked, result("tre", "c"), result("uno")], tools=tools)
    add("tools-two-runs", user + [asked, result("due", "b"), result("uno", "a"), {"role": "user", "content": "e ora?"},
                                  result("tre", "c"), result("uno bis", "a")], tools=tools)
    add("tools-ids-reset", user + [asked, {"role": "assistant", "content": "senza chiamate"},
                                   result("due", "b"), result("uno", "a")], tools=tools)
    add("tools-calls-without-id", user + [{"role": "assistant", "content": None,
                                           "tool_calls": [call("read"), call("now", "b"), call("read", "a")]},
                                          result("uno", "a"), result("due", "b")], tools=tools, enable_thinking=False)
    add("tool-parts", user + [asked, {"role": "tool", "tool_call_id": "a",
                                      "content": [{"type": "text", "text": " A "}, {"type": "text", "text": "B "}]}])
    add("invalid-role", user + [{"role": "invalid", "content": "no"}])
    add("arguments-not-a-dict", user + [{"role": "assistant", "content": "", "tool_calls": [call("read", "a", "{}")]}])
    add("part-without-type", [{"role": "user", "content": [{"text": "Ciao"}]}])

    rng = random.Random(4035)                       # random conversations: order, ids, options
    for i in range(40):
        ids = [f"call_{k}" for k in range(rng.randint(1, 4))]
        messages = [{"role": "user", "content": rng.choice(["a", " b ", "\n"])}]
        for _ in range(rng.randint(1, 3)):
            given = [call(rng.choice(["read", "now"]), k if rng.random() < 0.8 else None, {"n": rng.randint(0, 9)}) for k in ids]
            messages.append({"role": "assistant", "content": rng.choice([None, "", " t "]), "tool_calls": given,
                             **({"reasoning_content": " r "} if rng.random() < 0.5 else {})})
            answers = [result(f"r{k}", rng.choice(ids + [None, "x"]) if rng.random() < 0.2 else k) for k in ids]
            rng.shuffle(answers)
            messages += answers
            if rng.random() < 0.5: messages.append({"role": "user", "content": "poi"})
        options = {"add_generation_prompt": rng.random() < 0.7}
        if rng.random() < 0.5: options["preserve_thinking"] = rng.random() < 0.5
        if rng.random() < 0.4: options["enable_thinking"] = False
        elif rng.random() < 0.5: options["reasoning_effort"] = rng.choice(["low", "high", "xhigh"])
        if rng.random() < 0.5: options["tools"] = tools
        out.append({"name": f"random-{i}", "messages": messages, "options": options})
    return out


def main(source: Path):
    from jinja2.exceptions import TemplateError
    from transformers import PreTrainedTokenizerFast

    compat = source / "tokenizer-compat"
    template = (compat / "chat_template.jinja").read_text()      # text mode: the file has CRLF line ends
    chat = PreTrainedTokenizerFast(tokenizer_file=str(compat / "tokenizer.json"), chat_template=template,
                                   clean_up_tokenization_spaces=False)
    done = []
    for case in cases():
        try:
            rendered = chat.apply_chat_template(case["messages"], tokenize=False, **case["options"])
            ids = chat.apply_chat_template(case["messages"], tokenize=True, return_dict=False, **case["options"])
            expected = {"rendered": rendered, "ids": ids}
        except TemplateError as error:
            expected = {"error_type": type(error).__name__, "error": str(error)}
        done.append({**case, "expected": expected})
    json.dump(done, sys.stdout, ensure_ascii=False, indent=1, allow_nan=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
