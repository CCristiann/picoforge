"""pf-server with Inkling 2 on the real weights (INK2_REAL=1, under the GPU lock): the prompt it
builds must equal Transformers' apply_chat_template of the same conversation, token for token —
tools declared, a tool call in the history, its result — and a tool call must come back in the
OpenAI format. Run with `make test-ink2-model`."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build/ink2/hf"))
MODEL = ROOT / "models/Inkling-2-Mini"
GGUF = MODEL / "Inkling-2-Mini.gguf"

TOOLS = [{"type": "function", "function": {
    "name": "calculator", "description": "Evaluate an arithmetic expression.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. 2+2"}},
                   "required": ["expression"]}}}]
SYSTEM = {"role": "system", "content": "You are a helpful assistant. Use the calculator for arithmetic."}
USER = {"role": "user", "content": "What is 1234 times 5678? Use the calculator."}
CALL = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
        "function": {"name": "calculator", "arguments": json.dumps({"expression": "1234*5678"})}}]}
RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "7006652"}
OTHER_SYSTEM = {"role": "system", "content": "You are a careful assistant. Use the calculator for arithmetic."}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(os.environ.get("INK2_REAL") == "1" and GGUF.exists(), "real weights: make test-ink2-model")
class InklingServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(MODEL)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ids_path = Path(cls.tmp.name) / "ids.json"
        cls.port = free_port()
        cls.server = subprocess.Popen([str(ROOT / "pf-server"), "-m", str(GGUF), "-c", "8192", "--port", str(cls.port),
                                       "--token-ids", str(cls.ids_path)], stderr=subprocess.PIPE, text=True)
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/v1/models", timeout=1)
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("pf-server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=60)
        cls.tmp.cleanup()

    def chat(self, messages, max_tokens=512):
        body = {"model": "inkling", "messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "temperature": 0}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        reply = json.loads(urllib.request.urlopen(req, timeout=900).read())
        ids = json.loads(self.ids_path.read_text())["ids"]
        return reply, ids

    def expected(self, messages):
        # the template wants parsed arguments (an OpenAI request carries a JSON string)
        messages = json.loads(json.dumps(messages))
        for m in messages:
            for c in m.get("tool_calls", []):
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        return self.tok.apply_chat_template(messages, tools=TOOLS, tokenize=True, add_generation_prompt=True,
                                            reasoning_effort=0.7, return_dict=False)

    def test_1_prompt_and_tool_call(self):
        reply, ids = self.chat([SYSTEM, USER])
        want = self.expected([SYSTEM, USER])
        self.assertEqual(ids[:len(want)], want, "the prompt differs from apply_chat_template")
        self.assertEqual(reply["usage"]["prompt_tokens"], len(want))
        calls = reply["choices"][0]["message"].get("tool_calls") or []
        print("reply:", json.dumps(reply["choices"][0]["message"])[:300])
        self.assertFalse((reply["choices"][0]["message"].get("reasoning_content") or "").startswith("<think>"))
        self.assertTrue(calls and calls[0]["function"]["name"] == "calculator", "no calculator call")

    def test_2_history_with_tool_result(self):
        """A fresh conversation (another system prompt) with a call and its result in the history."""
        msgs = [OTHER_SYSTEM, USER, CALL, RESULT]
        reply, ids = self.chat(msgs)
        want = self.expected(msgs)
        self.assertEqual(ids[:len(want)], want, "a tool call / result renders differently from apply_chat_template")
        print("final:", reply["choices"][0]["message"].get("content", "")[:200])
        self.assertIn("7006652", reply["choices"][0]["message"].get("content", "").replace(",", ""))

    def test_3_reply_sent_back_reuses_the_cache(self):
        """Our reply comes back without its reasoning (as clients send it): the server swaps in the
        tokens it generated, so the whole first exchange is reused, not prefilled again."""
        first, _ = self.chat([SYSTEM, USER])
        mine = dict(first["choices"][0]["message"])
        mine.pop("reasoning_content", None)
        calls = mine.get("tool_calls") or []
        self.assertTrue(calls)
        result = {"role": "tool", "tool_call_id": calls[0]["id"], "content": "7006652"}
        second, _ = self.chat([SYSTEM, USER, mine, result])
        cached = second["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print("first prompt", first["usage"]["prompt_tokens"], "+ reply", first["usage"]["completion_tokens"],
              "; second prompt", second["usage"]["prompt_tokens"], "cached", cached)
        self.assertGreaterEqual(cached, first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"] - 1)

    def streamed(self, messages):
        """The same request streamed: the message put together from the deltas, as opencode does, and the usage."""
        body = {"model": "inkling", "messages": messages, "tools": TOOLS, "max_tokens": 512, "stream": True,
                "stream_options": {"include_usage": True}}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        mine, usage = {"role": "assistant", "content": "", "reasoning_content": ""}, None
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r.read().decode().splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    for key in ("content", "reasoning_content"):
                        mine[key] += choice["delta"].get(key) or ""
        return mine, usage

    def rounds(self, system, with_reasoning):
        """Three requests of one conversation, each reply sent back: [(needed, cached)] for the second
        and the third, needed being everything the cache held after the request before."""
        msgs, needed, out = [{"role": "system", "content": system}], 0, []
        for i, question in enumerate(("Say hello in one short sentence.", "Now in French.", "Now in German.")):
            msgs.append({"role": "user", "content": question})
            mine, usage = self.streamed(msgs)
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            if i:
                out.append((needed, cached))
            needed = usage["prompt_tokens"] + usage["completion_tokens"] - 1
            if with_reasoning:
                self.assertTrue(mine["reasoning_content"], "the reply has no reasoning: the test shows nothing")
            else:
                mine.pop("reasoning_content")
            msgs.append(mine)
        print("needed, cached:", out)
        return out

    def test_4_reasoning_sent_back(self):
        """opencode sends the reasoning back with the reply: each request still extends the cache."""
        for needed, cached in self.rounds("You are a polite translator.", True):
            self.assertGreaterEqual(cached, needed)

    def test_5_third_request_without_reasoning(self):
        """The replies come back without their reasoning: the request after the second reply must
        recognize a prompt that itself holds an earlier reply."""
        for needed, cached in self.rounds("You are a terse translator.", False):
            self.assertGreaterEqual(cached, needed)


if __name__ == "__main__":
    unittest.main()
