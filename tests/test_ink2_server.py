"""pf-server with Inkling 2.

Tiny fixture (offline, `make test-ink2`): an agent's requests extend the cache whatever it does to
our replies, with canned replies; a checkpoint brings a conversation back after another request.

Real weights (INK2_REAL=1, under the GPU lock, `make test-ink2-model`): the prompt it builds must
equal Transformers' apply_chat_template of the same conversation, token for token — tools declared,
a tool call in the history, its result —, a tool call must come back in the OpenAI format, and the
cache must be reused as above with what the model really writes."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build/ink2/hf"))
MODEL = ROOT / "models/Inkling-2-Mini"
GGUF = MODEL / "Inkling-2-Mini.gguf"
TINY = ROOT / "build/ink2/tiny.gguf"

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


class Server:
    """A pf-server of its own, with its own checkpoints: never the user's."""
    def __init__(self, gguf, *flags, script=None):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.ids_path, self.cache, self.log_path = d / "ids.json", d / "kv-cache", d / "log"
        if script:
            (d / "script.txt").write_text("\n=====\n".join(script) + "\n")
            flags = (*flags, "--script", str(d / "script.txt"))
        self.port = free_port()
        self.log_file = open(self.log_path, "w")
        self.proc = subprocess.Popen([str(ROOT / "pf-server"), "-m", str(gguf), "-c", "8192", "--port", str(self.port),
                                      "--token-ids", str(self.ids_path), "--cache-dir", str(self.cache), *flags],
                                     stderr=self.log_file)
        for _ in range(600):
            if self.proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=1).close()
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("pf-server did not start:\n" + self.log())

    def log(self):
        return self.log_path.read_text()

    def ids(self):
        return json.loads(self.ids_path.read_text())["ids"]

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=60)
        self.log_file.close()
        self.tmp.cleanup()

    def request(self, **body):
        data = json.dumps({"model": "inkling", "tools": TOOLS, "max_tokens": 512, **body}).encode()
        return urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data, {"Content-Type": "application/json"})

    def chat(self, messages, **body):
        with urllib.request.urlopen(self.request(messages=messages, **body), timeout=900) as r:
            return json.loads(r.read())

    def streamed(self, messages):
        """The message put together from the deltas, as opencode does, and the usage."""
        mine, usage, calls = {"role": "assistant", "content": "", "reasoning_content": ""}, None, {}
        req = self.request(messages=messages, stream=True, stream_options={"include_usage": True})
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r.read().decode().splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    for key in ("content", "reasoning_content"):
                        mine[key] += choice["delta"].get(key) or ""
                    for c in choice["delta"].get("tool_calls") or []:
                        got = calls.setdefault(c["index"], {"type": "function", "function": {"name": "", "arguments": ""}})
                        got["id"] = c.get("id") or got["id"]
                        for key in ("name", "arguments"):
                            got["function"][key] += c["function"].get(key) or ""
        if calls:
            mine["tool_calls"] = [calls[i] for i in sorted(calls)]
        return mine, usage


def cached(usage):
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)


def held(usage):
    """What the cache held after a request: the prompt and the reply, all but perhaps its last token."""
    return usage["prompt_tokens"] + usage["completion_tokens"] - 1


@unittest.skipUnless(TINY.exists() and (ROOT / "pf-server").exists(), "tiny fixture or pf-server missing")
class TinyServerTests(unittest.TestCase):
    CALL_TEXT = ("I will compute it.\n</think>\n\nOne moment.\n\n<tool_call>\n<function=calculator>\n<parameter=expression>\n"
                 "1234*5678\n</parameter>\n</function>\n</tool_call>")

    def start(self, *flags, **kw):
        server = Server(TINY, *flags, **kw)
        self.addCleanup(server.stop)
        return server

    def agent(self, change):
        """An agent's steps (a call, its result, two more questions), our reply changed by the client."""
        server = self.start(script=[self.CALL_TEXT, "Now the answer.\n</think>\n\n7006652", "Thinking again.\n</think>\n\nYes.\n",
                                    "Done.\n</think>\n\nBye."])
        msgs, before = [SYSTEM, USER], None
        for step in range(4):
            mine, usage = server.streamed(msgs)
            if before is not None:
                self.assertGreaterEqual(cached(usage), before, f"step {step}")
            before = held(usage)
            change(mine)
            msgs.append(mine)
            msgs.append({"role": "tool", "tool_call_id": mine["tool_calls"][0]["id"], "content": "7006652"} if step == 0
                        else {"role": "user", "content": f"Question {step}?"})
        self.assertIn("Now the answer.", bytes(i for i in server.ids() if i < 256).decode())   # our reasoning stays

    def test_streamed_reasoning_sent_back(self):
        self.agent(lambda mine: None)

    def test_reasoning_dropped(self):
        self.agent(lambda mine: mine.pop("reasoning_content"))

    def test_reply_changed_in_form_only(self):
        """Trimmed, and the call's arguments written with spaces: still our reply."""
        def change(mine):
            mine["content"] = mine["content"].strip() or None
            for c in mine.get("tool_calls", []):
                c["function"]["arguments"] = json.dumps(json.loads(c["function"]["arguments"]), indent=2)
        self.agent(change)

    def test_edited_reply_is_not_ours(self):
        """Another answer in our place is the client's: its text is in the next prompt, not ours."""
        server = self.start(script=["Why.\n</think>\n\nfirst answer", "Ok.\n</think>\n\nsecond"])
        msgs = [SYSTEM, USER]
        mine, _ = server.streamed(msgs)
        mine["content"] = "edited answer"
        server.streamed([*msgs, mine, {"role": "user", "content": "Go on"}])
        text = bytes(i for i in server.ids() if i < 256).decode()
        self.assertIn("edited answer", text)
        self.assertNotIn("first answer", text)

    def test_checkpoint_after_another_request(self):
        """Real greedy generations: a request in between costs a checkpoint load, not a prefill, and
        the reply to a repeated request has the same tokens."""
        server = self.start("--cache-min", "64")
        ask = dict(messages=[SYSTEM, {"role": "user", "content": "What is 1234 times 5678? " * 20}], max_tokens=8, temperature=0)
        other = dict(messages=[{"role": "user", "content": "A title, please."}], max_tokens=4, temperature=0, tools=[])
        first = server.chat(**ask)
        ids = server.ids()
        self.assertEqual(server.log().count("kv cache: saved"), 2, server.log())      # the system block, the prompt's end
        server.chat(**other)
        again = server.chat(**ask)
        self.assertIn("kv cache: loaded", server.log())
        self.assertEqual(cached(again["usage"]), again["usage"]["prompt_tokens"] - 1)
        self.assertEqual(server.ids(), ids)
        self.assertEqual(cached(first["usage"]), 0)
        # another session of the same agent starts from the system block
        fresh = server.chat(messages=[SYSTEM, {"role": "user", "content": "Something else."}], max_tokens=4, temperature=0)
        self.assertGreater(cached(fresh["usage"]), 64)

    def test_a_full_disk_gets_no_checkpoint(self):
        server = self.start("--cache-min", "64", "--cache-free-mb", str(1 << 24))        # 16 TiB to leave free
        server.chat([SYSTEM, {"role": "user", "content": "What is 1234 times 5678? " * 20}], max_tokens=4, temperature=0)
        self.assertIn("tokens not saved", server.log())
        self.assertEqual(list(server.cache.iterdir()), [])

    def test_the_log_says_why_a_prompt_is_read_again(self):
        """Each kind of cache miss has its reason in the log; --trace shows the tokens that differ."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trace = Path(tmp.name) / "trace.txt"
        server = self.start("--no-cache", "--trace", str(trace))
        g = dict(max_tokens=8, temperature=0)
        ask = [SYSTEM, {"role": "user", "content": "First question"}]

        def miss(messages, **kw):
            misses = server.log().count("cache miss")
            usage = server.chat(messages, **g, **kw)["usage"]
            lines = [line for line in server.log().splitlines() if "cache miss" in line]
            self.assertEqual(cached(usage), 0)
            self.assertEqual(len(lines), misses + 1, server.log())
            return lines[-1]

        first = server.chat(ask, **g)["usage"]
        self.assertNotIn("cache miss", server.log())                # an empty cache is not a miss
        self.assertIn(f"#1 chat, 2 messages, 1 tools: {first['prompt_tokens']} tokens, 0 reused, {first['prompt_tokens']} to read",
                      server.log())
        self.assertIn("#1 first token after", server.log())
        self.assertIn("#1 done in", server.log())
        edited = [*ask, {"role": "assistant", "content": "Not what you wrote"}, {"role": "user", "content": "Go on"}]
        line = miss(edited)
        self.assertIn(f"shares the first {first['prompt_tokens']}", line.replace(str(first["prompt_tokens"] + 1), str(first["prompt_tokens"])))
        self.assertIn("our last reply came back changed", line)
        self.assertIn("a shorter prompt", miss(edited))             # the same again: a retry
        self.assertIn("another conversation, or an earlier message changed",
                      miss([SYSTEM, {"role": "user", "content": "Another question"}]))
        self.assertIn("another system prompt or other tools", miss([OTHER_SYSTEM, *ask[1:]]))
        self.assertIn("another system prompt or other tools", miss([OTHER_SYSTEM, *ask[1:]], tools=[]))
        text = trace.read_text()
        self.assertEqual(text.count("cache miss"), 5)
        self.assertRegex(text, r'!= live .* \| prompt \d+ "N"')     # the first byte of the edited reply
        self.assertEqual(trace.stat().st_mode & 0o777, 0o600)

    def test_context_length_error(self):
        server = self.start()
        with self.assertRaises(urllib.error.HTTPError) as e:
            server.chat([{"role": "user", "content": "x" * 9000}])
        with e.exception as reply:
            self.assertEqual(reply.code, 400)
            self.assertEqual(json.loads(reply.read())["error"]["code"], "context_length_exceeded")


@unittest.skipUnless(os.environ.get("INK2_REAL") == "1" and GGUF.exists(), "real weights: make test-ink2-model")
class InklingServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(MODEL)
        cls.server = Server(GGUF, "--cache-min", "256")

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def chat(self, messages):
        return self.server.chat(messages), self.server.ids()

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
        reused = cached(second["usage"])
        print("first prompt", first["usage"]["prompt_tokens"], "+ reply", first["usage"]["completion_tokens"],
              "; second prompt", second["usage"]["prompt_tokens"], "cached", reused)
        self.assertGreaterEqual(reused, held(first["usage"]))

    def rounds(self, system, with_reasoning):
        """Three requests of one conversation, each reply sent back: each reuses all the cache held."""
        msgs, before = [{"role": "system", "content": system}], None
        for question in ("Say hello in one short sentence.", "Now in French.", "Now in German."):
            msgs.append({"role": "user", "content": question})
            mine, usage = self.server.streamed(msgs)
            print("cached", cached(usage), "of", before)
            if before is not None:
                self.assertGreaterEqual(cached(usage), before)
            before = held(usage)
            if with_reasoning:
                self.assertTrue(mine["reasoning_content"], "the reply has no reasoning: the test shows nothing")
            else:
                mine.pop("reasoning_content")
            msgs.append(mine)

    def test_4_reasoning_sent_back(self):
        """opencode sends the reasoning back with the reply: each request still extends the cache."""
        self.rounds("You are a polite translator.", True)

    def test_5_third_request_without_reasoning(self):
        """The replies come back without their reasoning: the request after the second reply must
        recognize a prompt that itself holds an earlier reply."""
        self.rounds("You are a terse translator.", False)

    def test_6_conversation_after_another_request(self):
        """A request in between: the conversation goes on from a checkpoint, our reply included."""
        msgs = [{"role": "system", "content": "You are a patient reader. " * 80}, {"role": "user", "content": "Say hello."}]
        mine, first = self.server.streamed(msgs)
        self.server.chat([{"role": "user", "content": "A three-word title about cats."}], max_tokens=32)
        loads = self.server.log().count("kv cache: loaded")
        _, second = self.server.streamed([*msgs, mine, {"role": "user", "content": "And goodbye."}])
        print("cached", cached(second), "of", held(first))
        self.assertGreaterEqual(cached(second), held(first))
        self.assertEqual(self.server.log().count("kv cache: loaded"), loads + 1)

    def test_7_client_gone_during_the_prefill(self):
        """The client hangs up during a long prefill: it stops after the block it is in (2048
        tokens, ~6 s), instead of reading all of it and holding up the next request."""
        body = self.server.request(messages=[{"role": "user", "content": "one two three four five six seven " * 950}]).data
        done = self.server.log().count("client gone")
        with socket.create_connection(("127.0.0.1", self.server.port)) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: %d\r\n\r\n" % len(body) + body)
            time.sleep(1)
        began = time.time()
        while self.server.log().count("client gone") == done and time.time() - began < 60:
            time.sleep(0.2)
        waited = time.time() - began
        print(f"stopped {waited:.1f} s after the client hung up:", self.server.log().strip().splitlines()[-1])
        self.assertLess(waited, 10)
        # a retry goes on from what was read: whole blocks, not the whole prompt
        usage = self.server.chat([{"role": "user", "content": "one two three four five six seven " * 950}], max_tokens=4)["usage"]
        print("the retry reuses", cached(usage), "of", usage["prompt_tokens"])
        self.assertEqual(cached(usage), 2048)


if __name__ == "__main__":
    unittest.main()
