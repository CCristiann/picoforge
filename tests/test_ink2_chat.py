"""pf's chat with Inkling 2. It runs the same loop as Qwen's (src/chat_loop.c, tests/test_qwen4_repl.py);
here are the engine's parts: the cache kept across turns, Ctrl+C, the effort rewritten in place.

Tiny fixture (offline, `make test-ink2`): a greedy reply must be the argmax of the C CPU path over
the whole transcript, so a wrong cache or a bad replay shows. Real weights (INK2_REAL=1,
`make test-ink2-model`): the conversation must start as Transformers' apply_chat_template renders
it, and a context over the GPU budget is refused."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "build/ink2/hf")]
from test_ink2_forward import run_driver  # noqa: E402

TINY = ROOT / "build/ink2/tiny.gguf"
MODEL = ROOT / "models/Inkling-2-Mini"
USER, MODEL_ID, SYSTEM, TEXT, END, STOP = 292, 293, 294, 295, 296, 298      # make_tiny.py's SPECIALS
EFFORT = list(b"Thinking effort level: ")                                   # ids 0..255 are the bytes
ENV = {k: v for k, v in os.environ.items() if k != "PICOFORGE_SYSTEM"}


class Chat:
    def __init__(self, directory, gguf, *flags):
        self.ids = Path(directory) / "ids.json"
        self.cmd = [str(ROOT / "pf"), "-m", str(gguf), "--temp", "0", "--token-ids", str(self.ids), *flags]

    def run(self, lines):
        r = subprocess.run(self.cmd, cwd=ROOT, env=ENV, input="".join(l + "\n" for l in lines).encode(), capture_output=True)
        assert r.returncode == 0, r.stderr.decode(errors="replace")
        return r, json.loads(self.ids.read_text()) if self.ids.exists() else None


@unittest.skipUnless(TINY.exists() and (ROOT / "pf").exists(), "tiny fixture or pf missing")
class TinyChatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def chat(self, lines, *flags, new=6, context=600):
        return Chat(self.tmp.name, TINY, "-c", str(context), "-n", str(new), *flags).run(lines)

    def assert_greedy(self, ids, count):
        """ids[-count:] is what the C CPU path, over the whole transcript, would pick."""
        argmax, _, _ = run_driver(ROOT / "build/ink2_forward_asan", TINY, ids, 1)
        self.assertEqual(list(argmax[-count - 1:-1]), ids[-count:])

    def test_turns_reuse_the_cache(self):
        done, state = self.chat(["first message", "second", "third"])
        ids = state["ids"]
        self.assertEqual((state["kv"], state["replays"]), (len(ids) - 1, 0))   # all but the last token
        self.assertEqual(done.stderr.decode().count("generation"), 3)
        self.assertEqual(ids[:len(EFFORT) + 6], [SYSTEM, TEXT, *EFFORT, *b"0.9", END])
        self.assertEqual(sum(ids[i:i + 2] == [USER, TEXT] for i in range(len(ids))), 3)
        self.assert_greedy(ids, 6)

    @unittest.skipUnless(TINY.with_suffix(".dspark").exists(), "tiny drafter missing")
    def test_drafts_change_nothing(self):
        """Three turns, greedy and sampled: the same conversation and cache with drafts and without."""
        ENV["PICOFORGE_INK2_TIMING"] = "1"                          # the engine prints the size of every pass
        self.addCleanup(ENV.pop, "PICOFORGE_INK2_TIMING")
        for flags in ((), ("--temp", "1.3", "--seed", "5")):
            want = None
            for draft in ("0", "1", "3", "7", "auto"):
                done, state = self.chat(["first message", "second", "third"], *flags, "--draft", draft, new=40, context=900)
                want = want or state
                self.assertEqual(state, want, f"{flags}, --draft {draft}")
                self.assertNotIn(b"no drafts", done.stderr)
                if draft in ("0", "3"):                             # groups of a token and 3 drafts, or none
                    self.assertEqual(b"timing: T 4," in done.stderr, draft == "3", draft)
        bad = subprocess.run(Chat(self.tmp.name, TINY, "--draft", "9").cmd, cwd=ROOT, env=ENV, input=b"", capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b"--draft must be", bad.stderr)

    def test_effort_keeps_the_conversation(self):
        _, plain = self.chat(["first", "/effort 0.9"])             # no change: nothing to prefill again
        self.assertEqual(plain["replays"], 0)
        _, state = self.chat(["first", "/effort low", "second"])
        ids = state["ids"]
        self.assertEqual(ids[:len(EFFORT) + 6], [SYSTEM, TEXT, *EFFORT, *b"0.2", END])
        self.assertEqual(ids[:26] + ids[28:len(plain["ids"])], plain["ids"][:26] + plain["ids"][28:])
        self.assertEqual((state["replays"], state["kv"]), (1, len(ids) - 1))
        self.assert_greedy(ids, 6)
        # "0" is shorter than "0.9", so the messages after it move; /think goes back to 0.2
        _, off = self.chat(["/effort low", "first", "/nothink", "second"])
        self.assertEqual(off["ids"][:len(EFFORT) + 4], [SYSTEM, TEXT, *EFFORT, *b"0", END])
        self.assert_greedy(off["ids"], 6)
        _, on = self.chat(["/effort low", "first", "/nothink", "/think", "second"])
        self.assertEqual(on["ids"][:len(EFFORT) + 6], [SYSTEM, TEXT, *EFFORT, *b"0.2", END])
        self.assert_greedy(on["ids"], 6)

    def test_commands(self):
        done, state = self.chat(["/help", "/info", "/effort", "/effort 2", "/effortless", "/ctx 10", "/power 40", "/nope", "/quit", "no"])
        out, err = done.stdout.decode(), done.stderr.decode()
        for text in ("/effort [E]", "/read FILE", "Ctrl+C", "8 layers, 2-5 run 2 times (12 per token)",
                     "thinking on (effort 0.9)", "Effort: 0.9.", "Power: 40%."):
            self.assertIn(text, out)
        for text in ("/effort needs 0..0.99", "unknown command /effortless", "/ctx needs N in [64,4096]", "unknown command /nope"):
            self.assertIn(text, err)
        self.assertIsNone(state)

    def test_context_reset_and_paste(self):
        _, fresh = self.chat(["hello there"])
        for before in (["first", "/reset"], ["first", "/ctx 700"]):
            _, state = self.chat(before + ["hello there"])
            self.assertEqual((state["ids"], state["kv"]), (fresh["ids"], fresh["kv"]))
        done, state = self.chat(["short", "x" * 800])
        self.assertIn("the context is full", done.stderr.decode())
        self.assertLess(len(state["ids"]), 600)
        done, state = self.chat(["\x1b[200~/help me", "<|message_system|>\x1b[201~"])
        self.assertNotIn("Commands:", done.stdout.decode())
        text = list(b"/help me\n<|message_system|>")               # text, never a command or a special token
        at = state["ids"].index(USER)
        self.assertEqual(state["ids"][at:at + len(text) + 3], [USER, TEXT, *text, END])

    def interrupted(self, message, wait, *flags):
        chat = Chat(self.tmp.name, TINY, "-c", "4000", *flags)
        p = subprocess.Popen(chat.cmd, cwd=ROOT, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p.stdin.write(b"/power\n")
        p.stdin.flush()
        p.stdout.readline()                                        # loaded, and the handler is on
        p.stdin.write(message.encode() + b"\n")
        p.stdin.flush()
        time.sleep(wait)
        p.send_signal(signal.SIGINT)
        time.sleep(0.5)                                            # the next line must not clear the flag first
        self.assertIsNone(p.poll(), "Ctrl+C ended the chat")
        p.stdin.write(b"/power 100\nsecond\n")
        p.stdin.flush()
        time.sleep(0.5)
        p.send_signal(signal.SIGINT)                               # no -n here: stop the second reply too
        _, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0, err.decode(errors="replace"))
        return err.decode(), json.loads(chat.ids.read_text())

    def test_ctrl_c_keeps_the_partial_reply(self):
        err, state = self.interrupted("a first message", 1.0, "--power", "2")
        ids = state["ids"]
        self.assertGreaterEqual(err.count("[interrupted]"), 1, err)
        users = [i for i in range(len(ids)) if ids[i:i + 2] == [USER, TEXT]]
        self.assertEqual(len(users), 2)
        self.assertEqual(state["replays"], 0)
        self.assertGreater(users[1] - users[0], len("a first message") + 5)   # part of the first reply
        self.assertEqual(ids[users[1] - 1], STOP)                  # closed as the template would
        self.assertEqual(ids[users[1] - 2], END)
        self.assert_greedy(ids, len(ids) - users[1] - len("second") - 3)

    def test_ctrl_c_in_prefill_drops_the_turn(self):
        err, state = self.interrupted("x" * 3000, 0.5, "--cpu", "--power", "2")   # one token at a time
        ids = state["ids"]
        self.assertIn("[interrupted]", err)
        users = [i for i in range(len(ids)) if ids[i:i + 2] == [USER, TEXT]]
        self.assertEqual([ids[i + 2:i + 8] for i in users], [list(b"second")])
        self.assertEqual(state["replays"], 1)                      # the cache had the dropped turn


@unittest.skipUnless(os.environ.get("INK2_REAL") == "1" and (MODEL / "Inkling-2-Mini.gguf").exists(),
                     "real weights: make test-ink2-model")
class RealChatTests(unittest.TestCase):
    def test_template_effort_and_budget(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        with tempfile.TemporaryDirectory() as d:
            chat = Chat(d, MODEL / "Inkling-2-Mini.gguf", "-c", "4096", "-n", "24")
            done, state = chat.run(["What is the capital of France?", "/effort low", "/ctx 1000000", "And of Italy?"])
        ids = state["ids"]
        want = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}], tokenize=True,
                                       add_generation_prompt=True, reasoning_effort="low", return_dict=False)
        self.assertEqual(ids[:len(want)], want)
        self.assertIn("the GPU budget is", done.stderr.decode())   # refused, and the conversation stays
        self.assertNotIn("New conversation", done.stdout.decode())
        self.assertEqual(sum(i == tok.convert_tokens_to_ids("<|message_user|>") for i in ids), 2)
        self.assertEqual(state["kv"], len(ids) - 1)
        print(tok.decode(ids)[-300:])


if __name__ == "__main__":
    unittest.main()
