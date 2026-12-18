"""pf-server with a Mistral 5 model: both APIs, tools, reasoning on and off, the prompt cache.

    tools/venv/bin/python tests/m5_server_check.py MODEL OUT_DIR

A real-model check (run it under tools/qwen4_gpu_lock.py and the guarded launcher): it starts
pf-server on a free port with a checkpoint directory in OUT_DIR, sends the requests below, restarts
the server once to read a checkpoint back, and prints one line per check. Exit 1 if any fails.
Standard library only.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                          "required": ["city"]}}}

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, model: str, out: Path, tag: str, context: int = 32768):
        self.port = free_port()
        self.log = open(out / f"server-{tag}.log", "w")
        root = Path(__file__).resolve().parents[1]
        self.p = subprocess.Popen([str(root / "pf-server"), "-m", model, "-c", str(context), "--port", str(self.port),
                                   "--cache-dir", str(out / "kvcache"), "--cache-min", "64"],
                                  stdout=self.log, stderr=subprocess.STDOUT, cwd=root)
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.p.poll() is not None:
                raise SystemExit(f"pf-server exited with {self.p.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).read()
                return
            except OSError:
                time.sleep(1)
        raise SystemExit("pf-server did not start")

    def post(self, path: str, body: dict, stream: bool = False):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            if not stream:
                return json.loads(r.read())
            events = []
            for line in r:
                line = line.decode().strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    events.append(json.loads(line[6:]))
            return events

    def stop(self) -> None:
        self.p.send_signal(signal.SIGINT)                 # it saves the live state as a checkpoint
        try:
            self.p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


def openai(sv: Server, messages, tools=None, max_tokens=600, thinking=None, stream=False):
    body = {"model": "nano", "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if tools:
        body["tools"] = tools
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return sv.post("/v1/chat/completions", body, stream)


def main() -> None:
    model, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    sv = Server(model, out, "1")
    try:
        # 1. reasoning on, one answer
        q1 = [{"role": "user", "content": "Quanto fa 17*23? Rispondi solo con il numero."}]
        r = openai(sv, q1)
        m = r["choices"][0]["message"]
        check("openai answer", "391" in (m.get("content") or ""), repr(m.get("content")))
        check("openai reasoning", bool(m.get("reasoning_content")), f"{len(m.get('reasoning_content') or '')} chars")
        # 2. the conversation goes on: the prompt reuses the live state (our reply recognized)
        q2 = q1 + [{"role": "assistant", "content": m["content"]}, {"role": "user", "content": "E 18*23?"}]
        r2 = openai(sv, q2)
        cached = (r2.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        check("continuation reuses the cache", cached > 0, f"cached {cached} of {r2['usage']['prompt_tokens']}")
        check("continuation answer", "414" in (r2["choices"][0]["message"].get("content") or ""),
              repr(r2["choices"][0]["message"].get("content")))
        # 3. reasoning off
        r3 = openai(sv, [{"role": "user", "content": "Rispondi solo con la parola: ciao"}], thinking=False, max_tokens=60)
        m3 = r3["choices"][0]["message"]
        check("thinking off: no reasoning", not m3.get("reasoning_content"), repr(m3.get("reasoning_content")))
        check("thinking off: answer", "ciao" in (m3.get("content") or "").lower(), repr(m3.get("content")))
        # 4. tools, streamed: a call, then its result and the final answer
        t1 = [{"role": "system", "content": "Usa gli strumenti quando servono."},
              {"role": "user", "content": "Che tempo fa a Roma adesso?"}]
        ev = openai(sv, t1, tools=[WEATHER], stream=True)
        calls, finish = {}, None
        for e in ev:
            for ch in e.get("choices", []):
                for tc in ch.get("delta", {}).get("tool_calls") or []:
                    c = calls.setdefault(tc["index"], {"name": "", "args": ""})
                    c["name"] += tc.get("function", {}).get("name") or ""
                    c["args"] += tc.get("function", {}).get("arguments") or ""
                finish = ch.get("finish_reason") or finish
        call = calls.get(0)
        args = json.loads(call["args"]) if call and call["args"] else {}
        check("tool call (stream)", bool(call) and call["name"] == "get_weather" and "roma" in str(args.get("city", "")).lower(),
              f"{call}, finish {finish}")
        check("tool finish reason", finish == "tool_calls", str(finish))
        if call:
            t2 = t1 + [{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "get_weather", "arguments": call["args"]}}]},
                       {"role": "tool", "tool_call_id": "call_1", "content": "{\"temperature\": 21, \"sky\": \"sereno\"}"}]
            r4 = openai(sv, t2, tools=[WEATHER])
            c4 = r4["choices"][0]["message"].get("content") or ""
            cached4 = (r4.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            check("tool result answer", "21" in c4, repr(c4[:200]))
            check("tool turn reuses the cache", cached4 > 0, f"cached {cached4} of {r4['usage']['prompt_tokens']}")
        # 5. Anthropic Messages with tools
        a = sv.post("/v1/messages", {"model": "nano", "max_tokens": 600, "temperature": 0,
                    "tools": [{"name": "get_weather", "description": "Current weather of a city.",
                               "input_schema": WEATHER["function"]["parameters"]}],
                    "messages": [{"role": "user", "content": "Che tempo fa a Milano?"}]})
        uses = [b for b in a.get("content", []) if b.get("type") == "tool_use"]
        check("anthropic tool_use", bool(uses) and uses[0]["name"] == "get_weather" and "milano" in json.dumps(uses[0]["input"]).lower(),
              json.dumps(uses)[:200] + f" stop {a.get('stop_reason')}")
        n = sv.post("/v1/messages/count_tokens", {"model": "nano", "messages": q1})
        check("count_tokens", n.get("input_tokens", 0) > 5, str(n))
    finally:
        sv.stop()
    # 6. after a restart, a new conversation with the same system prompt and tools starts from the
    # checkpoint of that block (saved by request 4: a client's copy of a reply never matches the
    # tokens we generated, so a whole conversation is only found again in the live state)
    sv = Server(model, out, "2")
    try:
        r5 = openai(sv, [t1[0], {"role": "user", "content": "Che tempo fa a Napoli adesso?"}], tools=[WEATHER])
        log = (out / "server-2.log").read_text()
        calls5 = r5["choices"][0]["message"].get("tool_calls") or []
        check("checkpoint after restart", "from a checkpoint" in log, "from a checkpoint" if "from a checkpoint" in log else "not used")
        check("tool call after restart", bool(calls5) and "napoli" in calls5[0]["function"]["arguments"].lower(), json.dumps(calls5)[:200])
    finally:
        sv.stop()
    failed = [n for n, ok, _ in results if not ok]
    print(f"{len(results) - len(failed)} of {len(results)} checks passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
