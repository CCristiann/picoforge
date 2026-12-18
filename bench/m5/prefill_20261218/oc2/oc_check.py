"""Scratch (not committed): opencode run against pf-server with Mistral 5, isolated config and data."""
import json, os, socket, subprocess, sys, time, urllib.request, signal
from pathlib import Path
root = Path(__file__).resolve().parents[2]; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
cfg = {"$schema": "https://opencode.ai/config.json", "permission": {"edit": "allow", "bash": "allow", "webfetch": "deny"},
       "provider": {"picoforge": {"npm": "@ai-sdk/openai-compatible", "name": "picoforge",
         "options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
         "models": {"Mistral-5-Nano": {"name": "Picoforge Mistral 5 Nano", "tool_call": True, "reasoning": True,
           "interleaved": {"field": "reasoning_content"}, "limit": {"context": 65536, "output": 16384}}}}},
       "model": "picoforge/Mistral-5-Nano", "small_model": "picoforge/Mistral-5-Nano"}
(root / "build/m5/oc/config/opencode/opencode.json").write_text(json.dumps(cfg, indent=1))
log = open(out / "server.log", "w")
srv = subprocess.Popen([str(root / "pf-server"), "-m", "nano", "-c", "65536", "--port", str(port), "--cache-dir", str(out / "kv")],
                       stdout=log, stderr=subprocess.STDOUT, cwd=root)
for _ in range(300):
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
    except OSError: time.sleep(1)
env = dict(os.environ, XDG_CONFIG_HOME=str(root / "build/m5/oc/config"), XDG_DATA_HOME=str(root / "build/m5/oc/data"),
           OPENCODE_DISABLE_AUTOUPDATE="1")
t0 = time.time()
try:
    r = subprocess.run(["opencode", "run", "-m", "picoforge/Mistral-5-Nano",
                        "Leggi nums.txt, scrivi in sum.txt solo la somma dei numeri, poi dimmi la somma."],
                       cwd=root / "build/m5/oc_ws", env=env, capture_output=True, text=True, timeout=480)
    (out / "opencode.out").write_text(r.stdout + "\n--- stderr\n" + r.stderr)
    print("opencode exit", r.returncode, f"{time.time()-t0:.0f} s")
except subprocess.TimeoutExpired as e:
    (out / "opencode.out").write_text(str(e.stdout) + "\n--- stderr\n" + str(e.stderr)); print("opencode timeout")
srv.send_signal(signal.SIGINT); srv.wait(timeout=120); log.close()
s = (root / "build/m5/oc_ws/sum.txt")
print("sum.txt:", repr(s.read_text()) if s.exists() else None)
