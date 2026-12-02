"""One guarded pf run on Inkling: decode N_NEW tokens after a prompt of about TOKENS tokens.
usage: run.py OUT TOKENS [VAR=VALUE ...] [-- PF_ARGS ...]   (TOKENS 0 = the short prompt; {d} = OUT)
The run.py of ../long_decode_20261202, with extra pf arguments (here --token-ids {d}/ids.json)."""
import subprocess, sys
from pathlib import Path
ROOT = Path("/Users/cristiancirje/Desktop/Dev/picoforge")
rest = sys.argv[3:]
extra = rest[rest.index("--") + 1:] if "--" in rest else []
env = rest[:rest.index("--")] if "--" in rest else rest
out, tokens = Path(sys.argv[1]), int(sys.argv[2])
src = (ROOT / "src/qwen4_bpe.c").read_bytes().decode("utf-8", "replace")
if tokens:
    need = int(tokens * 9000 / 3668)                       # 9000 bytes of this file are 3668 tokens
    prompt = "Summarize this C file in two sentences:\n" + (src * (need // len(src) + 1))[:need]
    ctx = str(tokens + tokens // 8 + 2048)
else:
    prompt, ctx = "Write a long story about a lighthouse keeper.", "8192"
cmd = [str(ROOT / "tools/venv/bin/python"), "-B", str(ROOT / "tools/qwen4_gpu_lock.py"), "--", str(ROOT / "tools/venv/bin/python"), "-B", str(ROOT / "build/r5-checks/launch-any.py"),
       str(out), str(ROOT), "PICOFORGE_INK2_TIMING=1", *env, "--",
       str(ROOT / "pf"), "-m", "ink", "-p", prompt, "-n", "64", "--effort", "0", "--no-think", "--seed", "1", "-c", ctx, *extra]
sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)
