"""dspark_transcripts.py — generations of Inkling 2 Mini for dspark_accept.py.

  python -I tools/ink2/dspark_transcripts.py OUT.json [--new 224] [--only NAME[,NAME]]

Six prompts of different kinds, each answered greedily and at temperature 1 (the chat's default,
seed 1), through `pf --token-ids`: real weights, one run at a time under the GPU lock, so on AC
power. Drafters are judged by kind: they can help on code and repeated text and not in chat. The model reasons first, even at effort 0: use enough
tokens for the answer to appear (dspark_accept.py splits the two).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
CODE = (ROOT / "src/loop_schedule.c").read_text()
PROMPTS = {                                # name: (prompt, reasoning effort)
    "chat_it": ("Come posso organizzare meglio lo studio per un esame universitario difficile?", "0.9"),
    "chat_en": ("What should I look for when I buy a used bicycle?", "0.9"),
    "reasoning": ("A train leaves at 9:40 and arrives at 13:05 with two stops of 7 minutes. How long does it move, and at what "
                  "average speed if the trip is 310 km? Explain each step.", "0.9"),
    "code_new": ("Write a C function that reads a whole text file into a malloc'd buffer, with error handling, and a short main "
                 "that uses it.", "0"),
    "code_edit": ("Rename the variable `step` to `visit` everywhere in this C file and return the whole file, with no comments of "
                  "yours:\n\n" + CODE, "0"),
    "rewrite": ("Correct the spelling and return the whole text, changing nothing else:\n\nThe libary opens evry morning at nine. "
                "Studnets can borow up to five books for thre weeks, and they can renew them once online. The reading room on "
                "the second floor is quiet, so please do not use your phone there. On Saturdays the libary closes at one, and "
                "on Sundays it stays closed. If you loose a book, you have to pay for a new copy.", "0"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--new", type=int, default=224)
    ap.add_argument("--only", help="prompt names, separated by commas")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (prompt, effort) in PROMPTS.items():
        if a.only and name not in a.only.split(","):
            continue
        for mode, flags in (("greedy", ["--temp", "0"]), ("sampled", ["--temp", "1", "--seed", "1"])):
            with tempfile.TemporaryDirectory() as d:
                ids = Path(d) / "ids.json"
                cmd = [sys.executable, "-B", str(ROOT / "tools/qwen4_gpu_lock.py"), "--timeout", "120", "--", str(ROOT / "pf"),
                       "-m", "inkling", "-p", prompt, "-n", str(a.new), "--effort", effort, "--token-ids", str(ids), *flags]
                r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
                m = re.search(r"prompt (\d+) tokens", r.stderr)
                if r.returncode or not m:
                    raise RuntimeError(f"{name} {mode}: exit code {r.returncode}\n{r.stderr[-1500:]}")
                out.append({"name": f"{name}/{mode}", "prompt": int(m[1]), "ids": json.loads(ids.read_text())["ids"]})
            print(f"{out[-1]['name']}: prompt {out[-1]['prompt']}, generated {len(out[-1]['ids']) - out[-1]['prompt']}", flush=True)
            a.out.write_text(json.dumps(out))
            time.sleep(5)                   # the GPU memory of the run before is released


if __name__ == "__main__":
    main()
