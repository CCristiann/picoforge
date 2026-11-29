"""bench_prefill.py — Inkling 2 prefill and decode speed through pf, docs/BENCHMARKS.md protocol.

  python -I tools/ink2/bench_prefill.py OUT_DIR [--warmup 3] [--repeat 20] [--short] [--cooldown S]

Each run is one `pf -m inkling -p PROMPT -n 32 --effort 0 --seed 1` under the GPU lock: the prompt is
the first 9000 bytes of src/qwen4_bpe.c after a one-line instruction (3668 tokens), so it is fixed
by the repository. pf prints the prefill and decode tok/s of the run; the CSV keeps every run, the
summary the median and p10/p90 of the measured ones. --short: a one-line prompt and 256 new tokens
(decode speed at a short context). --cooldown S sleeps S seconds between runs: back-to-back runs
throttle the GPU after ~12 (2026-11-29: short-context decode 30.4 -> ~22 tok/s from run 13 on).
"""
import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def run(prompt, new):
    cmd = [sys.executable, "-B", str(ROOT / "tools/qwen4_gpu_lock.py"), "--timeout", "120", "--", str(ROOT / "pf"),
           "-m", "inkling", "-p", prompt, "-n", str(new), "--effort", "0", "--no-think", "--seed", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stderr
    m = re.search(r"prompt (\d+) tokens ([0-9.]+) tok/s, answer (\d+) tokens ([0-9.]+) tok/s", out)
    if not m:
        raise RuntimeError(out[-2000:])
    return int(m[1]), float(m[2]), int(m[3]), float(m[4])


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--cooldown", type=float, default=0.0)
    a = ap.parse_args()
    prompt = "Summarize this C file in two sentences:\n" + (ROOT / "src/qwen4_bpe.c").read_bytes()[:9000].decode("utf-8", "replace")
    new = 32
    if a.short:
        prompt, new = "Write a long story about a lighthouse keeper.", 256
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.warmup + a.repeat):
        tokens, pre, made, dec = run(prompt, new)
        rows.append({"run": i, "warmup": i < a.warmup, "prompt_tokens": tokens, "prefill_tok_s": pre,
                     "answer_tokens": made, "decode_tok_s": dec, "time": time.strftime("%H:%M:%S")})
        print(rows[-1], flush=True)
        if a.cooldown:
            time.sleep(a.cooldown)
    with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    measured = [r for r in rows if not r["warmup"]]
    for key in ("prefill_tok_s", "decode_tok_s"):
        xs = [r[key] for r in measured]
        print(f"{key}: median {statistics.median(xs):.1f}, p10 {pct(xs, 10):.1f}, p90 {pct(xs, 90):.1f} ({len(xs)} runs)")


if __name__ == "__main__":
    main()
