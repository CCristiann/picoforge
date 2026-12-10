"""hc_q8_qwen38.py: what the hyper-connection matrices in Q8_0 cost Qwen3.8 Flash Next Q2, measured on
the engine itself.

  hc_q8_qwen38.py OUT_DIR

The BF16 original of Qwen3.8 does not fit in 64 GiB, and its FP32 oracle would take hours of CPU. The
reference is therefore the Q4 file's teacher-forced logits kept in build/quant/q4-ref (8 windows of
2048 tokens of the R7 corpus, as bench/qwen38/r7_20261110, made with the Q4 file since deleted). For
each window the Q2 file runs twice with the same tokens, `PICOFORGE_HC_Q8=0` (F16, today's default)
and `=1` (Q8_0), and both are reduced against Q4 with the R7 tool (tools/eval/qwen4_r7_quality.py):
the difference between the two reports is what Q8_0 costs. Every run goes through the guarded
launcher; run this under tools/qwen4_gpu_lock.py. Raw logits (2 GB each) are deleted once reduced.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "build/quant/q4-ref"
LAUNCH = ROOT / "build/r4-checks/launch-cmd.py"
R7 = ROOT / "tools/eval/qwen4_r7_quality.py"
WINDOWS = [f"{s}-{w}" for s in ("prose", "code") for w in range(4)]


def reference_args(name):
    """The tokens and teacher-forced length of the Q4 reference run of one window."""
    cmd = json.loads((REF / name / "process/process.json").read_text())["command"]
    i = cmd.index("--tokens")
    return cmd[i + 1], cmd[cmd.index("--teacher-forced") + 1], cmd[cmd.index("--context") + 1]


def corpus(out):
    """A corpus file in the R7 tool's layout, from the reference runs' own tokens."""
    streams = {}
    for name in WINDOWS:
        stream, w = name.split("-")
        ids = [int(t) for t in reference_args(name)[0].split(",")]
        streams.setdefault(stream, {"windows": [None] * 4})["windows"][int(w)] = {"ids": ids}
    path = out / "corpus.json"
    text = json.dumps(streams, sort_keys=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    path.write_text(json.dumps({"streams": streams, "commit": commit,     # the fields the R7 report records
                                "sha256": hashlib.sha256(text.encode()).hexdigest()}))
    return path


def main(out_dir):
    out = Path(out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    corpus_path = corpus(out)
    py = sys.executable
    for name in WINDOWS:
        tokens, forced, context = reference_args(name)
        stream, w = name.split("-")
        for mode in ("f16", "q8"):
            npz = out / mode / "windows" / f"{name}.npz"
            if npz.exists(): continue
            npz.parent.mkdir(parents=True, exist_ok=True)
            run = out / "runs" / f"{name}-{mode}"
            subprocess.run(["rm", "-rf", str(run)], check=True); run.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([py, "-B", str(LAUNCH), str(run), f"PICOFORGE_HC_Q8={'1' if mode == 'q8' else '0'}",
                            "--", "-m", "q2", "--tokens", tokens, "--teacher-forced", forced, "--context", context,
                            "--logits", "{d}/logits.f32", "--runs-jsonl", "{d}/runs.jsonl"], check=True,
                           pass_fds=(int(os.environ["PICOFORGE_GPU_LOCK_FD"]),))   # the launcher checks the lock
            subprocess.run([py, "-B", str(R7), "reduce", str(corpus_path), stream, w,
                            str(REF / name / "logits.f32"), str(run / "logits.f32"), str(npz)], check=True)
            (run / "logits.f32").unlink()
            print(name, mode, "done", flush=True)
    for mode in ("f16", "q8"):
        subprocess.run([py, "-B", str(R7), "report", str(corpus_path), str(out / mode / "windows"),
                        str(out / mode / "report.json")], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
