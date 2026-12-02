"""show.py DIR...: per run, the prompt size, pf's own figures and the GPU time of the T = 1 passes."""
import re, statistics, sys
from pathlib import Path
for d in sys.argv[1:]:
    p = Path(d); log = (p / "process/stderr.log" if p.is_dir() else p).read_text()
    m = re.search(r"prompt (\d+) tokens ([0-9.]+) tok/s, answer (\d+) tokens ([0-9.]+) tok/s", log)
    g = sorted(float(x) for x in re.findall(r"timing: T 1, .*?GPU ([0-9.]+) ms", log))
    pre = sum(float(x) for x in re.findall(r"timing: T (?!1,)\d+, .*?GPU ([0-9.]+) ms", log))
    if not m or not g: print(Path(d).name, "FAILED", log[-300:]); continue
    print(f"{Path(d).name:10s} prompt {int(m[1]):6d} tok, prefill {float(m[2]):6.1f} tok/s (GPU {pre / 1000:6.1f} s), decode {float(m[4]):5.1f} tok/s, "
          f"GPU per token median {statistics.median(g):6.2f} ms (p10 {g[len(g) // 10]:.2f}, p90 {g[len(g) * 9 // 10]:.2f}, n {len(g)})")
