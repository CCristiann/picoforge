"""Cost model of DSpark rounds from measured parts (GPU ms): which K, and whether stopping at an unsure draft pays.
Measured: one token (22.6, of which dense 10.9, experts 8.05), dense for T rows (probe), distinct experts (12.4 for 2 rows ...).
Assumed: experts scale with the distinct experts; the other 3.7 ms grow 10% (optimistic) or 50% (cautious) per extra row;
the drafter 4.7 ms + 0.5 per draft (optimistic) or 6.5 + 1.0 (cautious); 0.5 ms between rounds."""
import json, statistics as st
from pathlib import Path
DENSE = {1: 1.0, 2: 1.01, 3: 1.02, 4: 1.02, 5: 1.045, 6: 1.07, 7: 1.24, 8: 1.40}     # 5, 7: interpolated
UNION = {1: 8.0, 2: 12.4, 3: 15.8, 4: 18.7, 5: 21.2, 6: 23.4, 7: 25.4, 8: 27.2}
PLAIN = 22.6 + 0.4
def cost(k, good):
    T = k + 1
    verify = 10.9 * DENSE[T] + 8.05 * UNION[T] / 8 + 3.7 * (1 + (0.1 if good else 0.5) * (T - 1))
    return verify + (4.7 + 0.5 * k if good else 6.5 + 1.0 * k) + 0.5
for k in (1, 2, 3, 4, 5, 7): print(f"K {k}: round {cost(k, True):.1f} ms (optimistic) / {cost(k, False):.1f} (cautious); breaks even at {cost(k, True) / PLAIN:.2f} / {cost(k, False) / PLAIN:.2f} tokens per round")
R = json.loads((Path(__file__).parent / "acceptance.json").read_text())
def play(r, kmax, thr, good, lo=0, hi=None):
    """Speedup over plain decode of the generated positions lo..hi. A draft below thr and the drafts after it are not
    verified. A draft after the first rejected one has no recorded probability: it is assumed sure (more rows to verify)."""
    acc, probs = r["accepted"], r["probs"]
    hi = len(acc) if hi is None else min(hi, len(acc))
    p, ms, n = lo, 0.0, 0
    while p < hi:
        sure = next((j for j, q in enumerate(probs[p][:kmax]) if q < thr), kmax)
        ms += cost(sure, good) if sure else PLAIN + (4.7 + 0.5 if good else 6.5 + 1.0)      # drafted, nothing to verify
        step = min(min(acc[p], sure) + 1, hi - p)
        p, n = p + step, n + step
    return n * PLAIN / ms
grid = [(1, 0.0), (3, 0.0), (5, 0.0), (3, 0.7), (5, 0.7), (7, 0.7)]
def parts():
    for r in R:
        at, n = r["answer_at"], len(r["accepted"])
        cut = n if at is None else min(at, n)
        if cut >= 40: yield r["name"], "reasoning", r, 0, cut
        if n - cut >= 40: yield r["name"], "answer", r, cut, n
for good in (True, False):
    print(f"\n{'optimistic' if good else 'cautious'} speedup over plain decode (parts of at least 40 tokens)")
    print(f"{'':31s}{'tokens':>7s}{'accepted':>9s}" + "".join(f"{f'K{k}' + (f'>{t}' if t else ''):>8s}" for k, t in grid))
    rows = {}
    for name, part, r, lo, hi in parts():
        v = [play(r, k, t, good, lo, hi) for k, t in grid]
        rows.setdefault(part, []).append(v)
        print(f"{name:20s} {part:10s}{hi - lo:7d}{sum(r['accepted'][lo:hi]) / (hi - lo):9.2f}" + "".join(f"{x:8.2f}" for x in v))
    for part, vs in rows.items():
        print(f"{'geometric mean, ' + part:31s}{'':16s}" + "".join(f"{st.geometric_mean(c):8.2f}" for c in zip(*vs)))
