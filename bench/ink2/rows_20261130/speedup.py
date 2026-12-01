"""What DSpark would give with the measured cost of ink2_gpu_rows (cost.csv) and the acceptance of ../dspark_20261130.

Two cases: "built" verifies with the path as it is. "shared" was a projection, where each distinct expert is read once and the
experts cost in proportion to the distinct ones. It was WRONG: measured, sharing gives 0 to 4% (../share_20261130). The drafter is still a guess, the same
two as in ../dspark_20261130: 4.7 ms + 0.5 per draft, or 6.5 + 1.0. Wall times; a plain token is the measured group of 1."""
import csv, json, statistics as st
from pathlib import Path
HERE = Path(__file__).parent
WALL = {int(r["tokens"]): float(r["wall_ms_mean"]) for r in csv.DictReader((HERE / "cost.csv").open())}
UNION = {1: 8.0, 2: 12.4, 3: 15.8, 4: 18.7, 5: 21.2, 6: 23.4, 7: 25.4, 8: 27.2}
EXPERTS = 8.05                                    # ms of one token's experts (GPU, skip-a-kernel profile of l6_stages)
PLAIN = WALL[1]
def verify(T, shared): return WALL[T] - EXPERTS * (T - UNION[T] / 8) if shared else WALL[T]
def drafter(k, good): return 4.7 + 0.5 * k if good else 6.5 + 1.0 * k
print("verify T tokens, ms (and in plain tokens):")
for T in range(2, 9): print(f"  T {T}: built {verify(T, False):5.1f} ({verify(T, False) / PLAIN:.2f})   shared {verify(T, True):5.1f} ({verify(T, True) / PLAIN:.2f})")
R = json.loads((HERE.parent / "dspark_20261130/acceptance.json").read_text())
def play(r, kmax, thr, shared, good, lo, hi):
    """As play() of ../dspark_20261130/cost_model.py; a round with nothing to verify is a plain token and the drafter."""
    acc, probs, p, ms = r["accepted"], r["probs"], lo, 0.0
    while p < hi:
        sure = next((j for j, q in enumerate(probs[p][:kmax]) if q < thr), kmax)
        ms += (verify(sure + 1, shared) + drafter(sure, good)) if sure else PLAIN + drafter(1, good)
        p += min(min(acc[p], sure) + 1, hi - p)
    return (hi - lo) * PLAIN / ms
def part_of(r):
    at, n = r["answer_at"], len(r["accepted"])
    cut = n if at is None else min(at, n)
    return [(name, lo, hi) for name, lo, hi in (("reasoning", 0, cut), ("answer", cut, n)) if hi - lo >= 40]
KIND = lambda name: name.split("/")[0]  # noqa: E731
CONFIGS = [(3, 0.0), (3, 0.7), (5, 0.7), (7, 0.7)]
for shared in (False, True):
    print(f"\n{'shared experts (projection, measured wrong: see ../share_20261130)' if shared else 'as built'}: speedup over plain decode, optimistic / cautious drafter")
    print(f"{'':34s}" + "".join(f"{f'K{k}' + (f'>{t}' if t else ''):>13s}" for k, t in CONFIGS))
    groups = {}
    for r in R:
        for part, lo, hi in part_of(r):
            vals = [(play(r, k, t, shared, True, lo, hi), play(r, k, t, shared, False, lo, hi)) for k, t in CONFIGS]
            groups.setdefault((KIND(r["name"]), part), []).append(vals)
    for (kind, part), rows in sorted(groups.items()):
        cells = [(st.geometric_mean(v[i][0] for v in rows), st.geometric_mean(v[i][1] for v in rows)) for i in range(len(CONFIGS))]
        print(f"{kind + ', ' + part:34s}" + "".join(f"{a:6.2f} /{b:5.2f}" for a, b in cells))
