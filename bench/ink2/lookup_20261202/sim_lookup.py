"""sim_lookup.py: would drafts copied from the context pay? An offline replay, no GPU.

A pass that starts at generated token i knows ids[:i]. Its row 0 gives the true token i; rows 1..k
carry k drafts, guesses for tokens i, i+1, ... The first a correct ones are kept, so the pass yields
a + 1 tokens and costs ROWS[k + 1] ms. The saved generations are what the model emits, and the
verification keeps the tokens the same, so the accepted counts here are exact; only the times are a
model (pass costs measured on 2026-12-01, bench/ink2/dspark_metal_20261130).

Lookup draft: the longest suffix of the context (N_MAX..n_min tokens) that occurred before, most
recent occurrence; the draft is what followed it there.

  sim_lookup.py DIR      DIR has tNN/aNN.json and longN/alongN.json (transcript / DSpark acceptance)
"""
import glob, json, os, sys

PLAIN = 24.4                                                     # ms, one token
ROWS = {1: 24.4, 2: 33.0, 3: 41.2, 4: 49.6, 5: 58.0, 6: 66.0, 7: 75.5, 8: 85.0}
CTX = 0.9                                                        # DSpark's context update per pass
N_MAX, K_MAX, ENTER = 12, 7, 8                                  # ENTER: suffix needed to start copying


def draft_cost(k): return 6.1 + 0.7 * k                          # the DSpark drafter


class Lookup:
    """n-gram -> where its latest occurrence ended, for every n up to N_MAX, grown with the context."""
    def __init__(s, ids): s.ids, s.maps, s.end = ids, [dict() for _ in range(N_MAX + 1)], 0

    def draft(s, c, n_min):
        """Up to K_MAX tokens that followed the longest earlier match of ids[..c]; (tokens, n)."""
        while s.end < c:                                         # n-grams that end before c
            e = s.end
            for n in range(1, min(N_MAX, e) + 1): s.maps[n][tuple(s.ids[e - n:e])] = e
            s.end += 1
        for n in range(min(N_MAX, c), n_min - 1, -1):
            e = s.maps[n].get(tuple(s.ids[c - n:c]))
            if e is not None: return s.ids[e:min(e + K_MAX, c)], n
        return [], 0


class Auto:
    """DSpark's depth policy, as notes' sim.py had it for ink2_spec.c: depth from running acceptance."""
    def __init__(s): s.alpha, s.idle = [0.8] * 7, 0

    def ask(s):
        best, rate, tok, ch = 0, 1 / ROWS[1], 1.0, 1.0
        for k in range(1, 8):
            ch *= s.alpha[k - 1]; tok += ch
            if tok / (ROWS[k + 1] + draft_cost(k)) > rate: best, rate = k, tok / (ROWS[k + 1] + draft_cost(k))
        if best: s.idle = 0; return best
        s.idle += 1
        if s.idle < 32: return 0
        s.idle = 0
        return 3

    def step(s, acc, probs, left):
        """One DSpark pass: (tokens yielded, ms)."""
        k = min(s.ask(), left - 1, 7)
        if k <= 0: return 1, PLAIN + CTX
        p, c = probs[:k], draft_cost(k)
        v, rate, tok, ch = 0, 1 / ROWS[1], 1.0, 1.0              # rows worth verifying, from the drafter's own odds
        for j in range(len(p)):
            ch *= p[j]; tok += ch
            if tok / (ROWS[j + 2] + c) > rate: v, rate = j + 1, tok / (ROWS[j + 2] + c)
        if v < k and v < len(p): s.alpha[v] += (p[v] - s.alpha[v]) / 16
        a = min(v, acc)
        for j in range(v):
            s.alpha[j] += ((1 if j < a else 0) - s.alpha[j]) / 16
            if j >= a: break
        return a + 1, c + (ROWS[v + 1] if v else PLAIN) + CTX


def replay(ids, p, lo, hi, acc, probs, mode, n_min=3, dspark=False):
    """Tokens lo..hi of the generation (ids[p + lo .. p + hi]): (tok/s, counts, ms).
    mode: none | fixed3 | fixed7 | adapt | gated (adapt, but a copy starts only after ENTER matching
    tokens and goes on while its drafts are all kept) | oracle (drafts exactly the tokens that are right)."""
    look, auto, t, i = Lookup(ids), Auto(), 0.0, lo
    cap, run, st = 2, False, {"passes": 0, "drafted": 0, "kept": 0, "tokens": 0}
    while i < hi:
        c, left = p + i, hi - i
        d, n = look.draft(c, n_min) if mode != "none" else ([], 0)
        d = d[:max(0, left - 1)]
        good = 0
        while good < len(d) and d[good] == ids[c + good]: good += 1
        k = {"fixed3": 3, "fixed7": 7, "adapt": cap, "gated": cap if run or n >= ENTER else 0, "oracle": good}.get(mode, 0)
        k = min(k, len(d))
        if k:
            a = min(good, k)
            t += ROWS[k + 1] + (CTX if dspark else 0)
            st["passes"] += 1; st["drafted"] += k; st["kept"] += a; st["tokens"] += a + 1
            if mode in ("adapt", "gated"): cap, run = (min(K_MAX, cap * 2), True) if a == k else (2, False)
            i += a + 1
        elif dspark:
            y, ms = auto.step(acc[i], probs[i], left); t += ms; i += y
        else:
            t += PLAIN; i += 1
    return (hi - lo) / t * 1000, st, t


def main(d):
    runs = []
    for tf in sorted(glob.glob(os.path.join(d, "t??.json")) + glob.glob(os.path.join(d, "long?.json"))):
        b = os.path.basename(tf)
        tr, ac = json.load(open(tf))[0], json.load(open(os.path.join(d, "a" + (b[1:] if b[0] == "t" else b))))[0]
        n = len(tr["ids"]) - tr["prompt"]
        assert tr["name"] == ac["name"] and len(ac["accepted"]) >= n - 1, (b, n, len(ac["accepted"]))
        cut = ac.get("answer_at")
        parts = [("", 0, n)] if cut is None else [(" think", 0, cut), (" answer", cut, n), (" whole", 0, n)]
        for tag, lo, hi in parts: runs.append((tr["name"] + tag, tr, lo, hi, ac["accepted"] + [0], ac["probs"] + [[]]))
    print("tok/s. plain = no drafts; dspark = DSpark auto; the others add copied drafts (n >= 3 unless gated)\n")
    print(f"{'text':26s} {'tok':>4s} {'plain':>6s} {'dspark':>6s} | no dspark: {'fix7':>5s} {'adapt':>5s} {'gated':>5s} {'oracle':>6s}"
          f" | dspark +: {'adapt':>5s} {'gated':>5s}  vs dspark | gated: passes kept/drafted share")
    for name, tr, lo, hi, acc, probs in runs:
        r = lambda mode, ds=False: replay(tr["ids"], tr["prompt"], lo, hi, acc, probs, mode, 3, ds)
        ds, (g, st, _) = r("none", True)[0], r("gated", True)
        print(f"{name:26s} {hi - lo:4d} {r('none')[0]:6.1f} {ds:6.1f} |            {r('fixed7')[0]:5.1f} {r('adapt')[0]:5.1f} {r('gated')[0]:5.1f}"
              f" {r('oracle')[0]:6.1f} |           {r('adapt', True)[0]:5.1f} {g:5.1f}  {g / ds:8.2f}x |"
              f"        {st['passes']:4d} {st['kept']:4d}/{st['drafted']:<4d} {st['tokens'] / (hi - lo):5.0%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
