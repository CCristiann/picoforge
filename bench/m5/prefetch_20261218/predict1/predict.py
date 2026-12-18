"""How well layer l+1's router, applied to the streams of before block l, predicts layer l+1's experts."""
import sys, numpy as np
sys.path.insert(0, "/Users/cristiancirje/Desktop/Dev/picoforge/tools/oracle")
from m5_reference import Model, decode, rms
m = Model(sys.argv[1])
tokens = [int(x) for x in open(sys.argv[2]).read().strip().split(",")]
t, dims, _ = m.g.tensors["token_embd.weight"]; per = dims[0] // 32 * 34
h = np.stack([decode(t, m.g.bytes("token_embd.weight", i * per, per), dims[0]) for i in tokens])
streams = np.repeat(h[:, None, :], m.S, axis=1)
def topk(p, x):
    logits = x @ m.w(p + "router.weight").T
    probs = 1 / (1 + np.exp(-logits.astype(np.float64)))
    sel = (logits if m.bias_logits else probs) + m.w(p + "router.bias")
    return np.argsort(-sel, axis=-1, kind="stable")[:, :m.used]
moe = [b for b in range(len(m.specs)) if "E" in m.specs[b]]
before = {}
for b in range(len(m.specs)):
    before[b] = streams
    streams, top = m.block(b, streams)
    print("block", b, flush=True)
hits, tot = 0, 0
for i, b in enumerate(moe[:-1]):
    nb = moe[i + 1]; p = f"blk.{nb}."
    actual = topk(p, m.read(before[nb], p[:-1] + ".shortcut", p + "shortcut_norm.weight"))
    # predicted at block b's router: next router on the streams of before block b
    pred = topk(p, m.read(before[b], p[:-1] + ".shortcut", p + "shortcut_norm.weight"))
    for t_ in range(len(tokens)):
        hits += len(set(actual[t_]) & set(pred[t_])); tot += m.used
    print(f"layer {nb} predicted from block {b}: {hits/tot:.3f} cumulative", flush=True)
print("overall", hits / tot)
