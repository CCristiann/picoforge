import numpy as np, collections, heapq, sys
raw = np.fromfile(sys.argv[1], np.int32)
seq, i = [], 0
while i < len(raw):
    layer, n = raw[i], raw[i + 1]; ids = raw[i + 2:i + 2 + n]; i += 2 + n
    seq.append([(int(layer), int(e)) for e in ids])
gates = len(seq); print("gates", gates, "tokens", gates // 28)
flat = [k for g in seq for k in g]
distinct = len(set(flat)); print("distinct experts used in the decode:", distinct)
def run(policy, slots, warm_gates=28 * 64):
    cache, misses, total = {}, 0, 0
    freq = collections.Counter(); t = 0
    order = collections.OrderedDict()
    # for OPT: next use positions
    if policy == "opt":
        nxt = collections.defaultdict(collections.deque)
        for gi, g in enumerate(seq):
            for k in g: nxt[k].append(gi)
    heap = []
    for gi, g in enumerate(seq):
        for k in g:
            t += 1; freq[k] += 1
            if policy == "opt": nxt[k].popleft()
            hit = k in cache
            if gi >= warm_gates: total += 1; misses += not hit
            if hit:
                if policy in ("lru", "hybrid"): order.move_to_end(k)
                cache[k] = t
                if policy == "opt": heapq.heappush(heap, (-(nxt[k][0] if nxt[k] else 10**9), k))
                continue
            if len(cache) >= slots:
                if policy == "lru": victim, _ = order.popitem(last=False)
                elif policy == "lfu": victim = min(cache, key=lambda x: (freq[x], cache[x]))
                elif policy == "hybrid":   # evict, among the 256 least recent, the least frequent
                    cand = list(order.keys())[:256]; victim = min(cand, key=lambda x: freq[x]); order.pop(victim)
                elif policy == "opt":
                    while True:
                        nu, victim = heapq.heappop(heap)
                        if victim in cache and -nu == (nxt[victim][0] if nxt[victim] else 10**9): break
                del cache[victim]
            cache[k] = t
            if policy in ("lru", "hybrid"): order[k] = True
            if policy == "opt": heapq.heappush(heap, (-(nxt[k][0] if nxt[k] else 10**9), k))
    return misses / total, misses / ((gates - warm_gates) / 28)
for slots in (int(sys.argv[2]),):
    for pol in ("lru", "hybrid", "lfu", "opt"):
        rate, per_tok = run(pol, slots)
        print(f"{pol:7s} slots {slots}: miss rate {rate*100:.2f}%  ({per_tok:.1f} misses per token)")
