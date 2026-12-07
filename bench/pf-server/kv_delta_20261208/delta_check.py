"""pf-server on a model: a long system prompt, a question, an unrelated request, the question
again. Prints the log's cache lines, each entry's block flags, and whether the tokens repeat."""
import json, os, socket, struct, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
gguf, ctx, cache_min, sys_words, user_words = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
extra = sys.argv[6:]
d = Path(tempfile.mkdtemp(prefix='pf-delta-')); cache = d/'kv'
with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
log = open(d/'log', 'w+')
proc = subprocess.Popen(['./pf-server', '-m', gguf, '-c', ctx, '--port', str(port), '--token-ids', str(d/'ids.json'),
                         '--cache-dir', str(cache), '--cache-min', cache_min, *extra], stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(3000):
        log.seek(0)
        if 'serving ' in log.read(): break
        assert proc.poll() is None, 'server died'
        time.sleep(0.1)
    def post(body):
        t = time.time()
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=900) as r: out = json.loads(r.read())
        return out, time.time()-t
    g = {'max_tokens': 24, 'temperature': 0}
    a = {**g, 'messages': [{'role': 'system', 'content': ' '.join(f'rule {i}: keep answer {i % 7} short.' for i in range(sys_words))},
                           {'role': 'user', 'content': ' '.join(f'item {i} is {i * 37 % 101}.' for i in range(user_words)) + ' Sum the first two.'}]}
    other = {**g, 'messages': [{'role': 'user', 'content': 'say hi'}]}
    r1, t1 = post(a); ids1 = json.loads((d/'ids.json').read_text())['ids']
    post(other)
    r3, t3 = post(a); ids3 = json.loads((d/'ids.json').read_text())['ids']
    print('prompt tokens', r1['usage']['prompt_tokens'], 'first %.1fs' % t1, 'again %.1fs' % t3,
          'cached', r3['usage']['prompt_tokens_details']['cached_tokens'], 'SAME TOKENS' if ids1 == ids3 else 'TOKENS DIFFER')
finally:
    proc.terminate(); proc.wait(120)
log.seek(0)
print(''.join(l for l in log if 'kv cache' in l or 'cache miss' in l or ' tokens, ' in l))
B = 65536
for p in sorted(cache.glob('*.pfc'), key=lambda f: int(f.stem.rsplit('-', 1)[1])):
    with open(p, 'rb') as f:
        magic, cap, mtp, n, mid, last, parent = struct.unpack('<8sIIQQQQ', f.read(48)); f.seek(4*n, 1)
        h = struct.unpack('<8sIIII', f.read(64)[:24]); lens = struct.unpack('<%dQ' % h[2], f.read(8*h[2])); c = [0, 0, 0]
        for L in lens:
            for at in range(0, L, B):
                fl = f.read(1)[0]; c[fl] += 1
                if fl == 1: f.seek(min(B, L-at), 1)
    print(f'{n} tokens parent {parent} v{h[1]}: {p.stat().st_size/2**20:.1f} MiB, blocks zero {c[0]} stored {c[1]} shared {c[2]}')
import shutil; shutil.rmtree(d)
