"""compare_bits.py — bits per byte of two models on the same text (a quality number that does not
depend on the tokenizer).

A model gives every next token a probability; -log2 of it is the bits the model needs to encode
that token. Summed over a text and divided by the text's bytes, it is the bits per byte: lower is
better, and two models with different tokenizers are measured in the same unit, which perplexity
per token is not.

The text is the R7 corpus of Qwen4-35B-A3B (8 windows of 512 Qwen tokens: picoforge files newer than
both models). Each model scores every token of a window but its first one, which has no context.

  texts OUT          the windows as text, and Qwen4's side from the engine's teacher-forced logits
                     (build/qwen4-35b/quality/windows, bench/qwen4-35b/quality_20261205)
  inkling OUT NAME   one window through the FP32 Python reference of Inkling 2 (CPU; run it under
                     the GPU lock and the guarded launcher, it maps the real checkpoint)
  report OUT         bits per byte per stream and in all -> OUT/bits.json
"""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
QUALITY = ROOT / 'build/qwen4-35b/quality'
QWEN_TOK = ROOT / 'models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json'
INK_TOK, INK_GGUF = ROOT / 'models/Inkling-2-Mini/tokenizer.json', ROOT / 'models/Inkling-2-Mini/Inkling-2-Mini.gguf'
NAMES = [f'{s}-{k}' for s in ('prose', 'code') for k in range(4)]


def texts(out):
    import numpy as np
    from tokenizers import Tokenizer
    tok, corpus = Tokenizer.from_file(str(QWEN_TOK)), json.loads((QUALITY / 'corpus.json').read_text())
    (out / 'texts').mkdir(parents=True, exist_ok=True)
    rows = {}
    for name in NAMES:
        stream, k = name.split('-')
        ids = corpus['streams'][stream]['windows'][int(k)]['ids']
        text = tok.decode(ids, skip_special_tokens=False)
        (out / 'texts' / f'{name}.txt').write_text(text)
        nll = np.load(QUALITY / 'windows' / f'{name}.npz')['nll2'].astype(np.float64)   # the engine's file (Q4)
        assert len(nll) == len(ids) - 1
        rows[name] = dict(tokens=len(nll), nats=float(nll.sum()),
                          bytes=len(tok.decode(ids[1:], skip_special_tokens=False).encode()))
    (out / 'qwen4.json').write_text(json.dumps(dict(corpus_sha256=corpus['sha256'], windows=rows), indent=1) + '\n')


def inkling(out, name):
    import torch
    from tokenizers import Tokenizer
    sys.path.insert(0, str(ROOT / 'tools/ink2'))
    import reference
    torch.set_grad_enabled(False)
    tok, text = Tokenizer.from_file(str(INK_TOK)), (out / 'texts' / f'{name}.txt').read_text()
    ids = tok.encode(text, add_special_tokens=False).ids
    logits = reference.forward(reference.Weights(INK_GGUF), ids).double()
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    nll = -logp[:-1].gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
    (out / 'inkling').mkdir(exist_ok=True)
    (out / 'inkling' / f'{name}.json').write_text(json.dumps(dict(
        tokens=len(nll), nats=float(nll.sum()), bytes=len(text.encode()) - len(tok.decode(ids[:1]).encode()))) + '\n')


def report(out):
    models = {'qwen4': json.loads((out / 'qwen4.json').read_text())['windows'],
              'inkling': {n: json.loads((out / 'inkling' / f'{n}.json').read_text()) for n in NAMES}}
    result = {}
    for model, rows in models.items():
        def bits(names):
            nats, size, tokens = (sum(rows[n][k] for n in names) for k in ('nats', 'bytes', 'tokens'))
            return dict(bits_per_byte=nats / math.log(2) / size, bytes=size, tokens=tokens,
                        perplexity_per_token=math.exp(nats / tokens), bytes_per_token=size / tokens)
        result[model] = dict(all=bits(NAMES), prose=bits(NAMES[:4]), code=bits(NAMES[4:]),
                             windows={n: bits([n])['bits_per_byte'] for n in NAMES})
        print(model, {k: round(result[model][k]['bits_per_byte'], 4) for k in ('all', 'prose', 'code')},
              {k: round(result[model][k]['perplexity_per_token'], 2) for k in ('all', 'prose', 'code')})
    (out / 'bits.json').write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    what, out = sys.argv[1], Path(sys.argv[2]).resolve()
    {'texts': texts, 'report': report}[what](out) if what != 'inkling' else inkling(out, sys.argv[3])
