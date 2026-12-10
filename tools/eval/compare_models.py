"""compare_models.py — two models on the same prompts through pf, docs/BENCHMARKS.md protocol.

  python -B tools/qwen4_gpu_lock.py -- caffeinate -i -s -d \\
      python -B tools/eval/compare_models.py run OUT [--models A,B] [--budget S] [--cooldown S]
  python -B tools/eval/compare_models.py report OUT

`run` appends one row per process to OUT/runs.csv and can be called again until every cell has its
3 warm-up and 20 measured runs (--budget stops it before a foreground limit). One process per run,
through the guarded Launcher; the models alternate, and the one that goes first changes every
round, so all see the same thermal state. --models picks them (one model alone is allowed).
OUT/models.txt keeps the choice, so `report` and later `run` calls use it. Greedy decoding (--temp 0), 16384 tokens of context.

  plain: no drafts (Qwen --no-mtp, Inkling --draft 0)
  draft: the model's own draft head (Qwen MTP, Inkling DSpark): it must emit the same text

The prompts are frozen in OUT/prompts the first time. Inkling writes its reasoning before the
answer even at effort 0, so its reasoning is printed and counted as generated text.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

WARMUP, REPEAT, CONTEXT = 3, 20, 16384
MODELS = {
    'qwen4': dict(m='qwen4-35b-a3b-q4', plain=['--no-think', '--no-mtp'], draft=['--no-think', '--mtp']),
    'q2': dict(m='q2', plain=['--no-think', '--no-mtp'], draft=['--no-think', '--mtp']),   # Qwen3.8 Flash Next Q2
    'inkling': dict(m='ink', plain=['--effort', '0', '--think', '--draft', '0'],
                    draft=['--effort', '0', '--think', '--draft', 'auto']),
}
WORKLOADS = {   # name: (new tokens, modes)
    'prose': (256, ('plain', 'draft')),
    'code': (256, ('plain', 'draft')),
    'long': (128, ('plain',)),
}
COLUMNS = ('time', 'round', 'warmup', 'workload', 'mode', 'model', 'prompt_bytes', 'prompt_tokens', 'prefill_s',
           'generated_tokens', 'decode_tokens', 'decode_s', 'load_s', 'answer_chars', 'answer_sha', 'process_s',
           'peak_footprint_bytes', 'swap_delta_bytes', 'thermal_warning', 'prefill_prepare_s')


def prompts(out):
    """The three prompts, written once: later edits of the repository do not change the benchmark."""
    d = out / 'prompts'
    if not d.exists():
        d.mkdir(parents=True)
        (d / 'prose.txt').write_text('Write a long story about a lighthouse keeper.')
        (d / 'code.txt').write_text('Write a C function that parses a decimal IPv4 address such as "192.168.1.20" into a '
                                    'uint32_t and rejects malformed input, then a main() with test cases.')
        (d / 'long.txt').write_bytes(b'Summarize the following project history and C source file in five bullet points.\n\n'
                                     + (ROOT / 'docs/history.md').read_bytes() + b'\n\n'
                                     + (ROOT / 'src/qwen4_bpe.c').read_bytes()[:13000])
    return {w: (d / f'{w}.txt').read_text() for w in WORKLOADS}


def chosen(out, arg=None):
    """The models of OUT: given once with --models, then read back from OUT/models.txt."""
    path = out / 'models.txt'
    if arg:
        names = tuple(arg.split(','))
        assert all(n in MODELS for n in names), f'unknown model in {arg}; known: {", ".join(MODELS)}'
        assert not path.exists() or path.read_text().split() == list(names), f'{out} was run with other models'
        path.write_text(' '.join(names) + '\n')
        return names
    return tuple(path.read_text().split()) if path.exists() else ('qwen4', 'inkling')   # the 2026-12-06 run


def cells(round_, models):
    """This round's (workload, mode, model) in order: models alternate, the first one changes every round."""
    k = round_ % len(models)
    order = models[k:] + models[:k]
    return [(w, mode, model) for w, (_, modes) in WORKLOADS.items() for mode in modes for model in order]


def answer(raw):
    """stdout without its final newline and Inkling's reasoning tags."""
    text = raw.decode('utf-8', 'replace')
    return text[:-1].replace('<think>\n', '').replace('\n</think>\n\n', '\n')


def one(launch, raw_dir, text, workload, mode, model):
    directory = raw_dir / f'{workload}-{mode}-{model}-{int(time.time())}'
    cmd = [str(ROOT / 'pf'), '-m', MODELS[model]['m'], '-p', text, '-n', str(WORKLOADS[workload][0]), '-c', str(CONTEXT),
           '--temp', '0', *MODELS[model][mode], '--runs-jsonl', str(directory / 'runs.jsonl')]
    if launch(directory, ROOT, cmd, 600):
        raise RuntimeError(f'{directory}: the run failed; evidence kept')
    run = json.loads((directory / 'runs.jsonl').read_text().splitlines()[-1])
    process = json.loads((directory / 'process/process.json').read_text())
    cond = json.loads((directory / 'conditions.json').read_text())
    got = answer((directory / 'process/stdout.log').read_bytes())
    warned = any('No thermal warning level has been recorded' not in cond[k]['therm'] for k in ('before', 'after'))
    return dict(prompt_bytes=len(text.encode()), prompt_tokens=run['prompt_tokens'], prefill_s=run['prefill_s'],
                generated_tokens=run['generated_tokens'], decode_tokens=run['decode_tokens'], decode_s=run['decode_s'],
                load_s=run['load_s'], answer_chars=len(got), answer_sha=hashlib.sha256(got.encode()).hexdigest()[:16],
                process_s=round(process['process_s'], 3), peak_footprint_bytes=process['lifetime_peak_footprint_bytes'],
                swap_delta_bytes=(cond['after']['swap_used_bytes'] or 0) - (cond['before']['swap_used_bytes'] or 0),
                thermal_warning=int(warned),
                prefill_prepare_s=run.get('prefill_profile', {}).get('prepare_s', '')), got   # Qwen4: n-gram rows from the SSD


def run(out, budget, cooldown, only, models):
    from qwen4_compare import Launcher
    assert 'PICOFORGE_GPU_LOCK_FD' in os.environ, 'run under tools/qwen4_gpu_lock.py'
    texts, path, started = prompts(out), out / 'runs.csv', time.monotonic()
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    done = {(int(r['round']), r['workload'], r['mode'], r['model']) for r in rows}
    raw_dir = ROOT / 'build/compare' / out.name
    (out / 'answers').mkdir(exist_ok=True)
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, COLUMNS)
        if not rows:
            w.writeheader()
        for round_ in range(WARMUP + REPEAT):
            for workload, mode, model in cells(round_, models):
                if (round_, workload, mode, model) in done or (only and workload != only):
                    continue
                if time.monotonic() - started > budget:
                    return print(f'budget reached: {len(done)} runs done', flush=True)
                if subprocess.run(['pgrep', '-lx', 'pf|pf-server|pf-agent|ds4|ds4-server|ds4-bench']).returncode == 0:
                    raise RuntimeError('another engine process is running: stop')
                row, got = one(Launcher(), raw_dir, texts[workload], workload, mode, model)
                w.writerow(dict(row, time=time.strftime('%H:%M:%S'), round=round_, warmup=int(round_ < WARMUP),
                                workload=workload, mode=mode, model=model))
                f.flush()
                done.add((round_, workload, mode, model))
                (out / 'answers' / f'{workload}-{model}.txt').write_text(got)
                print(f"{round_:2d} {workload:5s} {mode:5s} {model:7s} prefill {row['prompt_tokens'] / row['prefill_s']:7.1f} "
                      f"decode {row['decode_tokens'] / row['decode_s']:5.1f} tok/s", flush=True)
                time.sleep(cooldown)
    print('complete', flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))]


def spread(xs):
    return dict(median=statistics.median(xs), p10=pct(xs, 10), p90=pct(xs, 90))


def report(out, models):
    """summary.json: per cell, the median and p10/p90 of the measured runs, and the text checks."""
    rows = [r for r in csv.DictReader((out / 'runs.csv').open()) if r['warmup'] == '0']
    summary, shas = [], {}
    for workload, mode, model in cells(0, models):
        mine = [r for r in rows if (r['workload'], r['mode'], r['model']) == (workload, mode, model)]
        if not mine:
            continue
        num = lambda k: [float(r[k]) for r in mine]
        chars_per_token = statistics.median(c / g for c, g in zip(num('answer_chars'), num('generated_tokens')))
        decode = [t / s for t, s in zip(num('decode_tokens'), num('decode_s'))]
        texts = {r['answer_sha'] for r in mine}
        shas.setdefault((workload, model), set()).update(texts)
        summary.append(dict(
            workload=workload, mode=mode, model=model, runs=len(mine), prompt_bytes=int(mine[0]['prompt_bytes']),
            prompt_tokens=int(mine[0]['prompt_tokens']), generated_tokens=int(statistics.median(num('generated_tokens'))),
            prefill_s=spread(num('prefill_s')), prefill_tok_s=spread([t / s for t, s in zip(num('prompt_tokens'), num('prefill_s'))]),
            prefill_bytes_s=spread([b / s for b, s in zip(num('prompt_bytes'), num('prefill_s'))]),
            decode_tok_s=spread(decode), answer_chars_per_token=chars_per_token,
            decode_chars_s=spread([d * chars_per_token for d in decode]), load_s=spread(num('load_s')),
            one_text_in_every_run=len(texts) == 1, thermal_warnings=int(sum(num('thermal_warning'))),
            swap_growth_bytes=int(max(num('swap_delta_bytes')))))
    same = {f'{w}-{m}': len(s) == 1 for (w, m), s in shas.items()}   # plain and draft runs: one text
    (out / 'summary.json').write_text(json.dumps(dict(cells=summary, same_text_plain_and_draft=same), indent=1) + '\n')
    for c in summary:
        print(f"{c['workload']:5s} {c['mode']:5s} {c['model']:7s} n={c['runs']:2d} prefill {c['prefill_tok_s']['median']:7.1f} tok/s  "
              f"decode {c['decode_tok_s']['median']:5.1f} [{c['decode_tok_s']['p10']:.1f}, {c['decode_tok_s']['p90']:.1f}] tok/s "
              f"{c['decode_chars_s']['median']:6.1f} chars/s  one text: {c['one_text_in_every_run']}")
    print('plain and draft give one text:', same)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=('run', 'report'))
    ap.add_argument('out', type=Path)
    ap.add_argument('--budget', type=float, default=480, help='seconds after which no new run starts')
    ap.add_argument('--cooldown', type=float, default=5, help='seconds of pause after every run')
    ap.add_argument('--only', choices=tuple(WORKLOADS), help='run this workload alone (a later measurement of one cell)')
    ap.add_argument('--models', help=f'comma-separated, from {", ".join(MODELS)} (default qwen4,inkling)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models = chosen(a.out, a.models)
    report(a.out, models) if a.what == 'report' else run(a.out.resolve(), a.budget, a.cooldown, a.only, models)


if __name__ == '__main__':
    main()
