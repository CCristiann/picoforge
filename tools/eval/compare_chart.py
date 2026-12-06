"""compare_chart.py OUT — OUT/chart.svg from OUT/summary.json and OUT/quality/bits.json
(tools/eval/compare_models.py and compare_bits.py). Three panels, one unit each; the colour follows
the model. No dependency: the SVG is written by hand.
"""
import json
from pathlib import Path
import sys

INK, MUTED, GRID, SURFACE = '#191919', '#666666', '#e6e6e6', '#ffffff'
MODELS = (('qwen4', 'Qwen4-35B-A3B Q4', '#257de0'), ('inkling', 'Inkling 2 Mini', '#f47230'))
FONT = "-apple-system, 'Helvetica Neue', Arial, sans-serif"
BAR, GAP = 18, 2


def text(x, y, s, size=14, fill=INK, anchor='start', weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def bar(x, y, w, colour):
    """Square at the baseline, 4 px rounded at the data end."""
    r = min(4, w)
    return (f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{BAR - 2 * r} a{r},{r} 0 0 1 -{r},{r} '
            f'h-{w - r:.1f} z" fill="{colour}"/>')


def panel(x, y, width, title, unit, rows, top, ticks, fmt, label_width):
    """rows: [(label, {model: value})]; a bar per model in every row, the value at its tip."""
    out = [text(x, y, title, 17, weight=600), text(x, y + 20, unit, 13, MUTED)]
    x0, y0, scale = x + label_width, y + 44, (width - label_width - 52) / top
    height = len(rows) * (2 * BAR + GAP + 22) - 6
    for t in ticks:
        out.append(f'<line x1="{x0 + t * scale:.1f}" y1="{y0}" x2="{x0 + t * scale:.1f}" y2="{y0 + height}" stroke="{GRID}"/>')
        out.append(text(x0 + t * scale, y0 + height + 18, f'{t:g}', 12, MUTED, 'middle'))
    for i, (label, values) in enumerate(rows):
        ry = y0 + 8 + i * (2 * BAR + GAP + 22)
        out.append(text(x0 - 12, ry + BAR + GAP / 2 + 5, label, 13, INK, 'end'))
        for j, (key, _, colour) in enumerate(MODELS):
            by = ry + j * (BAR + GAP)
            out.append(bar(x0, by, values[key] * scale, colour))
            out.append(text(x0 + values[key] * scale + 6, by + BAR - 4.5, fmt.format(values[key]), 13))
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + height}" stroke="{MUTED}"/>')
    return out


def main(out):
    cells = {(c['workload'], c['mode'], c['model']): c for c in json.loads((out / 'summary.json').read_text())['cells']}
    bits = json.loads((out / 'quality/bits.json').read_text())
    both = lambda f: {m: f(m) for m, _, _ in MODELS}
    decode = lambda w, mode: both(lambda m: cells[w, mode, m]['decode_tok_s']['median'])
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 640" width="1200" height="640" font-family="{FONT}">',
           '<title>Qwen4-35B-A3B and Inkling 2 Mini on a MacBook Pro M5 Pro, run by picoforge</title>',
           f'<rect width="1200" height="640" fill="{SURFACE}"/>',
           text(40, 46, 'Two open models on one MacBook Pro (M5 Pro, 64 GB), run by picoforge', 22, weight=700)]
    lx = 40
    for _, name, colour in MODELS:                                   # the legend
        svg += [f'<rect x="{lx}" y="64" width="14" height="14" rx="3" fill="{colour}"/>', text(lx + 21, 76, name, 14)]
        lx += 40 + 8.2 * len(name)
    svg += panel(40, 122, 640, 'Writing speed', 'tokens per second, higher is better (each model counts its own tokens)', [
        ('Story', decode('prose', 'plain')), ('Story, with drafts', decode('prose', 'draft')),
        ('C code', decode('code', 'plain')), ('C code, with drafts', decode('code', 'draft')),
        ('After a 22 KB prompt', decode('long', 'plain'))], 70, (0, 20, 40, 60), '{:.1f}', 150)
    svg += panel(740, 122, 420, 'Reading a 22 KB prompt', 'seconds, lower is better',
                 [('', both(lambda m: cells['long', 'plain', m]['prefill_s']['median']))], 20, (0, 5, 10, 15, 20), '{:.1f} s', 12)
    svg += panel(740, 300, 420, 'Predicting unseen text', 'bits per byte, lower is better (prose and code, 13 KB)',
                 [('', both(lambda m: bits[m]['all']['bits_per_byte']))], 1.2, (0, 0.4, 0.8, 1.2), '{:.2f}', 12)
    svg += [text(740, 468, 'Drafts: each model’s own draft head (multi-token prediction, DSpark).', 12.5, MUTED),
            text(740, 486, 'The text written is the same with and without them.', 12.5, MUTED),
            text(740, 512, 'Qwen4 reads the prompt in 11.4 s when its n-gram rows', 12.5, MUTED),
            text(740, 530, 'are already in the file cache.', 12.5, MUTED),
            text(40, 606, 'Median of 20 runs after 3 warm-ups, one process per run, greedy decoding, 16K context, AC power. '
                 'Data and method: github.com/CCristiann/picoforge', 12.5, MUTED), '</svg>']
    (out / 'chart.svg').write_text('\n'.join(svg) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
