# Speed runs (2026-12-01)

The tables, and what made a run invalid, are in `../README.md`. Each file holds one block of runs.
Columns: the prompt, greedy or sampled (temperature 1, seed 1), the pair (the order of the settings is
reversed at every pair), `draft` (the `--draft` setting; `auto@old` is the program before fa1cfba3),
new tokens, decode tok/s, `same` (the same tokens as the first run of that prompt), the GPU's use
before and after with our programs closed, `busy`, `slow_passes` (from `ref.csv` on) and `passes`
(tokens:passes x median GPU ms).

| files | what |
|---|---|
| `ab_edit`, `base1`, `base2` | `auto` before fa1cfba3, and 3 or 7 drafts (`ab_edit`: 2 pairs of off and 3) |
| `new1` to `new3`, `d1`, `d2` | off, `auto@old` and `auto`, 2 pairs, greedy |
| `new4`, `new5` | not valid: slow runs (`new5` stopped after one); repeated in `d1` and `d2` |
| `ref` | one plain run, to check that the passes take the usual time |
| `s1`, `s2` | off and `auto`, 2 pairs, temperature 1 |
| `l1` | off and `auto`, 2 pairs, the 11008-token prompt; the tables use the first |
| `prefill` | prefill of that prompt, off and `auto`, 4 pairs |
