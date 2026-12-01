# Speed runs on a quiet Mac (2026-12-01): interim, not finished

One engine at a time, charging, under the GPU lock and the guarded launcher. GPU use is read before
and after each run, with our programs closed, and a run with more than 10% on either side is marked
busy. None was. **The check only looks around a run. It missed at least two slow ones, so compare the
`passes` column too.** In every run, the tokens are the same with drafts and without. All runs are
greedy. `passes` is tokens:passes x median GPU ms.

- `ab_edit.csv`, `base1.csv`, `base2.csv`: `auto` before fa1cfba3, and fixed depths
  (`ab_edit`: 2 pairs; the others: one run per setting).
- `new1.csv` to `new4.csv`: 2 pairs each. `auto@old` is the program before fa1cfba3, `auto` the one
  after. `n_chat`, `n_story` and `n_python` were not used to choose the new policy.
- **Not valid:** in `new4.csv`, the second run with drafts off (29.9 tok/s, 32.3 ms a pass; the first
  had 39.5 and 24.7). It makes the median speedup too large: 1.49x, against 1.28x for the new `auto`
  in the other pair. Also `new5.csv`: it was stopped after one run with drafts off, which looks slow
  too (31.2).

Not measured yet: `n_comment`, sampling, a long context.
