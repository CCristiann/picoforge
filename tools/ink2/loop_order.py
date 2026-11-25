"""Python twin of src/loop_schedule.c: the order of layer applications of a looped transformer."""
from __future__ import annotations

from typing import NamedTuple


class Step(NamedTuple):
    layer: int
    pass_: int
    slot: int
    first_of_pass: bool


def schedule(layers: int, start: int, end: int, passes: int) -> list[Step]:
    if end <= start or end > layers or passes < 1:
        raise ValueError(f"invalid loop {start}..{end} x{passes} over {layers} layers")
    steps = [Step(i, 0, i, False) for i in range(start)]
    for p in range(passes):
        for i in range(start, end):
            slot = i if p == 0 else layers + (p - 1) * (end - start) + (i - start)
            steps.append(Step(i, p, slot, p > 0 and i == start))
    steps += [Step(i, 0, i, False) for i in range(end, layers)]
    return steps
