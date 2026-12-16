"""Actuated baseline: SUMO's built-in gap-based actuated control.

Each green extends while vehicles keep arriving at the detectors SUMO places
upstream of the stop line, between a minimum and a maximum green. This is
the most common "smart" control in the field today.
"""
from __future__ import annotations

from pathlib import Path

from baselines.programs import write_program
from sim import network

THROUGH_MIN, THROUGH_MAX = 10, 50
LEFT_MIN, LEFT_MAX = 5, 25


def write_actuated(net_file: Path, out: Path) -> Path:
    greens = network.green_states(net_file)
    # Protected-left phases are the ones with few green links.
    is_left = [sum(c == "G" for c in s) <= 2 for s in greens]
    mins = [LEFT_MIN if l else THROUGH_MIN for l in is_left]
    maxs = [LEFT_MAX if l else THROUGH_MAX for l in is_left]
    return write_program(out, "actuated", greens, durations=mins, kind="actuated",
                         min_durs=mins, max_durs=maxs)
