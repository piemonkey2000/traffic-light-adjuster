"""Baselines for networks with several signals (`sim.multi_env.MultiSignalEnv`).

* Fixed-time: Webster's method per signal from the counted volumes, all signals
  on one common cycle (the longest Webster cycle among them), as corridors are
  usually timed. No offsets (no green wave), which is a known limitation.
* Actuated: SUMO gap-based actuated control at every signal.
* Max pressure: per signal, every 5 s, through the same interface as the RL agent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from control.safety import all_red_state, yellow_state
from sim import network
from sim.multi_env import MultiSignalEnv, SignalInfo

SATURATION_FLOW = 1800.0
MIN_GREEN = 7.0


def _is_left_stage(state: str, legs: list[tuple[str, str]]) -> bool:
    """A protected-left stage: lefts and possibly right-turn overlaps from other legs, no through
    movement. A stage serving one approach's lefts and rights together (a split side-street stage,
    e.g. an off-ramp) is not one."""
    green = [lt for c, lt in zip(state, legs) if c == "G"]
    left_legs = {leg for leg, t in green if t == "L"}
    right_legs = {leg for leg, t in green if t == "R"}
    if not left_legs or any(t == "T" for _, t in green):
        return False
    return not (len(left_legs) == 1 and right_legs & left_legs)


def webster(signals: list[SignalInfo], volumes: dict[str, dict[tuple[str, str], float]],
            max_cycle: float = 150.0):
    """Per-signal green times on a common cycle. `volumes[tls][(leg, turn)]` in veh/h."""
    plans, cycles = {}, []
    lost_per_stage = network.YELLOW_TIME + network.ALL_RED_TIME
    for s in signals:
        lane_flow: dict[str, float] = {}
        for (leg, turn), lanes in s.group_lanes.items():
            for l in lanes:
                lane_flow[l] = lane_flow.get(l, 0.0) + volumes[s.tls_id].get((leg, turn), 0.0) / len(lanes)
        ratios = []
        for state in s.greens:
            idx = [k for k, c in enumerate(state) if c == "G"]
            if _is_left_stage(state, s.link_legs):
                idx = [k for k in idx if s.link_legs[k][1] == "L"]
            lanes = {s.links[k][0] for k in idx}
            ratios.append(max((lane_flow.get(l, 0.0) for l in lanes), default=0.0) / SATURATION_FLOW)
        lost = len(s.greens) * lost_per_stage
        Y = min(sum(ratios), 0.9)
        cycles.append(min(max((1.5 * lost + 5) / (1 - Y), 60.0), max_cycle))
        plans[s.tls_id] = ratios
    cycle = max(cycles)
    out = {}
    for s in signals:
        ratios = plans[s.tls_id]
        eff = cycle - len(s.greens) * lost_per_stage
        total = sum(ratios) or 1.0
        out[s.tls_id] = [max(MIN_GREEN, eff * r / total) for r in ratios]
    return out, cycle


def _program(s: SignalInfo, pid: str, kind: str, durs, mins=None, maxs=None, offset: float = 0) -> list[str]:
    lines = [f'    <tlLogic id="{s.tls_id}" type="{kind}" programID="{pid}" offset="{offset:.0f}">']
    for i, g in enumerate(s.greens):
        nxt = s.greens[(i + 1) % len(s.greens)]
        extra = f' minDur="{mins[i]:.0f}" maxDur="{maxs[i]:.0f}"' if mins is not None else ""
        lines.append(f'        <phase duration="{durs[i]:.0f}" state="{g}"{extra}/>')
        lines.append(f'        <phase duration="{network.YELLOW_TIME}" state="{yellow_state(g, nxt)}"/>')
        lines.append(f'        <phase duration="{network.ALL_RED_TIME}" state="{all_red_state(g, nxt)}"/>')
    lines.append('    </tlLogic>')
    return lines


def progression_offsets(signals, greens, cycle, positions: dict[str, float], direction: str,
                        speed: float = 15.0) -> dict[str, float]:
    """Offsets so the main-street through stage starts when a platoon from the previous signal
    arrives, travelling `direction` ("EB" or "WB") at `speed` m/s: a simple green wave."""
    order = sorted(signals, key=lambda s: positions[s.tls_id], reverse=(direction == "WB"))
    lost = network.YELLOW_TIME + network.ALL_RED_TIME
    out = {}
    for s in order:
        through = next(k for k, g in enumerate(s.greens) if not _is_left_stage(g, s.link_legs))
        start = sum(greens[s.tls_id][:through]) + through * lost  # through-stage start within the cycle
        travel = abs(positions[s.tls_id] - positions[order[0].tls_id]) / speed
        out[s.tls_id] = (start - travel) % cycle
    return out


def write_fixed_time(signals, volumes, path: Path, positions: dict[str, float] | None = None,
                     direction: str | None = None, max_cycle: float = 150.0, sign: int = 1) -> tuple[Path, float]:
    greens, cycle = webster(signals, volumes, max_cycle)
    offsets = {}
    if positions and direction:
        offsets = progression_offsets(signals, greens, cycle, positions, direction)
    lines = ['<additional>']
    for s in signals:
        lines += _program(s, "webster", "static", greens[s.tls_id], offset=sign * offsets.get(s.tls_id, 0.0))
    lines.append('</additional>')
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path), cycle


def write_actuated(signals, path: Path) -> Path:
    lines = ['<additional>']
    for s in signals:
        left = [_is_left_stage(g, s.link_legs) for g in s.greens]
        mins = [5 if l else 10 for l in left]
        maxs = [30 if l else 60 for l in left]
        lines += _program(s, "actuated", "actuated", mins, mins, maxs)
    lines.append('</additional>')
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def max_pressure_actions(env: MultiSignalEnv) -> list[int]:
    actions = []
    for s, layer in zip(env.signals, env.safety):
        best, best_p = layer.current, -np.inf
        for k, state in enumerate(s.greens):
            p = sum(env.lane_queue(i) - env.lane_queue(o) for c, (i, o) in zip(state, s.links) if c == "G")
            if p > best_p:
                best, best_p = k, p
        actions.append(best)
    return actions


def run_max_pressure(env: MultiSignalEnv):
    env.reset()
    done = False
    while not done:
        _, _, done, _ = env.step(max_pressure_actions(env))
    return env.metrics()


# ----- presets for an agent that tunes actuated control ----------------------------------------
# Each preset is an actuated program with the same stages as `write_actuated`; only the
# minimum and maximum green per stage differ: (main-street through, cross-street stages, lefts).
PRESET_SETS = {
    # Large changes from the standard actuated limits.
    "wide": {
        "standard": (60, 60, 30),          # the plain actuated baseline
        "favour_belleview": (90, 30, 20),  # long Belleview greens, short cross-street and left stages
        "favour_cross": (40, 60, 30),      # cap Belleview, give cross streets and ramps more time
        "short_cycle": (30, 30, 15),       # halve every max green: quick turnover, less spillback
    },
    # Gentle nudges around the standard limits.
    "mild": {
        "standard": (60, 60, 30),
        "favour_belleview": (75, 45, 25),
        "favour_cross": (50, 75, 30),
        "short_cycle": (45, 45, 25),
    },
}
PRESETS = PRESET_SETS["wide"]
PRESET_NAMES = list(PRESETS)


def _stage_kind(state: str, legs) -> str:
    if _is_left_stage(state, legs):
        return "left"
    green_legs = {leg for c, (leg, _) in zip(state, legs) if c == "G"}
    return "main" if green_legs & {"E", "W"} else "cross"


def write_actuated_presets(signals, path: Path, preset_set: str = "wide") -> Path:
    """One actuated program per preset per signal, program ids p0..p3 (order of PRESET_NAMES).
    Switching program mid-run keeps the current stage and its elapsed time, so the agent only
    changes the limits that SUMO's gap-out logic works within."""
    lines = ['<additional>']
    for s in signals:
        kinds = [_stage_kind(g, s.link_legs) for g in s.greens]
        mins = [5 if k == "left" else 10 for k in kinds]
        for k, name in enumerate(PRESET_NAMES):
            main, cross, left = PRESET_SETS[preset_set][name]
            maxs = [{"main": main, "cross": cross, "left": left}[kd] for kd in kinds]
            lines += _program(s, f"p{k}", "actuated", mins, mins, maxs)
    lines.append('</additional>')
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)
