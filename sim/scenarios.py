"""Synthetic demand scenarios.

Each scenario lists, per time window, the hourly volume arriving on each
approach (N, S, E, W). Volumes are split into left / through / right turns and
written as SUMO flows with Poisson (exponential headway) arrivals, so every
seed gives a different but statistically equal day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

APPROACHES = ("N", "S", "E", "W")
RIGHT = {"N": "W", "S": "E", "E": "N", "W": "S"}
THROUGH = {"N": "S", "S": "N", "E": "W", "W": "E"}
LEFT = {"N": "E", "S": "W", "E": "S", "W": "N"}

# Share of each approach's volume by movement.
DEFAULT_TURNS = {"left": 0.15, "through": 0.75, "right": 0.10}


@dataclass(frozen=True)
class Window:
    begin: int  # seconds
    end: int  # seconds
    volumes: dict[str, float] = field(default_factory=dict)  # veh/h per approach, split by `turns`
    # Or give counted veh/h per (from approach, to approach) movement directly:
    movements: dict[tuple[str, str], float] | None = None


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    windows: tuple[Window, ...]
    turns: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TURNS))

    @property
    def duration(self) -> int:
        return max(w.end for w in self.windows)

    def window_movements(self, w: Window) -> dict[tuple[str, str], float]:
        """veh/h per (from approach, to approach) movement during one window."""
        if w.movements is not None:
            return dict(w.movements)
        out = {}
        for a in APPROACHES:
            v = w.volumes.get(a, 0.0)
            out[(a, LEFT[a])] = v * self.turns["left"]
            out[(a, THROUGH[a])] = v * self.turns["through"]
            out[(a, RIGHT[a])] = v * self.turns["right"]
        return out

    def movement_volumes(self) -> dict[tuple[str, str], float]:
        """Time-weighted average veh/h per movement over the whole scenario."""
        total: dict[tuple[str, str], float] = {}
        for w in self.windows:
            for k, v in self.window_movements(w).items():
                total[k] = total.get(k, 0.0) + v * (w.end - w.begin)
        return {k: v / self.duration for k, v in total.items()}

    def average_volumes(self) -> dict[str, float]:
        """Time-weighted average veh/h per approach over the whole scenario."""
        out = {a: 0.0 for a in APPROACHES}
        for (src, _), v in self.movement_volumes().items():
            out[src] += v
        return out


def _uniform(v: float) -> dict[str, float]:
    return {a: v for a in APPROACHES}


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario(
            "balanced_offpeak",
            "400 veh/h on every approach for an hour.",
            (Window(0, 3600, _uniform(400)),),
        ),
        Scenario(
            "ns_main_road",
            "Main road N/S at 800 veh/h each way, side street E/W at 250.",
            (Window(0, 3600, {"N": 800, "S": 800, "E": 250, "W": 250}),),
        ),
        Scenario(
            "tidal_unbalanced",
            "Morning-style tidal flow: heavy southbound and eastbound, light opposite.",
            (Window(0, 3600, {"N": 850, "S": 300, "E": 250, "W": 600}),),
        ),
        Scenario(
            "ew_surge",
            "Balanced 400 veh/h, then a 20 minute surge to 900 veh/h on E/W (event traffic).",
            (
                Window(0, 1200, _uniform(400)),
                Window(1200, 2400, {"N": 400, "S": 400, "E": 900, "W": 900}),
                Window(2400, 3600, _uniform(400)),
            ),
        ),
    ]
}


def write_routes(scenario: Scenario, path: Path, scale: float = 1.0, end: int | None = None) -> Path:
    """Write a .rou.xml for the scenario. `scale` multiplies all volumes; `end` truncates it."""
    path = Path(path)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- scenario: {scenario.name} -->",
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="20"/>',
    ]
    for wi, w in enumerate(scenario.windows):
        begin, stop = w.begin, w.end if end is None else min(w.end, end)
        if begin >= stop:
            continue
        for (src, dst), vph in scenario.window_movements(w).items():
            rate = vph * scale / 3600.0
            if rate <= 0:
                continue
            lines.append(
                f'    <flow id="w{wi}_{src}{dst}" type="car" begin="{begin}" end="{stop}" '
                f'from="{src}_in" to="{dst}_out" period="exp({rate:.6f})" '
                f'departLane="best" departSpeed="max"/>'
            )
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n")
    return path
