"""Fixed-time baseline using Webster's method.

Webster's optimal cycle length:  C = (1.5 L + 5) / (1 - Y)
  L = lost time per cycle (yellow + all-red per phase),
  Y = sum over phases of the critical lane flow ratio y = q / s,
  s = saturation flow (1800 veh/h/lane).
Green time is split between phases in proportion to y.

The plan is computed from the scenario's average demand, the way a traffic
engineer would time a signal from a count study. It does not react to surges.
"""
from __future__ import annotations

from pathlib import Path

from baselines.programs import write_program
from sim import network
from sim.scenarios import Scenario

SATURATION_FLOW = 1800.0  # veh/h/lane
MIN_GREEN = 7.0
MIN_CYCLE, MAX_CYCLE = 40.0, 150.0


def lane_flows(scenario: Scenario, net_file: Path) -> dict[str, float]:
    """Estimated veh/h on each incoming lane: each movement is split evenly over the lanes serving it."""
    movement = scenario.movement_volumes()
    serving: dict[tuple[str, str], list[str]] = {}
    for in_lane, out_lane in network.link_lanes(net_file):
        key = (in_lane.split("_")[0], out_lane.split("_")[0])
        serving.setdefault(key, [])
        if in_lane not in serving[key]:
            serving[key].append(in_lane)
    flows: dict[str, float] = {}
    for key, lanes in serving.items():
        for lane in lanes:
            flows[lane] = flows.get(lane, 0.0) + movement.get(key, 0.0) / len(lanes)
    return flows


def webster_greens(scenario: Scenario, net_file: Path) -> tuple[list[float], float]:
    greens = network.green_states(net_file)
    links = network.link_lanes(net_file)
    dirs = network.link_directions(net_file)
    flows = lane_flows(scenario, net_file)
    ratios = []
    for state in greens:
        # Critical lane: highest-flow lane with a protected green ('G') in this phase. In a
        # protected-left stage only the left-turn lanes count (right-turn overlaps ride along).
        green = [i for i, c in enumerate(state) if c == "G"]
        if any(dirs[i] in "lL" for i in green) and not any(dirs[i] == "s" for i in green):
            green = [i for i in green if dirs[i] in "lL"]
        lanes = {links[i][0] for i in green}
        ratios.append(max((flows.get(l, 0.0) for l in lanes), default=0.0) / SATURATION_FLOW)
    lost = len(greens) * (network.YELLOW_TIME + network.ALL_RED_TIME)
    Y = min(sum(ratios), 0.9)
    cycle = min(max((1.5 * lost + 5) / (1 - Y), MIN_CYCLE), MAX_CYCLE)
    effective = cycle - lost
    total = sum(ratios) or 1.0
    durations = [max(MIN_GREEN, effective * r / total) for r in ratios]
    return durations, cycle


def write_fixed_time(scenario: Scenario, net_file: Path, out: Path) -> Path:
    durations, _ = webster_greens(scenario, net_file)
    return write_program(out, "webster", network.green_states(net_file), durations)
