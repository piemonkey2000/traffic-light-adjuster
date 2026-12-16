"""Run every baseline controller on every scenario and write a report.

    python -m experiments.run_baselines                # all scenarios, 3 seeds
    python -m experiments.run_baselines --seeds 1 --scenarios ns_main_road
    python -m experiments.run_baselines --gui --controllers max_pressure --scenarios ew_surge --seeds 1

Writes experiments/results/baselines.csv (one row per run) and
experiments/results/baselines.md (means over seeds).
"""
from __future__ import annotations

import argparse
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from baselines import max_pressure
from baselines.actuated import write_actuated
from baselines.fixed_time import webster_greens, write_fixed_time
from sim import network
from sim.env import TrafficSignalEnv
from sim.scenarios import SCENARIOS, write_routes

CONTROLLERS = ("fixed_time", "actuated", "max_pressure")
RESULTS = Path(__file__).resolve().parent / "results"

REPORT_COLUMNS = [
    ("mean_delay", "Mean delay (s/veh)"),
    ("p95_delay", "95th pct delay (s)"),
    ("worst_approach_delay", "Worst approach delay (s/veh)"),
    ("mean_queue", "Mean queue (veh)"),
    ("max_queue", "Max queue (veh)"),
    ("vehicles_completed", "Vehicles served"),
    ("vehicles_unfinished", "Unfinished"),
]


def run_one(controller: str, scenario_name: str, seed: int, workdir: Path, gui: bool = False,
            demand_seconds: int | None = None) -> dict:
    scenario = SCENARIOS[scenario_name]
    net = network.build_network()
    demand = demand_seconds or scenario.duration
    routes = write_routes(scenario, workdir / f"{scenario_name}.rou.xml", end=demand)
    common = dict(route_file=routes, net_file=net, seed=seed, gui=gui, demand_seconds=demand)
    if controller == "fixed_time":
        add = write_fixed_time(scenario, net, workdir / f"{scenario_name}.webster.add.xml")
        m = TrafficSignalEnv(mode="program", additional_files=[add], program_id="webster", **common)
        m.reset()
        metrics = m.run_program()
    elif controller == "actuated":
        add = write_actuated(net, workdir / "actuated.add.xml")
        m = TrafficSignalEnv(mode="program", additional_files=[add], program_id="actuated", **common)
        m.reset()
        metrics = m.run_program()
    elif controller == "max_pressure":
        metrics = max_pressure.run(TrafficSignalEnv(mode="agent", **common))
    else:
        raise ValueError(controller)
    return {"scenario": scenario_name, "controller": controller, "seed": seed, **metrics.as_row()}


def write_report(rows: list[dict], seeds: int) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("scenario", "controller", "seed"), k))
    with open(RESULTS / "baselines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scenario"], r["controller"])].append(r)
    lines = ["# Baseline results", "",
             f"Mean over {seeds} seed(s). Delay is SUMO `timeLoss`: seconds lost against free-flow travel.",
             "Lower is better for every column except vehicles served.", ""]
    for name, sc in SCENARIOS.items():
        if not any(k[0] == name for k in grouped):
            continue
        lines += [f"## {name}", "", sc.description, ""]
        if name in SCENARIOS:
            durs, cycle = webster_greens(sc, network.build_network())
            lines += [f"Webster plan: cycle {cycle:.0f} s, greens " + ", ".join(f"{d:.0f}" for d in durs) + " s.", ""]
        lines.append("| Controller | " + " | ".join(h for _, h in REPORT_COLUMNS) + " |")
        lines.append("| --- |" + " ---: |" * len(REPORT_COLUMNS))
        for ctrl in CONTROLLERS:
            runs = grouped.get((name, ctrl))
            if not runs:
                continue
            cells = []
            for key, _ in REPORT_COLUMNS:
                v = float(np.mean([r[key] for r in runs]))
                cells.append(f"{v:.0f}" if key in ("max_queue", "vehicles_completed", "vehicles_unfinished") else f"{v:.1f}")
            lines.append(f"| {ctrl} | " + " | ".join(cells) + " |")
        lines.append("")
    (RESULTS / "baselines.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--controllers", nargs="+", default=list(CONTROLLERS), choices=list(CONTROLLERS))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--gui", action="store_true", help="watch the run in sumo-gui")
    args = p.parse_args()

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in args.scenarios:
            for ctrl in args.controllers:
                for seed in range(args.seeds):
                    row = run_one(ctrl, sc, seed, Path(tmp), gui=args.gui)
                    rows.append(row)
                    print(f"{sc:18s} {ctrl:13s} seed {seed}: mean delay {row['mean_delay']:6.1f} s, "
                          f"worst approach {row['worst_approach_delay']:6.1f} s, "
                          f"served {row['vehicles_completed']}, unfinished {row['vehicles_unfinished']}")
    write_report(rows, args.seeds)
    print(f"\nWrote {RESULTS / 'baselines.md'} and {RESULTS / 'baselines.csv'}")


if __name__ == "__main__":
    main()
