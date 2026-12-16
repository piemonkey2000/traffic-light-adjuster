"""Run controllers on a site's scenarios and write a report.

    python -m experiments.run_baselines                          # synthetic site, baselines, 3 seeds
    python -m experiments.run_baselines --site belleview_quebec  # Belleview & Quebec
    python -m experiments.run_baselines --controllers fixed_time actuated max_pressure dqn   # after agent.train
    python -m experiments.run_baselines --gui --controllers max_pressure --scenarios ew_surge --seeds 1

Writes experiments/results/<report>.csv (one row per run) and <report>.md (means over seeds), where
<report> is "baselines" or "comparison" (when dqn is included), prefixed by the site name for
sites other than "synthetic".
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
from sim.env import TrafficSignalEnv
from sim.scenarios import write_routes
from sim.sites import SITES, get_site

CONTROLLERS = ("fixed_time", "actuated", "max_pressure", "dqn")
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"


def default_model(site: str) -> Path:
    return ROOT / "models" / ("dqn.keras" if site == "synthetic" else f"{site}_dqn.keras")


REPORT_COLUMNS = [
    ("mean_delay", "Mean delay (s/veh)"),
    ("p95_delay", "95th pct delay (s)"),
    ("worst_approach_delay", "Worst approach delay (s/veh)"),
    ("mean_queue", "Mean queue (veh)"),
    ("max_queue", "Max queue (veh)"),
    ("vehicles_completed", "Vehicles served"),
    ("vehicles_unfinished", "Unfinished"),
    ("teleports", "Teleports"),
]

_policies: dict = {}


def run_one(controller: str, scenario_name: str, seed: int, workdir: Path, gui: bool = False,
            demand_seconds: int | None = None, model: Path | None = None, site: str = "synthetic") -> dict:
    s = get_site(site)
    scenario = s.scenarios[scenario_name]
    net = s.build()
    demand = demand_seconds or scenario.duration
    routes = write_routes(scenario, workdir / f"{site}_{scenario_name}.rou.xml", end=demand)
    common = dict(route_file=routes, net_file=net, seed=seed, gui=gui, demand_seconds=demand)
    if controller == "fixed_time":
        add = write_fixed_time(scenario, net, workdir / f"{site}_{scenario_name}.webster.add.xml")
        env = TrafficSignalEnv(mode="program", additional_files=[add], program_id="webster", **common)
        env.reset()
        metrics = env.run_program()
    elif controller == "actuated":
        add = write_actuated(net, workdir / f"{site}.actuated.add.xml")
        env = TrafficSignalEnv(mode="program", additional_files=[add], program_id="actuated", **common)
        env.reset()
        metrics = env.run_program()
    elif controller == "max_pressure":
        metrics = max_pressure.run(TrafficSignalEnv(mode="agent", **common))
    elif controller == "dqn":
        from agent.dqn import GreedyPolicy  # imports TensorFlow, so only when needed
        model = Path(model or default_model(site))
        policy = _policies.get(model) or _policies.setdefault(model, GreedyPolicy(model))
        env = TrafficSignalEnv(mode="agent", **common)
        obs, done = env.reset(), False
        while not done:
            obs, _, done, _ = env.step(policy.act(obs))
        metrics = env.metrics()
    else:
        raise ValueError(controller)
    return {"site": site, "scenario": scenario_name, "controller": controller, "seed": seed, **metrics.as_row()}


def write_report(rows: list[dict], seeds: int, name: str, site: str) -> Path:
    s = get_site(site)
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("site", "scenario", "controller", "seed"), k))
    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scenario"], r["controller"])].append(r)
    title = "Controller comparison" if "comparison" in name else "Baseline results"
    lines = [f"# {title}: {site}", "", s.description, "",
             f"Mean over {seeds} seed(s). Delay is SUMO `timeLoss`: seconds lost against free-flow travel.",
             "Lower is better for every column except vehicles served.", ""]
    for sc_name, sc in s.scenarios.items():
        if not any(k[0] == sc_name for k in grouped):
            continue
        lines += [f"## {sc_name}", "", sc.description, ""]
        durs, cycle = webster_greens(sc, s.build())
        lines += [f"Webster plan: cycle {cycle:.0f} s, greens " + ", ".join(f"{d:.0f}" for d in durs) + " s.", ""]
        lines.append("| Controller | " + " | ".join(h for _, h in REPORT_COLUMNS) + " |")
        lines.append("| --- |" + " ---: |" * len(REPORT_COLUMNS))
        for ctrl in CONTROLLERS:
            runs = grouped.get((sc_name, ctrl))
            if not runs:
                continue
            cells = []
            for key, _ in REPORT_COLUMNS:
                v = float(np.mean([r[key] for r in runs]))
                cells.append(f"{v:.0f}" if key in ("max_queue", "vehicles_completed", "vehicles_unfinished", "teleports") else f"{v:.1f}")
            lines.append(f"| {ctrl} | " + " | ".join(cells) + " |")
        lines.append("")
    path = RESULTS / f"{name}.md"
    path.write_text("\n".join(lines))
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="synthetic", choices=list(SITES))
    p.add_argument("--scenarios", nargs="+", help="default: all of the site's scenarios")
    p.add_argument("--controllers", nargs="+", default=[c for c in CONTROLLERS if c != "dqn"], choices=list(CONTROLLERS))
    p.add_argument("--model", type=Path, help="trained Q-network for the dqn controller (default: per site)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--gui", action="store_true", help="watch the run in sumo-gui")
    args = p.parse_args()
    site = get_site(args.site)
    scenarios = args.scenarios or list(site.scenarios)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in scenarios:
            for ctrl in args.controllers:
                for seed in range(args.seeds):
                    row = run_one(ctrl, sc, seed, Path(tmp), gui=args.gui, model=args.model, site=args.site)
                    rows.append(row)
                    print(f"{sc:18s} {ctrl:13s} seed {seed}: mean delay {row['mean_delay']:6.1f} s, "
                          f"worst approach {row['worst_approach_delay']:6.1f} s, "
                          f"served {row['vehicles_completed']}, unfinished {row['vehicles_unfinished']}", flush=True)
    name = "comparison" if "dqn" in args.controllers else "baselines"
    if args.site != "synthetic":
        name = f"{args.site}_{name}"
    path = write_report(rows, args.seeds, name, args.site)
    print(f"\nWrote {path} and {path.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
