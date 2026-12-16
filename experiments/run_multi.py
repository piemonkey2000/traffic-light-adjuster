"""Compare controllers on a multi-signal site (default: the Belleview corridor).

    python -m experiments.run_multi                                   # baselines, 3 seeds
    python -m experiments.run_multi --controllers fixed_time actuated max_pressure dqn

Fixed-time uses Webster per signal on a common cycle, with a green wave
(offsets) for the peak direction (eastbound AM, westbound PM). Writes
experiments/results/<site>_<baselines|comparison>.md and .csv.
"""
from __future__ import annotations

import argparse
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from baselines import multi
from sim.multi_env import MultiSignalEnv
from sim.sites import MULTI_SITES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
CONTROLLERS = ("fixed_time", "actuated", "max_pressure", "dqn", "dqn_tuned_actuated")
PEAK_DIRECTION = {"am_peak_2012": "EB", "pm_peak_2012": "WB"}
COLUMNS = [("mean_delay", "Mean delay (s/veh)"), ("p95_delay", "95th pct delay (s)"),
           ("worst_entry_delay", "Worst entry delay (s/veh)"), ("vehicles_completed", "Vehicles served"),
           ("vehicles_unfinished", "Unfinished"), ("mean_queue", "Mean queue (veh)"), ("teleports", "Teleports")]
_policies: dict = {}


def run_one(site_name: str, controller: str, scenario: str, seed: int, workdir: Path, model: Path | None = None,
            tuner_model: Path | None = None, tuner_delta_t: int = 60, tuner_presets: str = "mild") -> dict:
    site = MULTI_SITES[site_name]
    net = site.build()
    sc = site.scenarios[scenario]
    routes = sc.write(workdir / f"{scenario}_{seed}.rou.xml", seed=seed)
    sig = site.signals(net)
    common = dict(route_file=routes, net_file=net, signals=sig, seed=seed, demand_seconds=sc.duration)
    if controller == "fixed_time":
        add, _ = multi.write_fixed_time(sig, site.volumes(sc), workdir / "ft.add.xml", site.positions,
                                        PEAK_DIRECTION.get(scenario))
        env = MultiSignalEnv(mode="program", additional_files=[add], program_ids={s.tls_id: "webster" for s in sig}, **common)
        env.reset()
        m = env.run_program()
    elif controller == "actuated":
        add = multi.write_actuated(sig, workdir / "act.add.xml")
        env = MultiSignalEnv(mode="program", additional_files=[add], program_ids={s.tls_id: "actuated" for s in sig}, **common)
        env.reset()
        m = env.run_program()
    elif controller == "max_pressure":
        m = multi.run_max_pressure(MultiSignalEnv(**common))
    elif controller == "dqn":
        from agent.dqn import GreedyPolicy
        model = Path(model or ROOT / "models" / f"{site_name}_dqn.keras")
        policy = _policies.get(model) or _policies.setdefault(model, GreedyPolicy(model))
        env = MultiSignalEnv(**common)
        obs, masks, done = env.reset(), env.masks(), False
        while not done:
            obs, _, done, _ = env.step(policy.act_batch(obs, masks))
        m = env.metrics()
    elif controller == "dqn_tuned_actuated":
        from agent.dqn import GreedyPolicy
        tuner = Path(tuner_model or ROOT / "models" / f"{site_name}_tuner.keras")
        policy = _policies.get(tuner) or _policies.setdefault(tuner, GreedyPolicy(tuner))
        add = multi.write_actuated_presets(sig, workdir / "presets.add.xml", tuner_presets)
        env = MultiSignalEnv(mode="tune", additional_files=[add], delta_t=tuner_delta_t, **common)
        obs, masks, done = env.reset(), env.masks(), False
        while not done:
            obs, _, done, _ = env.step(policy.act_batch(obs, masks))
        choices = np.bincount(env.chosen, minlength=len(multi.PRESET_NAMES)) / max(1, len(env.chosen))
        m = env.metrics()
        return {"scenario": scenario, "controller": controller, "seed": seed, **m.as_row(),
                **{f"preset_{n}": round(float(c), 3) for n, c in zip(multi.PRESET_NAMES, choices)}}
    else:
        raise ValueError(controller)
    return {"scenario": scenario, "controller": controller, "seed": seed, **m.as_row()}


def write_report(site_name: str, rows: list[dict], seeds: int, name: str) -> Path:
    site = MULTI_SITES[site_name]
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scenario"], r["controller"])].append(r)
    lines = [f"# Controller comparison: {site_name}", "", site.description, "",
             f"Mean over {seeds} seed(s) (each seed samples new routes from the counts). Delay is SUMO `timeLoss` per",
             "completed trip. Unfinished = vehicles still in the network or waiting to enter 15 minutes after demand ends,",
             "so compare delay together with vehicles served. Worst entry = the entry point whose vehicles wait longest.", ""]
    for sc_name, sc in site.scenarios.items():
        if not any(k[0] == sc_name for k in grouped):
            continue
        lines += [f"## {sc_name}", "", sc.description, "",
                  "| Controller | " + " | ".join(h for _, h in COLUMNS) + " |", "| --- |" + " ---: |" * len(COLUMNS)]
        for ctrl in CONTROLLERS:
            runs = grouped.get((sc_name, ctrl))
            if runs:
                cells = [f"{np.mean([r[k] for r in runs]):.0f}" if k in ("vehicles_completed", "vehicles_unfinished", "teleports")
                         else f"{np.mean([r[k] for r in runs]):.1f}" for k, _ in COLUMNS]
                lines.append(f"| {ctrl} | " + " | ".join(cells) + " |")
        lines.append("")
    path = RESULTS / f"{name}.md"
    path.write_text("\n".join(lines))
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="belleview_corridor", choices=list(MULTI_SITES))
    p.add_argument("--scenarios", nargs="+")
    p.add_argument("--controllers", nargs="+", default=["fixed_time", "actuated", "max_pressure"], choices=list(CONTROLLERS))
    p.add_argument("--model", type=Path)
    p.add_argument("--tuner-model", type=Path)
    p.add_argument("--tuner-delta-t", type=int, default=60)
    p.add_argument("--tuner-presets", default="mild", choices=["wide", "mild"])
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()
    scenarios = args.scenarios or list(MULTI_SITES[args.site].scenarios)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in scenarios:
            for ctrl in args.controllers:
                for seed in range(args.seeds):
                    r = run_one(args.site, ctrl, sc, seed, Path(tmp), args.model, args.tuner_model, args.tuner_delta_t, args.tuner_presets)
                    rows.append(r)
                    print(f"{sc} {ctrl:13s} seed {seed}: delay {r['mean_delay']:6.1f} s, worst entry {r['worst_entry_delay']:6.1f} s, "
                          f"served {r['vehicles_completed']}, unfinished {r['vehicles_unfinished']}", flush=True)
    name = f"{args.site}_{'comparison' if any(c.startswith('dqn') for c in args.controllers) else 'baselines'}"
    print("Wrote", write_report(args.site, rows, args.seeds, name))


if __name__ == "__main__":
    main()
