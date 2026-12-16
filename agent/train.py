"""Train the DQN timing agent in SUMO.

    python -m agent.train                                   # synthetic site, 80 episodes, ~25 min on 4 CPU cores
    python -m agent.train --site belleview_quebec           # Belleview & Quebec (see README for timing)
    python -m agent.train --episodes 10 --out models/smoke.keras

Each episode picks a random scenario from the site, scales its demand by a
random factor (`--scale-min` to `--scale-max`) and uses a fresh random seed,
so the agent sees many different days. Every `--eval-every` episodes the
greedy policy is checked on all the site's scenarios (held-out seed, real
demand) and the best model so far is saved. "Best" means the lowest
mean delay + 0.5 x worst-approach delay, so a policy that starves one
approach to speed up the others is not picked.
"""
from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path

import numpy as np

from agent.dqn import DQNAgent, DQNConfig
from sim.env import TrafficSignalEnv
from sim.scenarios import write_routes
from sim.sites import SITES, get_site

ROOT = Path(__file__).resolve().parent.parent
VALIDATION_SEED = 500  # never used for training (training seeds start at 1000) or the final report (0-2)


def run_episode(env: TrafficSignalEnv, agent: DQNAgent, learn: bool) -> tuple[float, float]:
    obs, done, total, losses = env.reset(), False, 0.0, []
    while not done:
        action = agent.act(obs, greedy=not learn)
        next_obs, reward, done, _ = env.step(action)
        if learn:
            loss = agent.observe(obs, action, reward, next_obs, done)
            if loss is not None:
                losses.append(loss)
        obs, total = next_obs, total + reward
    return total, float(np.mean(losses)) if losses else float("nan")


def validate(agent: DQNAgent, site, workdir: Path, net: Path, reward_fn: str) -> tuple[float, float]:
    """Mean delay and mean worst-approach delay over the site's scenarios."""
    delays, worst = [], []
    for name, sc in site.scenarios.items():
        routes = write_routes(sc, workdir / f"val_{name}.rou.xml")
        env = TrafficSignalEnv(routes, net, seed=VALIDATION_SEED, demand_seconds=sc.duration, reward_fn=reward_fn)
        run_episode(env, agent, learn=False)
        m = env.metrics()
        delays.append(m.mean_delay)
        worst.append(m.worst_approach_delay)
    return float(np.mean(delays)), float(np.mean(worst))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="synthetic", choices=list(SITES))
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--out", type=Path, help="default: models/dqn.keras (synthetic) or models/<site>_dqn.keras")
    p.add_argument("--reward", default="queue", choices=["queue", "queue_fair", "wait"])
    p.add_argument("--scale-min", type=float, default=0.7)
    p.add_argument("--scale-max", type=float, default=1.3)
    p.add_argument("--epsilon-decay-steps", type=int, default=30_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    site = get_site(args.site)
    out = args.out or ROOT / "models" / ("dqn.keras" if args.site == "synthetic" else f"{args.site}_dqn.keras")

    net = site.build()
    rng = np.random.default_rng(args.seed)
    first = next(iter(site.scenarios.values()))
    probe = TrafficSignalEnv(write_routes(first, Path(tempfile.mkdtemp()) / "p.rou.xml", end=10), net)
    obs_dim = probe.reset().shape[0]
    probe.close()
    agent = DQNAgent(obs_dim, probe.num_actions, DQNConfig(epsilon_decay_steps=args.epsilon_decay_steps), seed=args.seed)

    log_path = out.with_suffix(".log.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    names = list(site.scenarios)
    with tempfile.TemporaryDirectory() as tmp, open(log_path, "w", newline="") as logf:
        log = csv.writer(logf)
        log.writerow(["episode", "scenario", "scale", "return", "mean_delay", "worst_approach_delay", "loss",
                      "epsilon", "validation_delay", "validation_worst_approach", "seconds"])
        for ep in range(1, args.episodes + 1):
            t0 = time.time()
            name = names[rng.integers(len(names))]
            sc = site.scenarios[name]
            scale = float(rng.uniform(args.scale_min, args.scale_max))
            routes = write_routes(sc, Path(tmp) / "train.rou.xml", scale=scale)
            env = TrafficSignalEnv(routes, net, seed=1000 + ep, demand_seconds=sc.duration, reward_fn=args.reward)
            ret, loss = run_episode(env, agent, learn=True)
            m = env.metrics()
            val = worst = None
            if ep % args.eval_every == 0 or ep == args.episodes:
                val, worst = validate(agent, site, Path(tmp), net, args.reward)
                score = val + 0.5 * worst
                if score < best:
                    best = score
                    agent.save(out)
            log.writerow([ep, name, f"{scale:.2f}", f"{ret:.1f}", f"{m.mean_delay:.1f}", f"{m.worst_approach_delay:.1f}",
                          f"{loss:.4f}", f"{agent.epsilon:.3f}", "" if val is None else f"{val:.1f}",
                          "" if worst is None else f"{worst:.1f}", f"{time.time() - t0:.0f}"])
            logf.flush()
            print(f"ep {ep:3d} {name:17s} x{scale:.2f}  return {ret:9.1f}  delay {m.mean_delay:6.1f} s  "
                  f"worst {m.worst_approach_delay:6.1f} s  eps {agent.epsilon:.2f}  {time.time() - t0:4.0f}s"
                  + ("" if val is None else f"  validation delay {val:6.1f} s, worst approach {worst:6.1f} s (best score {best:6.1f})"),
                  flush=True)
    print(f"\nBest model (validation score {best:.1f}) saved to {out}")


if __name__ == "__main__":
    main()
