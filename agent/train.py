"""Train the DQN timing agent in SUMO.

    python -m agent.train                       # default: 80 episodes, ~25 min on 4 CPU cores
    python -m agent.train --episodes 10 --out models/smoke.keras

Each episode picks a random scenario, scales its demand by a random factor
(0.7 to 1.3) and uses a fresh random seed, so the agent sees many different
days. Every `--eval-every` episodes the greedy policy is checked on all four
scenarios (held-out seed) and the best model so far is saved.
"""
from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path

import numpy as np

from agent.dqn import DQNAgent, DQNConfig
from sim import network
from sim.env import TrafficSignalEnv
from sim.scenarios import SCENARIOS, write_routes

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


def validate(agent: DQNAgent, workdir: Path, net: Path) -> float:
    delays = []
    for name, sc in SCENARIOS.items():
        routes = write_routes(sc, workdir / f"val_{name}.rou.xml")
        env = TrafficSignalEnv(routes, net, seed=VALIDATION_SEED)
        run_episode(env, agent, learn=False)
        delays.append(env.metrics().mean_delay)
    return float(np.mean(delays))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "models" / "dqn.keras")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    net = network.build_network()
    rng = np.random.default_rng(args.seed)
    probe = TrafficSignalEnv(write_routes(SCENARIOS["balanced_offpeak"], Path(tempfile.mkdtemp()) / "p.rou.xml", end=10), net)
    obs_dim = probe.reset().shape[0]
    probe.close()
    agent = DQNAgent(obs_dim, probe.num_actions, DQNConfig(), seed=args.seed)

    log_path = args.out.with_suffix(".log.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    names = list(SCENARIOS)
    with tempfile.TemporaryDirectory() as tmp, open(log_path, "w", newline="") as logf:
        log = csv.writer(logf)
        log.writerow(["episode", "scenario", "scale", "return", "mean_delay", "loss", "epsilon", "validation_delay", "seconds"])
        for ep in range(1, args.episodes + 1):
            t0 = time.time()
            name = names[rng.integers(len(names))]
            scale = float(rng.uniform(0.7, 1.3))
            routes = write_routes(SCENARIOS[name], Path(tmp) / "train.rou.xml", scale=scale)
            env = TrafficSignalEnv(routes, net, seed=1000 + ep)
            ret, loss = run_episode(env, agent, learn=True)
            delay = env.metrics().mean_delay
            val = ""
            if ep % args.eval_every == 0 or ep == args.episodes:
                val = validate(agent, Path(tmp), net)
                if val < best:
                    best = val
                    agent.save(args.out)
            log.writerow([ep, name, f"{scale:.2f}", f"{ret:.1f}", f"{delay:.1f}", f"{loss:.4f}",
                          f"{agent.epsilon:.3f}", f"{val:.1f}" if val != "" else "", f"{time.time() - t0:.0f}"])
            logf.flush()
            print(f"ep {ep:3d} {name:17s} x{scale:.2f}  return {ret:8.1f}  delay {delay:5.1f} s  "
                  f"eps {agent.epsilon:.2f}" + (f"  validation delay {val:5.1f} s (best {best:5.1f})" if val != "" else ""),
                  flush=True)
    print(f"\nBest model (validation delay {best:.1f} s) saved to {args.out}")


if __name__ == "__main__":
    main()
