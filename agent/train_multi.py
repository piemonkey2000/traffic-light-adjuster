"""Train one shared DQN that controls every signal of a multi-signal site.

    python -m agent.train_multi --site belleview_corridor --episodes 40
    python -m agent.train_multi --mode tune --delta-t 30 --episodes 40   # agent tunes actuated control

All signals use the same network (parameter sharing); the observation tells it
which signal it is controlling and what the neighbouring blocks look like.
Every signal's experience goes into one replay buffer, so a single episode
gives 8x the training data of a one-signal episode. Each signal is rewarded
for its own queues (plus the long-wait penalty), which in practice also keeps
the blocks between signals from filling up.

Each episode samples fresh routes from the counts (new seed) with demand
scaled by a random factor. Every `--eval-every` episodes the greedy policy is
scored on all scenarios and the best is kept (score = mean delay + 0.5 x
worst-entry delay + 0.1 s per unfinished vehicle).
"""
from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path

import numpy as np

from agent.dqn import DQNAgent, DQNConfig
from sim.multi_env import MAX_STAGES, MultiSignalEnv
from sim.sites import MULTI_SITES

ROOT = Path(__file__).resolve().parent.parent
VALIDATION_SEED = 500


def run_episode(env: MultiSignalEnv, agent: DQNAgent, learn: bool):
    obs, masks, done, total, losses = env.reset(), env.masks(), False, 0.0, []
    while not done:
        actions = agent.act_batch(obs, masks, greedy=not learn)
        next_obs, rewards, done, _ = env.step(actions)
        if learn:
            for k in range(env.num_signals):
                loss = agent.observe(obs[k], actions[k], rewards[k], next_obs[k], done, masks[k])
                if loss is not None:
                    losses.append(loss)
        obs, total = next_obs, total + float(rewards.sum())
    return total, float(np.mean(losses)) if losses else float("nan")


def score(m) -> float:
    return m.mean_delay + 0.5 * m.worst_entry_delay + 0.1 * m.vehicles_unfinished


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="belleview_corridor", choices=list(MULTI_SITES))
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--out", type=Path)
    p.add_argument("--scale-min", type=float, default=0.8)
    p.add_argument("--scale-max", type=float, default=1.05)
    p.add_argument("--epsilon-decay-steps", type=int, default=150_000)
    p.add_argument("--train-every", type=int, default=4, help="learning steps happen every N stored transitions")
    p.add_argument("--neighbor-weight", type=float, default=0.0,
                   help="share of neighbouring signals' rewards added to each signal's own (cooperation)")
    p.add_argument("--mode", default="agent", choices=["agent", "tune"],
                   help="agent: pick green stages directly; tune: pick actuated min/max-green presets")
    p.add_argument("--delta-t", type=int, default=5, help="seconds between decisions (30 suits --mode tune)")
    p.add_argument("--presets", default="wide", choices=["wide", "mild"], help="preset set for --mode tune")
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    site = MULTI_SITES[args.site]
    out = args.out or ROOT / "models" / (f"{args.site}_dqn.keras" if args.mode == "agent" else f"{args.site}_tuner.keras")
    out.parent.mkdir(parents=True, exist_ok=True)

    net = site.build()
    rng = np.random.default_rng(args.seed)
    names = list(site.scenarios)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        val_routes = {n: site.scenarios[n].write(tmp / f"val_{n}.rou.xml", seed=VALIDATION_SEED) for n in names}
        mode_kw = dict(mode=args.mode, delta_t=args.delta_t)
        if args.mode == "tune":
            from baselines.multi import write_actuated_presets
            mode_kw["additional_files"] = [write_actuated_presets(site.signals(net), tmp / "presets.add.xml", args.presets)]
        probe = MultiSignalEnv(val_routes[names[0]], net, site.signals(net), **mode_kw)
        agent = DQNAgent(probe.obs_dim, probe.num_actions,
                         DQNConfig(epsilon_decay_steps=args.epsilon_decay_steps, buffer_size=300_000,
                                   train_every=args.train_every, learning_starts=args.learning_starts), seed=args.seed)
        best = float("inf")
        with open(out.with_suffix(".log.csv"), "w", newline="") as logf:
            log = csv.writer(logf)
            log.writerow(["episode", "scenario", "scale", "return", "mean_delay", "worst_entry_delay", "unfinished",
                          "loss", "epsilon", "validation_delay", "validation_worst_entry", "validation_unfinished", "seconds"])
            for ep in range(1, args.episodes + 1):
                t0 = time.time()
                name = names[rng.integers(len(names))]
                scale = float(rng.uniform(args.scale_min, args.scale_max))
                routes = site.scenarios[name].write(tmp / "train.rou.xml", seed=1000 + ep, scale=scale)
                env = MultiSignalEnv(routes, net, site.signals(net), seed=1000 + ep, neighbor_weight=args.neighbor_weight,
                                     **mode_kw)
                ret, loss = run_episode(env, agent, learn=True)
                m = env.metrics()
                val = None
                if ep % args.eval_every == 0 or ep == args.episodes:
                    vm = []
                    for n in names:
                        venv = MultiSignalEnv(val_routes[n], net, site.signals(net), seed=VALIDATION_SEED, **mode_kw)
                        run_episode(venv, agent, learn=False)
                        vm.append(venv.metrics())
                    val = (np.mean([x.mean_delay for x in vm]), np.mean([x.worst_entry_delay for x in vm]),
                           np.mean([x.vehicles_unfinished for x in vm]))
                    sc = float(np.mean([score(x) for x in vm]))
                    if sc < best:
                        best = sc
                        agent.save(out)
                log.writerow([ep, name, f"{scale:.2f}", f"{ret:.0f}", f"{m.mean_delay:.1f}", f"{m.worst_entry_delay:.1f}",
                              m.vehicles_unfinished, f"{loss:.4f}", f"{agent.epsilon:.3f}",
                              *(("", "", "") if val is None else (f"{val[0]:.1f}", f"{val[1]:.1f}", f"{val[2]:.0f}")),
                              f"{time.time() - t0:.0f}"])
                logf.flush()
                print(f"ep {ep:3d} {name} x{scale:.2f} delay {m.mean_delay:6.1f} s, worst entry {m.worst_entry_delay:6.1f} s, "
                      f"unfinished {m.vehicles_unfinished:5d}, eps {agent.epsilon:.2f}, {time.time() - t0:.0f}s"
                      + ("" if val is None else f" | validation delay {val[0]:.1f} s, worst {val[1]:.1f} s, "
                                                 f"unfinished {val[2]:.0f} (best score {best:.1f})"), flush=True)
    print(f"\nBest model (validation score {best:.1f}) saved to {out}")


if __name__ == "__main__":
    main()
