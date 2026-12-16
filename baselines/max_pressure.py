"""Max-pressure controller.

Every decision it picks the green phase with the largest "pressure": the sum,
over the movements that phase serves, of queued vehicles upstream minus
vehicles queued downstream. It is simple, has no parameters to train, and is
a strong reference point from the research literature. It drives the
intersection through the same `step(action)` interface the RL agent will use.
"""
from __future__ import annotations

from sim.env import TrafficSignalEnv


def choose(env: TrafficSignalEnv) -> int:
    best, best_p = env.safety.current, float("-inf")
    for idx, state in enumerate(env.greens):
        p = sum(
            env.lane_queue(in_lane) - env.lane_queue(out_lane)
            for i, (in_lane, out_lane) in enumerate(env.links)
            if state[i] == "G"
        )
        if p > best_p:
            best, best_p = idx, p
    return best


def run(env: TrafficSignalEnv):
    env.reset()
    done = False
    while not done:
        _, _, done, _ = env.step(choose(env))
    return env.metrics()
