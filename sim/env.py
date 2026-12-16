"""TraCI environment for one signalised intersection.

Two ways to run it:

* `mode="agent"`: a controller calls `step(action)` every `delta_t` seconds,
  where `action` is the index of the green phase it wants. Signal changes go
  through `control.safety.SafetyLayer`. This is the interface the RL agent
  (milestone 2) and the max-pressure baseline use.
* `mode="program"`: SUMO runs a signal program loaded from an additional file
  (fixed-time or actuated baselines). Call `run_program()`.

Both modes collect the same metrics, so every controller is compared fairly.
"""
from __future__ import annotations

import itertools
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sumolib
import traci

from control.safety import SafetyLayer
from sim import network

_labels = itertools.count()


@dataclass
class EpisodeMetrics:
    """Results for one simulated episode. Delays are SUMO `timeLoss`: seconds lost vs. free flow."""
    vehicles_completed: int = 0
    vehicles_unfinished: int = 0
    mean_delay: float = 0.0
    p95_delay: float = 0.0
    mean_wait: float = 0.0
    worst_approach_delay: float = 0.0
    approach_delay: dict[str, float] = field(default_factory=dict)
    mean_queue: float = 0.0
    max_queue: int = 0
    teleports: int = 0  # vehicles SUMO removed after being stuck 300 s (a sign of gridlock)

    def as_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if k != "approach_delay"}
        row.update({f"delay_{a}": d for a, d in self.approach_delay.items()})
        return row


class TrafficSignalEnv:
    def __init__(
        self,
        route_file: Path,
        net_file: Path | None = None,
        mode: str = "agent",
        additional_files: list[Path] | None = None,
        program_id: str | None = None,
        delta_t: int = 5,
        demand_seconds: int = 3600,
        drain_seconds: int = 900,
        min_green: int = 7,
        seed: int = 0,
        gui: bool = False,
        reward_fn: str = "queue",
    ):
        if mode not in ("agent", "program"):
            raise ValueError(mode)
        self.net_file = Path(net_file or network.build_network())
        self.route_file = Path(route_file)
        self.mode = mode
        self.additional_files = [Path(p) for p in additional_files or []]
        self.program_id = program_id
        self.delta_t = delta_t
        self.demand_seconds = demand_seconds
        self.end_time = demand_seconds + drain_seconds
        self.min_green = min_green
        self.seed = seed
        self.gui = gui
        if reward_fn not in ("queue", "queue_fair", "wait"):
            raise ValueError(reward_fn)
        self.reward_fn = reward_fn

        self.greens = network.green_states(self.net_file)
        self.links = network.link_lanes(self.net_file)
        self.in_lanes = list(dict.fromkeys(i for i, _ in self.links))
        self.out_lanes = list(dict.fromkeys(o for _, o in self.links))
        self.conn = None
        self._tmp = None

    # ----- lifecycle -------------------------------------------------------
    def reset(self) -> np.ndarray:
        self.close()
        self._tmp = tempfile.TemporaryDirectory()
        self.tripinfo = Path(self._tmp.name) / "tripinfo.xml"
        cmd = [
            sumolib.checkBinary("sumo-gui" if self.gui else "sumo"),
            "-n", str(self.net_file),
            "-r", str(self.route_file),
            "--seed", str(self.seed),
            "--tripinfo-output", str(self.tripinfo),
            "--time-to-teleport", "300",
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--duration-log.disable", "true",
        ]
        if self.additional_files:
            cmd += ["-a", ",".join(str(p) for p in self.additional_files)]
        label = f"tla{next(_labels)}"
        traci.start(cmd, label=label)
        self.conn = traci.getConnection(label)
        self.lane_capacity = {
            l: max(1.0, self.conn.lane.getLength(l) / 7.5) for l in self.in_lanes
        }
        self.queues: list[int] = []
        self.teleports = 0
        if self.mode == "program" and self.program_id:
            self.conn.trafficlight.setProgram(network.TLS_ID, self.program_id)
        if self.mode == "agent":
            self.safety = SafetyLayer(self.greens, min_green=self.min_green,
                                      yellow_time=network.YELLOW_TIME,
                                      all_red_time=network.ALL_RED_TIME)
            self.conn.trafficlight.setRedYellowGreenState(network.TLS_ID, self.greens[0])
        self._last_wait = 0.0
        return self.observation()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    @property
    def done(self) -> bool:
        t = self.conn.simulation.getTime()
        if t >= self.end_time:
            return True
        return t >= self.demand_seconds and self.conn.simulation.getMinExpectedNumber() == 0

    # ----- stepping --------------------------------------------------------
    def _sim_second(self, state: str | None = None) -> None:
        if state is not None:
            self.conn.trafficlight.setRedYellowGreenState(network.TLS_ID, state)
        self.conn.simulationStep()
        self.teleports += self.conn.simulation.getStartingTeleportNumber()
        self.queues.append(sum(self.conn.lane.getLastStepHaltingNumber(l) for l in self.in_lanes))

    def step(self, action: int):
        """Request green phase `action`, then advance `delta_t` seconds.

        Returns (observation, reward, done, info).
        """
        assert self.mode == "agent"
        self.safety.request(int(action))
        for _ in range(self.delta_t):
            self._sim_second(self.safety.tick())
            if self.done:
                break
        return self.observation(), self.reward(), self.done, {}

    def run_program(self) -> EpisodeMetrics:
        assert self.mode == "program"
        while not self.done:
            self._sim_second()
        return self.metrics()

    # ----- observation / reward (used by the RL agent in milestone 2) ------
    @property
    def num_actions(self) -> int:
        return len(self.greens)

    def observation(self) -> np.ndarray:
        phase = np.zeros(len(self.greens), dtype=np.float32)
        green_time = 0.0
        if self.mode == "agent":
            phase[self.safety.current] = 1.0
            green_time = min(self.safety.time_in_green / 60.0, 1.0)
        halting = [self.conn.lane.getLastStepHaltingNumber(l) / self.lane_capacity[l] for l in self.in_lanes]
        count = [self.conn.lane.getLastStepVehicleNumber(l) / self.lane_capacity[l] for l in self.in_lanes]
        return np.concatenate([phase, [green_time], halting, count]).astype(np.float32)

    def total_waiting(self) -> float:
        return sum(self.conn.lane.getWaitingTime(l) for l in self.in_lanes)

    def reward(self) -> float:
        """Reward for the last `delta_t` seconds (higher is better).

        "queue" (default): minus the mean number of stopped vehicles on the
        approaches, scaled by 1/10. Total delay is the queue integrated over
        time, so this directly targets delay.
        "queue_fair": as "queue", minus a penalty once any vehicle has waited
        more than 90 s, so no approach is starved to keep the busy ones moving.
        "wait": the drop in accumulated waiting time on the approaches, /100.
        """
        if self.reward_fn in ("queue", "queue_fair"):
            recent = self.queues[-self.delta_t:] or [0]
            r = -float(np.mean(recent)) / 10.0
            if self.reward_fn == "queue_fair":
                r -= max(0.0, self.longest_wait() - 90.0) / 30.0
            return r
        wait = self.total_waiting()
        r = (self._last_wait - wait) / 100.0
        self._last_wait = wait
        return r

    def longest_wait(self) -> float:
        """Longest current stop of any vehicle on the approaches (s). The first car in each lane waits longest."""
        waits = [0.0]
        for l in self.in_lanes:
            ids = self.conn.lane.getLastStepVehicleIDs(l)
            if ids:
                waits.append(self.conn.vehicle.getWaitingTime(ids[-1]))  # last in list = nearest the stop line
        return max(waits)

    def lane_queue(self, lane: str) -> int:
        return self.conn.lane.getLastStepHaltingNumber(lane)

    # ----- metrics ---------------------------------------------------------
    def metrics(self) -> EpisodeMetrics:
        unfinished = self.conn.simulation.getMinExpectedNumber()
        self.close()  # flushes tripinfo
        root = ET.parse(self.tripinfo).getroot()
        trips = root.findall("tripinfo")
        m = EpisodeMetrics(vehicles_completed=len(trips), vehicles_unfinished=unfinished,
                           teleports=self.teleports)
        if trips:
            delay = np.array([float(t.get("timeLoss")) for t in trips])
            m.mean_delay = float(delay.mean())
            m.p95_delay = float(np.percentile(delay, 95))
            m.mean_wait = float(np.mean([float(t.get("waitingTime")) for t in trips]))
            by_app: dict[str, list[float]] = {}
            for t, d in zip(trips, delay):
                by_app.setdefault(t.get("departLane").split("_")[0], []).append(d)
            m.approach_delay = {a: float(np.mean(v)) for a, v in sorted(by_app.items())}
            m.worst_approach_delay = max(m.approach_delay.values())
        if self.queues:
            m.mean_queue = float(np.mean(self.queues))
            m.max_queue = int(max(self.queues))
        self._tmp.cleanup()
        return m
