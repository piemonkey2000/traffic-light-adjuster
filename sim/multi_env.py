"""Environment for a network with several signals, one agent decision per signal.

Modes:
* "agent": the agent picks each signal's next green stage every `delta_t` s (through `SafetyLayer`).
* "program": SUMO runs fixed programs (`program_ids`), no agent.
* "tune": SUMO's actuated control runs every signal; every `delta_t` s the agent picks, per
  signal, which preset of min/max greens the actuated controller uses (programs "p0".."pN",
  see `baselines.multi.write_actuated_presets`). Gap-out, yellow and all-red stay with SUMO.

Every `delta_t` seconds each signal receives an action (the green stage it
wants next), applied through its own `SafetyLayer`. Observations have the same
layout at every signal so one shared network can control all of them:

* per approach leg (N, E, S, W) and turn (L, T, R): stopped and total
  vehicles on the lanes serving it, as a share of those lanes' capacity (24)
* stopped vehicles on each exit leg's lanes, as a share of capacity (4):
  this shows a signal when the next block is filling up
* current stage (one-hot, padded to `MAX_STAGES`) and time in green (5)
* which signal this is (one-hot over the network's signals)

Signals with fewer than `MAX_STAGES` stages get an action mask.
"""
from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sumolib

from control.safety import SafetyLayer
from sim import network

MAX_STAGES = 4
LEGS = ("N", "E", "S", "W")
TURNS = ("L", "T", "R")


@dataclass
class NetworkMetrics:
    vehicles_completed: int = 0
    vehicles_unfinished: int = 0
    mean_delay: float = 0.0
    p95_delay: float = 0.0
    mean_wait: float = 0.0
    worst_entry_delay: float = 0.0  # mean delay of the worst-served entry point (with >= 50 trips)
    worst_entry: str = ""
    mean_queue: float = 0.0
    max_queue: int = 0
    teleports: int = 0
    entry_delay: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "entry_delay"}


@dataclass
class SignalInfo:
    tls_id: str
    greens: list[str]
    link_legs: list[tuple[str, str]]  # (approach leg, turn) per link
    links: list[tuple[str, str]]  # (in lane, out lane) per link
    group_lanes: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    exit_lanes: dict[str, list[str]] = field(default_factory=dict)
    in_lanes: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.in_lanes = list(dict.fromkeys(i for i, _ in self.links))
        for (leg, turn), (i, o) in zip(self.link_legs, self.links):
            self.group_lanes.setdefault((leg, turn), [])
            if i not in self.group_lanes[(leg, turn)]:
                self.group_lanes[(leg, turn)].append(i)
            out_leg = _out_leg(leg, turn)
            self.exit_lanes.setdefault(out_leg, [])
            if o not in self.exit_lanes[out_leg]:
                self.exit_lanes[out_leg].append(o)


def _out_leg(leg: str, turn: str) -> str:
    return {"W": {"R": "S", "T": "E", "L": "N"}, "E": {"R": "N", "T": "W", "L": "S"},
            "N": {"R": "W", "T": "S", "L": "E"}, "S": {"R": "E", "T": "N", "L": "W"}}[leg][turn]


class MultiSignalEnv:
    def __init__(self, route_file: Path, net_file: Path, signals: list[SignalInfo], mode: str = "agent",
                 additional_files: list[Path] | None = None, program_ids: dict[str, str] | None = None,
                 delta_t: int = 5, demand_seconds: int = 7200, drain_seconds: int = 900, min_green: int = 7,
                 seed: int = 0, gui: bool = False, reward_fn: str = "queue_fair", use_libsumo: bool = True,
                 neighbor_weight: float = 0.0, max_green: int | None = 90):
        self.route_file, self.net_file = Path(route_file), Path(net_file)
        self.signals, self.mode = signals, mode
        self.additional_files = [Path(p) for p in additional_files or []]
        self.program_ids = program_ids or {}
        self.delta_t, self.demand_seconds = delta_t, demand_seconds
        self.end_time = demand_seconds + drain_seconds
        self.min_green, self.seed, self.gui, self.reward_fn = min_green, seed, gui, reward_fn
        self.use_libsumo = use_libsumo and not gui
        # Cooperative reward: each signal also gets this share of its neighbours' rewards (signals are
        # listed in corridor order, so neighbours are the previous and next entries).
        self.neighbor_weight = neighbor_weight
        self.max_green = max_green
        self.conn = None

    @property
    def num_signals(self) -> int:
        return len(self.signals)

    @property
    def num_presets(self) -> int:
        return 4

    @property
    def num_actions(self) -> int:
        return self.num_presets if self.mode == "tune" else MAX_STAGES

    @property
    def obs_dim(self) -> int:
        extra = self.num_presets if self.mode == "tune" else 0  # current preset, one-hot
        return len(LEGS) * len(TURNS) * 2 + len(LEGS) + MAX_STAGES + 1 + self.num_signals + extra

    def masks(self) -> np.ndarray:
        if self.mode == "tune":
            return np.ones((self.num_signals, self.num_presets), np.float32)
        m = np.zeros((self.num_signals, MAX_STAGES), np.float32)
        for k, s in enumerate(self.signals):
            m[k, : len(s.greens)] = 1.0
        return m

    # ----- lifecycle -------------------------------------------------------
    def reset(self) -> np.ndarray:
        self.close()
        self._tmp = tempfile.TemporaryDirectory()
        self.tripinfo = Path(self._tmp.name) / "tripinfo.xml"
        cmd = [sumolib.checkBinary("sumo-gui" if self.gui else "sumo"), "-n", str(self.net_file),
               "-r", str(self.route_file), "--seed", str(self.seed), "--tripinfo-output", str(self.tripinfo),
               "--time-to-teleport", "300", "--no-step-log", "true", "--no-warnings", "true",
               "--duration-log.disable", "true", "--ignore-junction-blocker", "15"]
        if self.additional_files:
            cmd += ["-a", ",".join(str(p) for p in self.additional_files)]
        if self.use_libsumo:
            import libsumo as conn
            conn.start(cmd)
        else:
            import traci
            label = f"multi{id(self)}"
            traci.start(cmd, label=label)
            conn = traci.getConnection(label)
        self.conn = conn
        lanes = {l for s in self.signals for l in s.in_lanes} | {l for s in self.signals for v in s.exit_lanes.values() for l in v}
        self.capacity = {l: max(1.0, conn.lane.getLength(l) / 7.5) for l in lanes}
        self.all_in_lanes = sorted({l for s in self.signals for l in s.in_lanes})
        self.queues: list[int] = []
        self.signal_queues: list[np.ndarray] = []
        self.teleports = 0
        self.chosen: list[int] = []
        if self.mode == "program":
            for tid, pid in self.program_ids.items():
                conn.trafficlight.setProgram(tid, pid)
        elif self.mode == "tune":
            for s in self.signals:
                conn.trafficlight.setProgram(s.tls_id, "p0")
        else:
            self.safety = [SafetyLayer(s.greens, min_green=self.min_green, yellow_time=network.YELLOW_TIME,
                                       all_red_time=network.ALL_RED_TIME, max_green=self.max_green)
                           for s in self.signals]
            for s, layer in zip(self.signals, self.safety):
                conn.trafficlight.setRedYellowGreenState(s.tls_id, s.greens[layer.current])
        return self.observation()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    @property
    def done(self) -> bool:
        t = self.conn.simulation.getTime()
        return t >= self.end_time or (t >= self.demand_seconds and self.conn.simulation.getMinExpectedNumber() == 0)

    # ----- stepping --------------------------------------------------------
    def _sim_second(self) -> None:
        if self.mode == "agent":
            for s, layer in zip(self.signals, self.safety):
                state = layer.tick()
                self.conn.trafficlight.setRedYellowGreenState(s.tls_id, state)
        self.conn.simulationStep()
        self.teleports += self.conn.simulation.getStartingTeleportNumber()
        halt = {l: self.conn.lane.getLastStepHaltingNumber(l) for l in self.all_in_lanes}
        self.queues.append(sum(halt.values()))
        self.signal_queues.append(np.array([sum(halt[l] for l in s.in_lanes) for s in self.signals], np.float32))

    def step(self, actions):
        assert self.mode in ("agent", "tune")
        if self.mode == "tune":
            for s, a in zip(self.signals, actions):
                pid = f"p{int(a)}"
                if self.conn.trafficlight.getProgram(s.tls_id) != pid:
                    self.conn.trafficlight.setProgram(s.tls_id, pid)
                self.chosen.append(int(a))
        else:
            for k, (layer, a) in enumerate(zip(self.safety, actions)):
                layer.request(int(a) % len(self.signals[k].greens))
        for _ in range(self.delta_t):
            self._sim_second()
            if self.done:
                break
        return self.observation(), self.rewards(), self.done, {}

    def run_program(self) -> NetworkMetrics:
        assert self.mode == "program"
        while not self.done:
            self._sim_second()
        return self.metrics()

    # ----- observation / reward -------------------------------------------
    def observation(self) -> np.ndarray:
        obs = np.zeros((self.num_signals, self.obs_dim), np.float32)
        lane = self.conn.lane
        cache_h, cache_n = {}, {}

        def h(l):
            if l not in cache_h:
                cache_h[l] = lane.getLastStepHaltingNumber(l)
            return cache_h[l]

        def n(l):
            if l not in cache_n:
                cache_n[l] = lane.getLastStepVehicleNumber(l)
            return cache_n[l]

        for k, s in enumerate(self.signals):
            f = []
            for leg in LEGS:
                for turn in TURNS:
                    ls = s.group_lanes.get((leg, turn), [])
                    cap = sum(self.capacity[l] for l in ls) or 1.0
                    f += [sum(h(l) for l in ls) / cap, sum(n(l) for l in ls) / cap]
            for leg in LEGS:
                ls = s.exit_lanes.get(leg, [])
                cap = sum(self.capacity[l] for l in ls) or 1.0
                f.append(sum(h(l) for l in ls) / cap)
            stage = np.zeros(MAX_STAGES)
            green_time = 0.0
            extra = []
            if self.mode == "agent":
                stage[self.safety[k].current] = 1.0
                green_time = min(self.safety[k].time_in_green / 60.0, 1.0)
            else:
                tl = self.conn.trafficlight
                stage[min(tl.getPhase(s.tls_id) // 3, MAX_STAGES - 1)] = 1.0
                green_time = min(tl.getSpentDuration(s.tls_id) / 60.0, 1.0)
                if self.mode == "tune":
                    extra = np.zeros(self.num_presets)
                    extra[int(tl.getProgram(s.tls_id)[1:])] = 1.0
            ident = np.zeros(self.num_signals)
            ident[k] = 1.0
            obs[k] = np.concatenate([f, stage, [green_time], ident, extra])
        return obs

    def longest_wait(self, s: SignalInfo) -> float:
        waits = [0.0]
        for l in s.in_lanes:
            ids = self.conn.lane.getLastStepVehicleIDs(l)
            if ids:
                waits.append(self.conn.vehicle.getWaitingTime(ids[-1]))
        return max(waits)

    def rewards(self) -> np.ndarray:
        recent = np.mean(self.signal_queues[-self.delta_t:], axis=0) if self.signal_queues else np.zeros(self.num_signals)
        r = -recent / 10.0
        if self.reward_fn == "queue_fair":
            r = r - np.array([max(0.0, self.longest_wait(s) - 90.0) / 30.0 for s in self.signals])
        if self.neighbor_weight:
            padded = np.concatenate([[0.0], r, [0.0]])
            r = r + self.neighbor_weight * (padded[:-2] + padded[2:])
        return r.astype(np.float32)

    def lane_queue(self, lane: str) -> int:
        return self.conn.lane.getLastStepHaltingNumber(lane)

    # ----- metrics ---------------------------------------------------------
    def metrics(self) -> NetworkMetrics:
        unfinished = self.conn.simulation.getMinExpectedNumber()
        self.close()
        trips = ET.parse(self.tripinfo).getroot().findall("tripinfo")
        m = NetworkMetrics(vehicles_completed=len(trips), vehicles_unfinished=unfinished, teleports=self.teleports)
        if trips:
            delay = np.array([float(t.get("timeLoss")) for t in trips])
            m.mean_delay = float(delay.mean())
            m.p95_delay = float(np.percentile(delay, 95))
            m.mean_wait = float(np.mean([float(t.get("waitingTime")) for t in trips]))
            by_entry: dict[str, list[float]] = {}
            for t, d in zip(trips, delay):
                by_entry.setdefault(t.get("departLane").rsplit("_", 1)[0], []).append(d)
            m.entry_delay = {e: float(np.mean(v)) for e, v in sorted(by_entry.items()) if len(v) >= 50}
            if m.entry_delay:
                m.worst_entry = max(m.entry_delay, key=m.entry_delay.get)
                m.worst_entry_delay = m.entry_delay[m.worst_entry]
        if self.queues:
            m.mean_queue = float(np.mean(self.queues))
            m.max_queue = int(max(self.queues))
        self._tmp.cleanup()
        return m
