"""Fast end-to-end checks: every controller runs a 5 minute scenario and serves traffic."""
from pathlib import Path

import pytest

from control.safety import SafetyLayer, all_red_state, yellow_state
from experiments.run_baselines import CONTROLLERS, run_one


def test_transition_states():
    a, b = "GGgr", "rrGG"
    assert yellow_state(a, b) == "yygr"
    assert all_red_state(a, b) == "rrgr"


def test_safety_layer_enforces_min_green_and_clearance():
    s = SafetyLayer(["Gr", "rG"], min_green=7, yellow_time=3, all_red_time=2)
    assert not s.request(1)  # min green not reached
    shown = [s.tick() for _ in range(7)]
    assert shown == ["Gr"] * 7
    assert s.request(1)
    shown = [s.tick() for _ in range(6)]
    assert shown == ["yr"] * 3 + ["rr"] * 2 + ["rG"]
    assert s.current == 1


@pytest.mark.parametrize("controller", [c for c in CONTROLLERS if c != "dqn"])
def test_controller_runs(controller, tmp_path: Path):
    row = run_one(controller, "balanced_offpeak", seed=0, workdir=tmp_path, demand_seconds=300)
    assert row["vehicles_completed"] > 100
    assert row["vehicles_unfinished"] == 0
    assert 0 < row["mean_delay"] < 120


def test_safety_layer_max_green_forces_a_change():
    s = SafetyLayer(["Gr", "rG"], min_green=2, yellow_time=1, all_red_time=1, max_green=5)
    shown = [s.tick() for _ in range(8)]
    assert shown == ["Gr"] * 5 + ["yr", "rr", "rG"]
