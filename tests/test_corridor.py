"""The Belleview corridor builds, its demand matches the counts, and a controller runs on it."""
import re

import numpy as np

from baselines import multi
from sim.multi_env import MultiSignalEnv
from sim.sites import belleview_corridor as bc


def test_every_signal_link_gets_green():
    net = bc.build_network(force=True)
    for s in bc.signals(net):
        assert 2 <= len(s.greens) <= 4
        assert all(any(g[k] == "G" for g in s.greens) for k in range(len(s.links)))


def test_routes_cover_most_of_the_counts(tmp_path):
    path = bc.SCENARIOS["am_peak_2012"].write(tmp_path / "am.rou.xml", seed=0, end=900)
    vehicles = len(re.findall("<vehicle ", path.read_text()))
    # The busiest intersection alone counted ~1,200 vehicles in the first 15 minutes; the corridor has more.
    assert vehicles > 1500


def test_actuated_runs_short(tmp_path):
    net = bc.build_network()
    sig = bc.signals(net)
    routes = bc.SCENARIOS["am_peak_2012"].write(tmp_path / "am.rou.xml", seed=0, end=300)
    add = multi.write_actuated(sig, tmp_path / "act.add.xml")
    env = MultiSignalEnv(routes, net, sig, mode="program", additional_files=[add],
                         program_ids={s.tls_id: "actuated" for s in sig}, demand_seconds=300, drain_seconds=300,
                         use_libsumo=False)
    env.reset()
    m = env.run_program()
    assert m.vehicles_completed > 300
    assert np.isfinite(m.mean_delay)


def test_tune_mode_standard_preset_matches_plain_actuated(tmp_path):
    """Always choosing the "standard" preset must reproduce the plain actuated baseline exactly."""
    net = bc.build_network()
    routes = bc.SCENARIOS["am_peak_2012"].write(tmp_path / "am.rou.xml", seed=0, end=300)
    kw = dict(demand_seconds=300, drain_seconds=300, use_libsumo=False)
    act = multi.write_actuated(bc.signals(net), tmp_path / "act.add.xml")
    plain = MultiSignalEnv(routes, net, bc.signals(net), mode="program", additional_files=[act],
                           program_ids={t: "actuated" for t in bc.TLS_IDS}, **kw)
    plain.reset()
    a = plain.run_program()
    presets = multi.write_actuated_presets(bc.signals(net), tmp_path / "p.add.xml", "mild")
    tuned = MultiSignalEnv(routes, net, bc.signals(net), mode="tune", additional_files=[presets], delta_t=60, **kw)
    obs, done = tuned.reset(), False
    assert obs.shape == (8, tuned.obs_dim)
    while not done:
        _, _, done, _ = tuned.step([0] * 8)
    b = tuned.metrics()
    assert (a.vehicles_completed, round(a.mean_delay, 6)) == (b.vehicles_completed, round(b.mean_delay, 6))
