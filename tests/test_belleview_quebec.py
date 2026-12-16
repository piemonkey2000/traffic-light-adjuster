"""The Belleview & Quebec site builds, matches the counts, and runs."""
from sim import network
from sim.sites import belleview_quebec as bq
from experiments.run_baselines import run_one


def test_counts_match_published_peak_hours():
    counts = dict(bq.load_counts())
    am = sum(sum(counts[t].values()) for t in ("07:15", "07:30", "07:45", "08:00")) / 4
    pm = sum(sum(counts[t].values()) for t in ("16:45", "17:00", "17:15", "17:30")) / 4
    # Published peak-hour intersection totals minus the "other" column: 5005 - 15 and 5610 - 34.
    assert am == 4990
    assert pm == 5576


def test_network_has_four_stages_and_every_link_gets_green():
    net = bq.build_network(force=True)
    greens = network.green_states(net)
    assert len(greens) == 4
    assert all(any(g[i] == "G" for g in greens) for i in range(len(greens[0])))


def test_baseline_runs(tmp_path):
    row = run_one("actuated", "am_peak_2012", seed=0, workdir=tmp_path, demand_seconds=300, site="belleview_quebec")
    assert row["vehicles_completed"] > 300
