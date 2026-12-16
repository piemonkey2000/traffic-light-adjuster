"""E Belleview Ave & S Quebec St, Greenwood Village, Colorado.

Lane layout comes from OpenStreetMap (ways 427826740, 427826745, 427878286,
472433844 and the departing ways; turn:lanes tags read December 2026). The
OSM geometry here is a cluster of divided-road nodes that SUMO's automatic
import turns into an unusable signal layout, so the intersection is rebuilt
as a clean four-leg junction with the exact lane counts and lane uses from OSM.

Demand comes from 15-minute turning movement counts taken on Tuesday
22 May 2012 (Arapahoe County Belleview Corridor Study, Appendix A). See
`data/belleview_quebec_counts_2012.csv`.

Simplifications, to revisit:
* Approach lengths are 250 to 400 m. In reality the I-25 ramp signals are
  about 140 m east, so east-side queues interact with the interchange.
* The northbound right turn is a two-lane slip lane in reality; here it is
  signal-controlled with an overlap (green with the Belleview left turns).
* No pedestrians, no right turn on red, no U-turns. Counts are from 2012.
"""
from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import sumolib

from sim import network
from sim.scenarios import Scenario, Window

DESCRIPTION = "E Belleview Ave & S Quebec St, Greenwood Village CO (OSM lanes, 2012 counts)."
OUT_DIR = Path(__file__).resolve().parent.parent / "network" / "belleview_quebec"
NET = OUT_DIR / "belleview_quebec.net.xml"
COUNTS = Path(__file__).resolve().parent / "data" / "belleview_quebec_counts_2012.csv"

MPH = 0.44704
# Approach: (length m, speed m/s, lane uses from the rightmost lane (index 0) to the leftmost).
# Lane uses: R right, T through, L left; "TR" shared.
APPROACHES = {
    # Eastbound Belleview, OSM turn:lanes left|through|none|none|none|right
    "W": (400, 40 * MPH, ["R", "T", "T", "T", "T", "L"]),
    # Westbound Belleview, left|left|none|none|through;right
    "E": (250, 35 * MPH, ["TR", "T", "T", "L", "L"]),
    # Northbound Quebec, left|left|through|right|right
    "S": (400, 35 * MPH, ["R", "R", "T", "L", "L"]),
    # Southbound Quebec, left|left|none|right
    "N": (300, 30 * MPH, ["R", "T", "L", "L"]),
}
# Departing lanes per leg (OSM lanes tag of the first way leaving the junction).
EXIT_LANES = {"W": 3, "E": 4, "S": 2, "N": 2}

RIGHT = {"N": "W", "S": "E", "E": "N", "W": "S"}
THROUGH = {"N": "S", "S": "N", "E": "W", "W": "E"}
LEFT = {"N": "E", "S": "W", "E": "S", "W": "N"}
POS = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}


def _plain_xml() -> tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nod = ['<nodes>', '    <node id="C" x="0" y="0" type="traffic_light"/>']
    edg = ['<edges>']
    for leg, (length, speed, lanes) in APPROACHES.items():
        dx, dy = POS[leg]
        nod.append(f'    <node id="{leg}" x="{dx * length}" y="{dy * length}" type="priority"/>')
        edg.append(f'    <edge id="{leg}_in" from="{leg}" to="C" numLanes="{len(lanes)}" speed="{speed:.2f}"/>')
        edg.append(f'    <edge id="{leg}_out" from="C" to="{leg}" numLanes="{EXIT_LANES[leg]}" speed="{speed:.2f}"/>')
    nod.append('</nodes>')
    edg.append('</edges>')

    con = ['<connections>']
    for leg, (_, _, lanes) in APPROACHES.items():
        for kind, target in (("R", RIGHT[leg]), ("T", THROUGH[leg]), ("L", LEFT[leg])):
            src = [i for i, use in enumerate(lanes) if kind in use]
            n_out = EXIT_LANES[target]
            # Right turns use the rightmost exit lanes, lefts the leftmost, through lanes spread from the right.
            if kind == "L":
                dst = list(range(n_out - len(src), n_out))
            else:
                dst = list(range(len(src)))
            for k, s in enumerate(src):
                to_lane = max(0, min(n_out - 1, dst[k] if k < len(dst) else n_out - 1))
                con.append(f'    <connection from="{leg}_in" to="{target}_out" fromLane="{s}" toLane="{to_lane}"/>')
    con.append('</connections>')

    paths = (OUT_DIR / "bq.nod.xml", OUT_DIR / "bq.edg.xml", OUT_DIR / "bq.con.xml")
    for p, lines in zip(paths, (nod, edg, con)):
        p.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + "\n".join(lines) + "\n")
    return paths


def _netconvert(nod: Path, edg: Path, con: Path, out: Path, tll: Path | None = None) -> None:
    cmd = [sumolib.checkBinary("netconvert"), "-n", str(nod), "-e", str(edg), "-x", str(con),
           "--tls.default-type", "static", "--no-turnarounds", "--no-warnings", "-o", str(out)]
    if tll:
        cmd += ["-i", str(tll)]
    subprocess.run(cmd, check=True, capture_output=True)


def _phase_states(net_file: Path) -> list[str]:
    """Four stages, each with right-turn overlaps:

    0 Belleview protected lefts (+ NB and SB right turns)
    1 Belleview through and right
    2 Quebec protected lefts (+ EB and WB right turns)
    3 Quebec through and right
    """
    links = network.link_lanes(net_file)
    dirs = network.link_directions(net_file)
    legs = [i.split("_")[0] for i, _ in links]
    bv, qb = {"E", "W"}, {"N", "S"}

    def state(pred) -> str:
        return "".join("G" if pred(leg, d) else "r" for leg, d in zip(legs, dirs))

    is_left = lambda d: d in "lL"
    is_right = lambda d: d in "rR"
    return [
        state(lambda leg, d: (leg in bv and is_left(d)) or (leg in qb and is_right(d))),
        state(lambda leg, d: leg in bv and not is_left(d)),
        state(lambda leg, d: (leg in qb and is_left(d)) or (leg in bv and is_right(d))),
        state(lambda leg, d: leg in qb and not is_left(d)),
    ]


def build_network(out: Path = NET, force: bool = False) -> Path:
    out = Path(out)
    if out.exists() and not force:
        return out
    nod, edg, con = _plain_xml()
    draft = OUT_DIR / "draft.net.xml"
    _netconvert(nod, edg, con, draft)
    greens = _phase_states(draft)
    from control.safety import all_red_state, yellow_state

    tll = ['<tlLogics>', f'    <tlLogic id="{network.TLS_ID}" type="static" programID="0" offset="0">']
    for i, g in enumerate(greens):
        nxt = greens[(i + 1) % len(greens)]
        tll.append(f'        <phase duration="25" state="{g}"/>')
        tll.append(f'        <phase duration="{network.YELLOW_TIME}" state="{yellow_state(g, nxt)}"/>')
        tll.append(f'        <phase duration="{network.ALL_RED_TIME}" state="{all_red_state(g, nxt)}"/>')
    tll += ['    </tlLogic>', '</tlLogics>']
    tll_path = OUT_DIR / "bq.tll.xml"
    tll_path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + "\n".join(tll) + "\n")
    _netconvert(nod, edg, con, out, tll_path)
    draft.unlink()
    return out


# ----- demand -----------------------------------------------------------------
_COLS = {"SB": "N", "WB": "E", "NB": "S", "EB": "W"}
_TURN = {"L": LEFT, "T": THROUGH, "R": RIGHT}


def load_counts(path: Path = COUNTS) -> list[tuple[str, dict[tuple[str, str], float]]]:
    """(start time, veh/h per movement) for each 15-minute interval."""
    rows = []
    with open(path) as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            moves = {}
            for col, v in row.items():
                if col == "start":
                    continue
                bound, turn = col.split("_")
                src = _COLS[bound]
                moves[(src, _TURN[turn][src])] = float(v) * 4  # per 15 min -> per hour
            rows.append((row["start"], moves))
    return rows


def _period(name: str, first: str, last: str, description: str) -> Scenario:
    counts = load_counts()
    sel = [m for t, m in counts if first <= t <= last]
    windows = tuple(Window(i * 900, (i + 1) * 900, movements=m) for i, m in enumerate(sel))
    return Scenario(name, description, windows)


SCENARIOS: dict[str, Scenario] = {
    s.name: s for s in [
        _period("am_peak_2012", "07:00", "08:45",
                "Weekday 7:00-9:00 AM, 15-minute counts from 22 May 2012 (about 4,700 to 5,000 veh/h)."),
        _period("pm_peak_2012", "16:00", "17:45",
                "Weekday 4:00-6:00 PM, 15-minute counts from 22 May 2012 (about 4,900 to 5,600 veh/h)."),
    ]
}
