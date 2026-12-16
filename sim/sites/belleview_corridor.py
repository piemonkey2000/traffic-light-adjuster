"""E Belleview Ave corridor, Greenwood Village, Colorado: 8 signals over 1.9 km.

West to east: S Monaco St, S Niagara St, S Quebec St, the I-25 southbound
ramps, the I-25 northbound ramps, DTC Pkwy / S Syracuse St, S Ulster St and
DTC Blvd. Signal positions and lane uses come from OpenStreetMap (December
2026); each junction is rebuilt as a clean four-leg (or three-leg) node with
OSM's lane counts and turn lanes. Where OSM shows a right-turn slip lane, it
is modelled as a signal-controlled right-turn lane.

Demand comes from 15-minute turning movement counts at all 8 intersections on
Tuesday 22 May 2012 (Arapahoe County Belleview Corridor Study, Appendix A),
turned into vehicle routes with SUMO's routeSampler so that turning volumes
match the counts at every intersection at once.

Simplifications: I-25 itself is not modelled (its ramps start and end 250 m
from Belleview), side streets are 250 m stubs, Belleview turn bays run the
full length of each block, no pedestrians, no U-turns.
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sumolib

from sim import network

DESCRIPTION = "E Belleview Ave corridor, Greenwood Village CO: 8 signals from Monaco St to DTC Blvd (OSM lanes, 2012 counts)."
OUT_DIR = Path(__file__).resolve().parent.parent / "network" / "belleview_corridor"
NET = OUT_DIR / "belleview_corridor.net.xml"
COUNTS = Path(__file__).resolve().parent / "data" / "belleview_corridor_counts_2012.csv"

MPH = 0.44704
END_LENGTH = 400.0  # Belleview beyond the first and last signal (m)
SIDE_LENGTH = 250.0  # cross streets and ramps (m)

# Turn targets: from leg -> to leg.
TARGET = {
    "W": {"R": "S", "T": "E", "L": "N"},
    "E": {"R": "N", "T": "W", "L": "S"},
    "N": {"R": "W", "T": "S", "L": "E"},
    "S": {"R": "E", "T": "N", "L": "W"},
}


@dataclass
class Junction:
    id: str
    name: str
    x: float  # metres east of Quebec St along Belleview
    # Approach lane uses per leg, rightmost lane first: R, T, L or combinations ("TR", "LT", "LTR").
    lanes: dict[str, list[str]]
    side_exits: dict[str, int] = field(default_factory=dict)  # lanes leaving on N/S legs (0 = no exit)
    speed_mph: float = 40.0
    side_speed_mph: float = 35.0


JUNCTIONS = [
    # T junction, Monaco St only to the north. OSM ways 427878277, 1055904783, 567448023.
    Junction("monaco", "S Monaco St", -670,
             {"W": ["T", "T", "L", "L"], "E": ["R", "T", "T"], "N": ["R", "L"]},
             {"N": 2}),
    # OSM ways 629648031, 629648004, 581185902, 629648023 (Niagara carries little traffic).
    Junction("niagara", "S Niagara St", -415,
             {"W": ["TR", "T", "T", "L"], "E": ["TR", "T", "T", "L"], "N": ["R", "L"], "S": ["LTR"]},
             {"N": 1, "S": 1}),
    # As in the single-intersection site (OSM 427826740, 427826745, 427878286, 472433844).
    Junction("quebec", "S Quebec St", 0,
             {"W": ["R", "T", "T", "T", "T", "L"], "E": ["TR", "T", "T", "L", "L"],
              "S": ["R", "R", "T", "L", "L"], "N": ["R", "T", "L", "L"]},
             {"N": 2, "S": 2}, speed_mph=40, side_speed_mph=30),
    # SB ramps: off-ramp arrives from the north, on-ramp leaves to the south. OSM 629647997, 133034697, 218679731.
    Junction("i25_sb", "I-25 southbound ramps", 145,
             {"W": ["R", "T", "T", "T", "T"], "E": ["T", "T", "L", "L"], "N": ["R", "R", "L", "L"]},
             {"S": 2}, speed_mph=40),
    # NB ramps: off-ramp arrives from the south, on-ramp leaves to the north. OSM 106308399, 629647986, 218679770.
    Junction("i25_nb", "I-25 northbound ramps", 267,
             {"W": ["T", "T", "L", "L"], "E": ["R", "T", "T", "T"], "S": ["R", "R", "L", "L"]},
             {"N": 2}, speed_mph=35),
    # Syracuse St to the north, DTC Pkwy to the south. OSM 539935382, 427826744, 223780527, 539348287.
    Junction("dtc_pkwy", "DTC Pkwy / S Syracuse St", 400,
             {"W": ["TR", "T", "T", "L", "L"], "E": ["TR", "T", "T", "L", "L"],
              "N": ["R", "T", "L"], "S": ["TR", "L", "L"]},
             {"N": 2, "S": 2}, speed_mph=35),
    # OSM 546224323, 427479067, 546217295, 546217319.
    Junction("ulster", "S Ulster St", 805,
             {"W": ["TR", "T", "T", "L", "L"], "E": ["TR", "T", "T", "L", "L"],
              "N": ["R", "T", "L", "L"], "S": ["TR", "T", "L", "L"]},
             {"N": 2, "S": 2}, speed_mph=35, side_speed_mph=30),
    # OSM 554369927, 427821488, 427822790, 218676478.
    Junction("dtc_blvd", "DTC Blvd", 1222,
             {"W": ["TR", "T", "T", "L", "L"], "E": ["TR", "T", "T", "L", "L"],
              "N": ["TR", "T", "L", "L"], "S": ["TR", "T", "L", "L"]},
             {"N": 2, "S": 2}, speed_mph=35, side_speed_mph=40),
]
END_EXIT_LANES = 3
TLS_IDS = [j.id for j in JUNCTIONS]


def _in_edge(j: Junction, leg: str) -> str:
    i = TLS_IDS.index(j.id)
    if leg == "W":
        return "bv_eb_west" if i == 0 else f"bv_eb_{JUNCTIONS[i - 1].id}_{j.id}"
    if leg == "E":
        return "bv_wb_east" if i == len(JUNCTIONS) - 1 else f"bv_wb_{JUNCTIONS[i + 1].id}_{j.id}"
    return f"{j.id}_{leg}_in"


def _out_edge(j: Junction, leg: str) -> str | None:
    i = TLS_IDS.index(j.id)
    if leg == "W":
        return "bv_wb_west" if i == 0 else f"bv_wb_{j.id}_{JUNCTIONS[i - 1].id}"
    if leg == "E":
        return "bv_eb_east" if i == len(JUNCTIONS) - 1 else f"bv_eb_{j.id}_{JUNCTIONS[i + 1].id}"
    return f"{j.id}_{leg}_out" if j.side_exits.get(leg) else None


def _out_lanes(j: Junction, leg: str) -> int:
    i = TLS_IDS.index(j.id)
    if leg == "W":
        return END_EXIT_LANES if i == 0 else len(JUNCTIONS[i - 1].lanes["E"])
    if leg == "E":
        return END_EXIT_LANES if i == len(JUNCTIONS) - 1 else len(JUNCTIONS[i + 1].lanes["W"])
    return j.side_exits.get(leg, 0)


def _plain_xml() -> tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    first, last = JUNCTIONS[0], JUNCTIONS[-1]
    nod = ['<nodes>',
           f'    <node id="west_end" x="{first.x - END_LENGTH}" y="0" type="priority"/>',
           f'    <node id="east_end" x="{last.x + END_LENGTH}" y="0" type="priority"/>']
    edg = ['<edges>',
           f'    <edge id="bv_eb_west" from="west_end" to="{first.id}" numLanes="{len(first.lanes["W"])}" speed="{first.speed_mph * MPH:.2f}"/>',
           f'    <edge id="bv_wb_west" from="{first.id}" to="west_end" numLanes="{END_EXIT_LANES}" speed="{first.speed_mph * MPH:.2f}"/>',
           f'    <edge id="bv_wb_east" from="east_end" to="{last.id}" numLanes="{len(last.lanes["E"])}" speed="{last.speed_mph * MPH:.2f}"/>',
           f'    <edge id="bv_eb_east" from="{last.id}" to="east_end" numLanes="{END_EXIT_LANES}" speed="{last.speed_mph * MPH:.2f}"/>']
    for i, j in enumerate(JUNCTIONS):
        nod.append(f'    <node id="{j.id}" x="{j.x}" y="0" type="traffic_light"/>')
        side = j.side_speed_mph * MPH
        for leg, dy in (("N", 1), ("S", -1)):
            if leg in j.lanes or j.side_exits.get(leg):
                nod.append(f'    <node id="{j.id}_{leg.lower()}" x="{j.x}" y="{dy * SIDE_LENGTH}" type="priority"/>')
            if leg in j.lanes:
                edg.append(f'    <edge id="{j.id}_{leg}_in" from="{j.id}_{leg.lower()}" to="{j.id}" numLanes="{len(j.lanes[leg])}" speed="{side:.2f}"/>')
            if j.side_exits.get(leg):
                edg.append(f'    <edge id="{j.id}_{leg}_out" from="{j.id}" to="{j.id}_{leg.lower()}" numLanes="{j.side_exits[leg]}" speed="{side:.2f}"/>')
        if i + 1 < len(JUNCTIONS):
            nxt = JUNCTIONS[i + 1]
            edg.append(f'    <edge id="bv_eb_{j.id}_{nxt.id}" from="{j.id}" to="{nxt.id}" numLanes="{len(nxt.lanes["W"])}" speed="{nxt.speed_mph * MPH:.2f}"/>')
            edg.append(f'    <edge id="bv_wb_{nxt.id}_{j.id}" from="{nxt.id}" to="{j.id}" numLanes="{len(j.lanes["E"])}" speed="{j.speed_mph * MPH:.2f}"/>')
    nod.append('</nodes>')
    edg.append('</edges>')

    con = ['<connections>']
    for j in JUNCTIONS:
        for leg, uses in j.lanes.items():
            for kind in ("R", "T", "L"):
                to_leg = TARGET[leg][kind]
                out = _out_edge(j, to_leg)
                src = [k for k, use in enumerate(uses) if kind in use]
                if not src or out is None:
                    continue
                n_out = _out_lanes(j, to_leg)
                pairs = set()
                if kind == "T" and n_out > 1:
                    # Spread through lanes over every lane of the next block, turn bays included, so
                    # vehicles arrive already in the lane they need (short blocks leave no room to weave).
                    for t in range(n_out):
                        pairs.add((src[round(t * (len(src) - 1) / (n_out - 1))], t))
                    for k, s in enumerate(src):
                        pairs.add((s, round(k * (n_out - 1) / max(1, len(src) - 1))))
                else:
                    dst = list(range(n_out - len(src), n_out)) if kind == "L" else list(range(len(src)))
                    for k, s in enumerate(src):
                        pairs.add((s, max(0, min(n_out - 1, dst[k] if k < len(dst) else n_out - 1))))
                for s, to_lane in sorted(pairs):
                    con.append(f'    <connection from="{_in_edge(j, leg)}" to="{out}" fromLane="{s}" toLane="{to_lane}"/>')
    con.append('</connections>')

    paths = (OUT_DIR / "corridor.nod.xml", OUT_DIR / "corridor.edg.xml", OUT_DIR / "corridor.con.xml")
    for p, lines in zip(paths, (nod, edg, con)):
        p.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + "\n".join(lines) + "\n")
    return paths


def _netconvert(nod: Path, edg: Path, con: Path, out: Path, tll: Path | None = None) -> None:
    cmd = [sumolib.checkBinary("netconvert"), "-n", str(nod), "-e", str(edg), "-x", str(con),
           "--tls.default-type", "static", "--no-turnarounds", "--no-warnings", "-o", str(out)]
    if tll:
        cmd += ["-i", str(tll)]
    subprocess.run(cmd, check=True, capture_output=True)


def link_legs(net_file: Path, tls_id: str) -> list[tuple[str, str]]:
    """(approach leg N/E/S/W, turn R/T/L) for each signal link of a junction."""
    j = JUNCTIONS[TLS_IDS.index(tls_id)]
    by_edge = {_in_edge(j, leg): leg for leg in j.lanes}
    links = network.link_lanes(net_file, tls_id)
    dirs = network.link_directions(net_file, tls_id)
    turn = {"r": "R", "R": "R", "s": "T", "l": "L", "L": "L"}
    return [(by_edge[i.rsplit("_", 1)[0]], turn[d]) for (i, _), d in zip(links, dirs)]


def stages(net_file: Path, tls_id: str) -> list[str]:
    """Green stages for one junction (Belleview is the main street, N/S the side legs):

    main lefts (+ side right-turn overlaps), main through and right,
    then either side lefts (+ main right overlaps) and side through/right,
    or, with only one side approach, a single side stage.
    """
    j = JUNCTIONS[TLS_IDS.index(tls_id)]
    legs = link_legs(net_file, tls_id)
    main, side = {"W", "E"}, {"N", "S"}
    side_in = [l for l in ("N", "S") if l in j.lanes]

    def st(pred) -> str:
        return "".join("G" if pred(leg, t) else "r" for leg, t in legs)

    out = [
        st(lambda leg, t: (leg in main and t == "L") or (leg in side and t == "R")),
        st(lambda leg, t: leg in main and t in "TR"),
    ]
    if len(side_in) == 2:
        out += [st(lambda leg, t: (leg in side and t == "L") or (leg in main and t == "R")),
                st(lambda leg, t: leg in side and t in "TR")]
    elif side_in:
        out.append(st(lambda leg, t: leg in side))
    out = [s for s in out if "G" in s]
    assert all(any(s[k] == "G" for s in out) for k in range(len(legs))), f"unserved link at {tls_id}"
    return out


def build_network(out: Path = NET, force: bool = False) -> Path:
    out = Path(out)
    if out.exists() and not force:
        return out
    nod, edg, con = _plain_xml()
    draft = OUT_DIR / "draft.net.xml"
    _netconvert(nod, edg, con, draft)
    from control.safety import all_red_state, yellow_state

    tll = ['<tlLogics>']
    for tid in TLS_IDS:
        greens = stages(draft, tid)
        tll.append(f'    <tlLogic id="{tid}" type="static" programID="0" offset="0">')
        for i, g in enumerate(greens):
            nxt = greens[(i + 1) % len(greens)]
            tll.append(f'        <phase duration="25" state="{g}"/>')
            tll.append(f'        <phase duration="{network.YELLOW_TIME}" state="{yellow_state(g, nxt)}"/>')
            tll.append(f'        <phase duration="{network.ALL_RED_TIME}" state="{all_red_state(g, nxt)}"/>')
        tll.append('    </tlLogic>')
    tll.append('</tlLogics>')
    tll_path = OUT_DIR / "corridor.tll.xml"
    tll_path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + "\n".join(tll) + "\n")
    _netconvert(nod, edg, con, out, tll_path)
    draft.unlink()
    return out


# ----- demand -----------------------------------------------------------------
_BOUND = {"SB": "N", "WB": "E", "NB": "S", "EB": "W"}


def load_counts(path: Path = COUNTS) -> dict[str, dict[str, dict[tuple[str, str], int]]]:
    """counts[junction][start "HH:MM"][(leg, turn)] = vehicles in that 15 minutes."""
    out: dict = {}
    with open(path) as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            moves = {}
            for col, v in row.items():
                if col in ("intersection", "start"):
                    continue
                bound, turn = col.split("_")
                moves[(_BOUND[bound], turn)] = int(v)
            out.setdefault(row["intersection"], {})[row["start"]] = moves
    return out


def _entries_exits(net) -> tuple[list[str], list[str]]:
    entries = ["bv_eb_west", "bv_wb_east"] + [f"{j.id}_{leg}_in" for j in JUNCTIONS for leg in ("N", "S") if leg in j.lanes]
    exits = ["bv_wb_west", "bv_eb_east"] + [f"{j.id}_{leg}_out" for j in JUNCTIONS for leg in ("N", "S") if j.side_exits.get(leg)]
    return entries, exits


def write_candidate_routes(net_file: Path, path: Path) -> Path:
    """Every entry-to-exit path through the corridor (it is a line, so each pair has one path)."""
    net = sumolib.net.readNet(str(net_file))
    entries, exits = _entries_exits(net)
    lines = ['<routes>']
    n = 0
    for a in entries:
        for b in exits:
            if a.endswith("_in") and b.endswith("_out") and a[:-3] == b[:-4]:
                continue  # in and out of the same side-street leg (a U-turn)
            edges, _ = net.getShortestPath(net.getEdge(a), net.getEdge(b))
            if edges:
                lines.append(f'    <route id="r{n}" edges="{" ".join(e.getID() for e in edges)}"/>')
                n += 1
    lines.append('</routes>')
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def write_turn_counts(path: Path, first: str, last: str, scale: float = 1.0) -> Path:
    """edgeRelation counts for routeSampler, one interval per 15 minutes, time 0 = `first`."""
    counts = load_counts()
    times = sorted(t for t in counts["quebec"] if first <= t <= last)
    lines = ['<data>']
    for k, t in enumerate(times):
        lines.append(f'    <interval id="{t}" begin="{k * 900}" end="{(k + 1) * 900}">')
        for j in JUNCTIONS:
            for (leg, turn), v in counts[j.id][t].items():
                if v == 0 or leg not in j.lanes:
                    continue
                to = _out_edge(j, TARGET[leg][turn])
                if to is None:
                    continue
                lines.append(f'        <edgeRelation from="{_in_edge(j, leg)}" to="{to}" count="{round(v * scale)}"/>')
        lines.append('    </interval>')
    lines.append('</data>')
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


@dataclass(frozen=True)
class CorridorScenario:
    """Two hours of counted demand, sampled into routes that match all 8 intersections' counts."""
    name: str
    description: str
    first: str
    last: str

    @property
    def duration(self) -> int:
        return 7200

    def write(self, path: Path, seed: int = 0, scale: float = 1.0, end: int | None = None) -> Path:
        path = Path(path)
        net = build_network()
        cand = write_candidate_routes(net, path.with_suffix(".candidates.xml"))
        turns = write_turn_counts(path.with_suffix(".turns.xml"), self.first, self.last, scale)
        tool = Path(sumolib.__file__).resolve().parent.parent / "routeSampler.py"
        if not tool.exists():
            import sumo
            tool = Path(sumo.SUMO_HOME) / "tools" / "routeSampler.py"
        cmd = [sys.executable, str(tool), "-r", str(cand), "--turn-files", str(turns),
               "-o", str(path), "--seed", str(seed), "--optimize", "full", "--prefix", "v",
               "--attributes", 'departLane="best" departSpeed="max" type="car"']
        if end is not None:
            cmd += ["--end", str(end)]
        subprocess.run(cmd, check=True, capture_output=True)
        # routeSampler writes vehicles without a type definition; add one after the <routes> tag.
        text = path.read_text()
        m = re.search(r"<routes[^>]*>", text)
        vtype = '\n    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="20"/>'
        path.write_text(text[:m.end()] + vtype + text[m.end():])
        return path


SCENARIOS = {
    s.name: s for s in [
        CorridorScenario("am_peak_2012", "Weekday 7:00-9:00 AM, counts from 22 May 2012 at all 8 intersections.", "07:00", "08:45"),
        CorridorScenario("pm_peak_2012", "Weekday 4:00-6:00 PM, counts from 22 May 2012 at all 8 intersections.", "16:00", "17:45"),
    ]
}


def signals(net_file: Path | None = None):
    """SignalInfo for every junction, for `sim.multi_env.MultiSignalEnv`."""
    from sim.multi_env import SignalInfo

    net_file = net_file or build_network()
    return [SignalInfo(t, network.green_states(net_file, t), link_legs(net_file, t),
                       network.link_lanes(net_file, t)) for t in TLS_IDS]


def average_volumes(scenario: "CorridorScenario") -> dict[str, dict[tuple[str, str], float]]:
    """Mean veh/h per (leg, turn) at each junction over the scenario's two hours."""
    counts = load_counts()
    out = {}
    for j in JUNCTIONS:
        times = [t for t in counts[j.id] if scenario.first <= t <= scenario.last]
        out[j.id] = {k: 4.0 * np.mean([counts[j.id][t][k] for t in times]) for k in counts[j.id][times[0]]}
    return out
