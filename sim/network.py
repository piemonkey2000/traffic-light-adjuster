"""Build the SUMO network and read its signal phases."""
from __future__ import annotations

import subprocess
from pathlib import Path

import sumolib

NETWORK_DIR = Path(__file__).resolve().parent / "network"
DEFAULT_NET = NETWORK_DIR / "intersection.net.xml"
TLS_ID = "C"

YELLOW_TIME = 3  # seconds
ALL_RED_TIME = 2  # seconds


def build_network(out: Path = DEFAULT_NET, force: bool = False) -> Path:
    """Run netconvert on the plain XML files. Skips the work if the net already exists."""
    out = Path(out)
    if out.exists() and not force:
        return out
    cmd = [
        sumolib.checkBinary("netconvert"),
        "-n", str(NETWORK_DIR / "intersection.nod.xml"),
        "-e", str(NETWORK_DIR / "intersection.edg.xml"),
        "-x", str(NETWORK_DIR / "intersection.con.xml"),
        "--tls.default-type", "static",
        "--tls.layout", "opposites",
        "--tls.yellow.time", str(YELLOW_TIME),
        "--tls.allred.time", str(ALL_RED_TIME),
        "--no-turnarounds",
        "--no-warnings",
        "-o", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def green_states(net_file: Path = DEFAULT_NET, tls_id: str = TLS_ID) -> list[str]:
    """The green phase states of the default program, in cycle order.

    For the default intersection these are: N/S through (+ permissive left),
    N/S protected left, E/W through (+ permissive left), E/W protected left.
    """
    net = sumolib.net.readNet(str(net_file), withPrograms=True)
    program = next(iter(net.getTLS(tls_id).getPrograms().values()))
    # Green stages: no yellow, some green, and longer than a clearance interval (an all-red
    # interval can still show green for right-turn overlaps that continue into the next stage).
    return [
        ph.state for ph in program.getPhases()
        if "y" not in ph.state.lower() and any(c in "Gg" for c in ph.state)
        and ph.duration > max(YELLOW_TIME, ALL_RED_TIME)
    ]


def incoming_edges(net_file: Path = DEFAULT_NET, tls_id: str = TLS_ID) -> list[str]:
    net = sumolib.net.readNet(str(net_file))
    return [e.getID() for e in net.getNode(tls_id).getIncoming()]


def link_lanes(net_file: Path = DEFAULT_NET, tls_id: str = TLS_ID) -> list[tuple[str, str]]:
    """(incoming lane, outgoing lane) for each signal link index."""
    net = sumolib.net.readNet(str(net_file), withPrograms=True)
    links: dict[int, tuple[str, str]] = {}
    for in_lane, out_lane, idx in net.getTLS(tls_id).getConnections():
        links[idx] = (in_lane.getID(), out_lane.getID())
    return [links[i] for i in sorted(links)]


def link_directions(net_file: Path = DEFAULT_NET, tls_id: str = TLS_ID) -> list[str]:
    """SUMO turn direction per signal link index: 's' straight, 'l'/'L' left, 'r'/'R' right, 't' U-turn."""
    net = sumolib.net.readNet(str(net_file), withPrograms=True)
    dirs: dict[int, str] = {}
    for in_lane, out_lane, idx in net.getTLS(tls_id).getConnections():
        con = next(c for c in in_lane.getOutgoing() if c.getToLane() == out_lane)
        dirs[idx] = con.getDirection()
    return [dirs[i] for i in sorted(dirs)]
