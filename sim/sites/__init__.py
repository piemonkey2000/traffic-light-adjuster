"""Intersections ("sites") the project can simulate.

Each site provides a SUMO network (with the signal node named "C" and
approach edges named N_in/E_in/S_in/W_in, exits N_out/E_out/S_out/W_out)
and its own demand scenarios.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sim import network
from sim.scenarios import SCENARIOS as SYNTHETIC_SCENARIOS, Scenario


@dataclass(frozen=True)
class Site:
    name: str
    description: str
    build: Callable[[], Path]
    scenarios: dict[str, Scenario]


def _sites() -> dict[str, Site]:
    from sim.sites import belleview_quebec

    return {
        "synthetic": Site("synthetic", "Idealised four-way intersection, 3 lanes per approach.",
                          network.build_network, SYNTHETIC_SCENARIOS),
        "belleview_quebec": Site("belleview_quebec", belleview_quebec.DESCRIPTION,
                                 belleview_quebec.build_network, belleview_quebec.SCENARIOS),
    }


SITES = _sites()


def get_site(name: str) -> Site:
    if name not in SITES:
        raise KeyError(f"unknown site {name!r}; choose from {sorted(SITES)}")
    return SITES[name]
