"""Write signal programs (SUMO tlLogic) for the program-based baselines."""
from __future__ import annotations

from pathlib import Path

from control.safety import all_red_state, yellow_state
from sim import network


def write_program(path: Path, program_id: str, greens: list[str], durations: list[float],
                  kind: str = "static", min_durs: list[float] | None = None,
                  max_durs: list[float] | None = None) -> Path:
    """A cycle of green -> yellow -> all-red for each green phase, in order."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<additional>",
             f'    <tlLogic id="{network.TLS_ID}" type="{kind}" programID="{program_id}" offset="0">']
    for i, state in enumerate(greens):
        nxt = greens[(i + 1) % len(greens)]
        extra = ""
        if min_durs is not None and max_durs is not None:
            extra = f' minDur="{min_durs[i]:.0f}" maxDur="{max_durs[i]:.0f}"'
        lines.append(f'        <phase duration="{durations[i]:.0f}" state="{state}"{extra}/>')
        lines.append(f'        <phase duration="{network.YELLOW_TIME}" state="{yellow_state(state, nxt)}"/>')
        lines.append(f'        <phase duration="{network.ALL_RED_TIME}" state="{all_red_state(state, nxt)}"/>')
    lines += ["    </tlLogic>", "</additional>"]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)
