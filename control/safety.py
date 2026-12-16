"""Safety layer between any controller and the signal.

A controller only ever asks for "the next green phase". This layer turns that
request into a legal sequence: the current green must have run for at least
`min_green` seconds, then every movement losing its green shows yellow for
`yellow_time` seconds, then red for `all_red_time` seconds, before the new
green starts. A controller (RL agent, max pressure, anything) cannot produce an
unsafe signal sequence through this interface.

The same layer will sit in front of a real controller later, in addition to
(not instead of) the controller's own conflict monitor.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def yellow_state(current: str, target: str) -> str:
    """Links that are green now and not green in the target turn yellow."""
    return "".join(
        "y" if c in "Gg" and t not in "Gg" else c
        for c, t in zip(current, target)
    )


def all_red_state(current: str, target: str) -> str:
    """Only links green in both states stay green; everything else is red."""
    return "".join(
        c if c in "Gg" and t in "Gg" else "r"
        for c, t in zip(current, target)
    )


@dataclass
class SafetyLayer:
    greens: list[str]
    min_green: int = 7
    yellow_time: int = 3
    all_red_time: int = 2
    max_green: int | None = None  # force a change after this long, like a real controller's max green
    current: int = 0
    time_in_green: int = 0
    _pending: list[list] = field(default_factory=list)  # [state, seconds_left]
    _next: int | None = None

    @property
    def in_transition(self) -> bool:
        return bool(self._pending)

    def request(self, target: int) -> bool:
        """Ask for green phase `target`. Returns True if a change was started."""
        if not 0 <= target < len(self.greens):
            raise ValueError(f"no green phase {target}")
        if self.in_transition or target == self.current or self.time_in_green < self.min_green:
            return False
        cur, tgt = self.greens[self.current], self.greens[target]
        self._pending = []
        if self.yellow_time > 0:
            self._pending.append([yellow_state(cur, tgt), self.yellow_time])
        if self.all_red_time > 0:
            self._pending.append([all_red_state(cur, tgt), self.all_red_time])
        self._next = target
        return True

    def tick(self) -> str:
        """Advance one second. Returns the signal state to show during that second."""
        if not self._pending and self.max_green and self.time_in_green >= self.max_green:
            self.request((self.current + 1) % len(self.greens))
        if self._pending:
            state = self._pending[0][0]
            self._pending[0][1] -= 1
            if self._pending[0][1] <= 0:
                self._pending.pop(0)
                if not self._pending:
                    self.current, self.time_in_green = self._next, 0
                    self._next = None
            return state
        self.time_in_green += 1
        return self.greens[self.current]
