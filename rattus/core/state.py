"""The unified organism state.

Every engine writes into one flat float64 vector so that the whole organism can
be handed to a single stiff ODE solver, while still being addressable by
biological name.  ``StateLayout`` hands out named slices at build time;
``OrganismState`` is the runtime object that engines read and write.

Discrete / event-driven quantities (behavioural mode, spike counters, learned
weights that update on events) live alongside the continuous vector in
``OrganismState.discrete`` and are *not* integrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


class LayoutError(RuntimeError):
    pass


@dataclass(frozen=True)
class Block:
    name: str
    start: int
    size: int
    units: str
    labels: tuple[str, ...]
    scale: float  # characteristic magnitude, used for solver tolerances
    lower: float | None
    upper: float | None

    @property
    def stop(self) -> int:
        return self.start + self.size

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


class StateLayout:
    """Builds the address map of the organism state vector."""

    def __init__(self) -> None:
        self._blocks: dict[str, Block] = {}
        self._n = 0
        self._sealed = False

    def add(
        self,
        name: str,
        labels: Iterable[str] | int,
        *,
        units: str,
        scale: float = 1.0,
        lower: float | None = None,
        upper: float | None = None,
    ) -> Block:
        if self._sealed:
            raise LayoutError("layout is sealed; cannot add blocks after build")
        if name in self._blocks:
            raise LayoutError(f"duplicate state block {name!r}")
        if isinstance(labels, int):
            lab = tuple(f"{name}[{i}]" for i in range(labels))
        else:
            lab = tuple(labels)
        if not lab:
            raise LayoutError(f"block {name!r} is empty")
        blk = Block(name, self._n, len(lab), units, lab, scale, lower, upper)
        self._blocks[name] = blk
        self._n += len(lab)
        return blk

    def seal(self) -> None:
        self._sealed = True

    @property
    def size(self) -> int:
        return self._n

    def block(self, name: str) -> Block:
        try:
            return self._blocks[name]
        except KeyError:
            raise LayoutError(f"unknown state block {name!r}") from None

    def blocks(self) -> list[Block]:
        return sorted(self._blocks.values(), key=lambda b: b.start)

    def atol(self, default: float = 1e-8) -> np.ndarray:
        """Per-variable absolute tolerance from each block's characteristic scale."""
        a = np.full(self._n, default)
        for b in self.blocks():
            a[b.slice] = max(b.scale * 1e-6, 1e-12)
        return a

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self._n, -np.inf)
        hi = np.full(self._n, np.inf)
        for b in self.blocks():
            if b.lower is not None:
                lo[b.slice] = b.lower
            if b.upper is not None:
                hi[b.slice] = b.upper
        return lo, hi

    def describe(self) -> str:
        lines = [f"organism state vector: {self._n} variables"]
        for b in self.blocks():
            lines.append(f"  [{b.start:>5}:{b.stop:<5}] {b.name:<34} {b.size:>4} x {b.units}")
        return "\n".join(lines)

    def index_map(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.blocks():
            for i, lab in enumerate(b.labels):
                out[f"{b.name}.{lab}"] = b.start + i
        return out


@dataclass
class OrganismState:
    """One coordinated, continuously evolving representation of the rat."""

    layout: StateLayout
    y: np.ndarray
    t: float = 0.0
    identity: dict[str, Any] = field(default_factory=dict)
    discrete: dict[str, Any] = field(default_factory=dict)
    history: list[tuple[float, np.ndarray]] = field(default_factory=list)

    @classmethod
    def zeros(cls, layout: StateLayout, **kw) -> "OrganismState":
        return cls(layout=layout, y=np.zeros(layout.size), **kw)

    # ---- addressing -----------------------------------------------------
    def get(self, name: str) -> np.ndarray:
        return self.y[self.layout.block(name).slice]

    def set(self, name: str, values) -> None:
        b = self.layout.block(name)
        arr = np.atleast_1d(np.asarray(values, dtype=float))
        if arr.size == 1 and b.size > 1:
            arr = np.full(b.size, float(arr[0]))
        if arr.size != b.size:
            raise LayoutError(f"block {name!r} expects {b.size} values, got {arr.size}")
        self.y[b.slice] = arr

    def scalar(self, name: str) -> float:
        b = self.layout.block(name)
        if b.size != 1:
            raise LayoutError(f"block {name!r} has {b.size} entries; use .get()")
        return float(self.y[b.start])

    def at(self, name: str, label: str) -> float:
        b = self.layout.block(name)
        return float(self.y[b.start + b.labels.index(label)])

    def put(self, name: str, label: str, value: float) -> None:
        b = self.layout.block(name)
        self.y[b.start + b.labels.index(label)] = value

    def named(self, name: str) -> dict[str, float]:
        b = self.layout.block(name)
        return dict(zip(b.labels, self.y[b.slice].tolist()))

    # ---- bookkeeping ----------------------------------------------------
    def snapshot(self) -> None:
        self.history.append((self.t, self.y.copy()))

    def trajectory(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.layout.block(name)
        if not self.history:
            return np.array([self.t]), self.y[b.slice][None, :]
        ts = np.array([h[0] for h in self.history])
        ys = np.array([h[1][b.slice] for h in self.history])
        return ts, ys

    def copy(self) -> "OrganismState":
        return OrganismState(
            layout=self.layout,
            y=self.y.copy(),
            t=self.t,
            identity=dict(self.identity),
            discrete={k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.discrete.items()},
            history=list(self.history),
        )

    def enforce_bounds(self) -> None:
        lo, hi = self.layout.bounds()
        np.clip(self.y, lo, hi, out=self.y)

    def finite(self) -> bool:
        return bool(np.all(np.isfinite(self.y)))
