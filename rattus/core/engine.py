"""The subsystem contract.

Every biological engine implements the same small interface.  That is what
lets sixteen heterogeneous models be integrated by one scheduler without any
of them knowing about the others' internals: they meet only in the organism
state vector and in the typed signal bus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .provenance import CausalTrace, Confidence, Evidence, ParamSet
from .state import OrganismState, StateLayout


@dataclass
class Context:
    """Everything an engine may need that is not organism state."""

    rng: np.random.Generator
    trace: CausalTrace
    signals: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    # Per-realisation sampled parameter values, keyed by model id.
    theta: dict[str, dict[str, float]] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    #: algebraic (quasi-steady-state) variables solved before each rhs pass
    fast: dict[str, Any] = field(default_factory=dict)

    def p(self, model_id: str) -> dict[str, float]:
        return self.theta[model_id]

    def emit(self, key: str, value: Any) -> None:
        self.signals[key] = value

    def read(self, key: str, default: Any = None) -> Any:
        return self.signals.get(key, default)

    def note(self, msg: str) -> None:
        self.log.append(msg)


@runtime_checkable
class Engine(Protocol):
    name: str
    params: ParamSet

    def declare(self, layout: StateLayout) -> None:
        """Register this engine's blocks in the organism state vector."""

    def wire(self, layout: StateLayout) -> None:
        """Resolve indices into other engines' blocks, after the layout is sealed.

        This is what lets subsystems couple through the shared state vector
        rather than through tick-rate signals: an engine that reads another's
        variables directly sees them at the solver's own time points, so there
        is no operator-splitting lag across a biological scale boundary.
        """

    def pre_rhs(self, t: float, y: np.ndarray, ctx: Context) -> None:
        """Solve this engine's algebraic variables before the derivative pass.

        Subsystems far faster than the ones being integrated are reduced to
        their quasi-steady state here rather than carried as stiff ODEs.  The
        result goes in ``ctx.fast`` so every engine in the same pass sees one
        consistent set of values.
        """

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        """Set the engine's variables to a self-consistent baseline."""

    def rhs(self, t: float, y: np.ndarray, dy: np.ndarray, state: OrganismState, ctx: Context) -> None:
        """Add this engine's continuous time derivatives into ``dy``."""

    def tick(self, t: float, dt: float, state: OrganismState, ctx: Context) -> None:
        """Discrete / event-driven update at this engine's own rate."""


class BaseEngine:
    """Convenience base class: all hooks optional, parameters declared once."""

    name: str = "unnamed"
    #: discrete update rate in Hz; None means the engine is purely continuous
    tick_hz: float | None = None
    #: engines are evaluated in ascending order of this key within a tick
    order: int = 100
    #: Whether this engine's tick changes anything the continuous right-hand
    #: side depends on.  A tick that only reads state and publishes readouts is
    #: an *observer*: it can run at a boundary the integrator was going to stop
    #: at anyway.  A tick that mutates state forces the integration to restart,
    #: and a restart is expensive because the solver loses its step size and
    #: integration order.  Marking observers as such is the difference between
    #: paying that cost once per second and once per five seconds.
    mutates_state: bool = True
    params: ParamSet = ParamSet("none", {})

    def declare(self, layout: StateLayout) -> None:  # pragma: no cover - optional
        return None

    def wire(self, layout: StateLayout) -> None:  # pragma: no cover - optional
        return None

    def pre_rhs(self, t, y, ctx) -> None:  # pragma: no cover - optional
        return None

    def initialise(self, state: OrganismState, ctx: Context) -> None:  # pragma: no cover
        return None

    def rhs(self, t, y, dy, state, ctx) -> None:  # pragma: no cover - optional
        return None

    def tick(self, t, dt, state, ctx) -> None:  # pragma: no cover - optional
        return None

    # ---- helpers --------------------------------------------------------
    def theta(self, ctx: Context) -> dict[str, float]:
        mid = self.params.model_id
        t = ctx.theta.get(mid)
        return t if t is not None else self.params.nominal()

    def explain(
        self,
        ctx: Context,
        statement: str,
        *,
        quantities: dict[str, Any] | None = None,
        evidence: Evidence | None = None,
        confidence: Confidence = Confidence.MODERATE,
        depends_on: list[str] | None = None,
    ) -> None:
        ctx.trace.add(
            self.name,
            statement,
            quantities=quantities,
            evidence=evidence or self.params.worst_evidence(),
            confidence=confidence,
            depends_on=depends_on,
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} {self.name}>"


# ---------------------------------------------------------------------------
# numerical helpers shared by many engines
# ---------------------------------------------------------------------------

def hill(x: float | np.ndarray, ec50: float, n: float = 1.0) -> float | np.ndarray:
    """Fractional occupancy / activation by a Hill function. x, ec50 same units."""
    x = np.maximum(x, 0.0)
    xn = x**n
    return xn / (xn + ec50**n + 1e-300)


def michaelis(s, vmax: float, km: float):
    s = np.maximum(s, 0.0)
    return vmax * s / (km + s)


def softplus(x, beta: float = 1.0):
    z = beta * np.asarray(x, dtype=float)
    return np.where(z > 30, z / beta, np.log1p(np.exp(np.clip(z, -60, 30))) / beta)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=float), -60, 60)))


def soft_relu(x, eps: float = 1e-3):
    """Smooth rectifier: 0.5*(x + sqrt(x^2 + eps^2)) - 0.5*eps.

    Many physiological couplings are one-sided: a cytokine rise above basal
    drives something, a fall does not.  Writing that as ``max(x, 0)`` puts a
    corner in the derivative *exactly at the resting state*, which is where the
    solver spends almost all of its time.  The Jacobian there is undefined, the
    step controller repeatedly rejects steps, and the cost of a simulation goes
    up by more than an order of magnitude for no change in the answer.

    This version agrees with ``max(x, 0)`` to within eps/2 and is smooth
    everywhere, so the resting state sits on a differentiable point.
    """
    x = np.asarray(x, dtype=float)
    return 0.5 * (x + np.sqrt(x * x + eps * eps)) - 0.5 * eps


def clamp(x, lo, hi):
    return float(min(max(x, lo), hi))


def table_over_history(engine, state: OrganismState, ctx: Context
                       ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """An engine's reported table at every recorded time, not just the last one.

    Every observation in the corpus states the window it was measured over,
    and a simulation serving it deliberately runs past that window so the
    exposure rows sharing the same run get their elimination phase.  A reader
    that takes an engine's ``table`` out of the *final* state therefore reads
    the organism at a time no measurement was made at, on the far side of the
    drug's decline.  That defect was found twice -- in the dialysis reader and
    then, a fortnight later, still sitting in the occupancy reader -- so it
    exists here once, for any engine whose table is a function of the state
    vector, rather than a third time in a third place.

    Only numeric entries are carried.  Entries whose value is not a number in
    every snapshot are dropped rather than returned ragged, because a reader
    cannot take a statistic over them anyway.
    """
    if state.history:
        times = np.array([h[0] for h in state.history], dtype=float)
        rows = [h[1] for h in state.history]
    else:
        times = np.array([state.t], dtype=float)
        rows = [state.y]
    snap = OrganismState(layout=state.layout, y=state.y.copy(), t=state.t,
                         identity=dict(state.identity),
                         discrete=dict(state.discrete))
    # The fast subsystem's cache belongs to the last derivative pass, which
    # happened at the end of the run.  Leaving it in place would hand every
    # engine the final receptor occupancies and transmitter pools for every
    # snapshot, so a table entry computed from them -- QTc from hERG
    # occupancy, say -- would come back as a flat line at its final value
    # while the state vector it is supposed to describe was still moving.
    # Cleared here so each engine recomputes from the snapshot it is given;
    # every reader of it in this package already treats an empty cache as
    # "work it out from the state".
    fast, ctx.fast = ctx.fast, {}
    out: dict[str, np.ndarray] = {}
    dropped: set[str] = set()
    try:
        for i, y in enumerate(rows):
            snap.y = np.asarray(y, dtype=float)
            snap.t = float(times[i])
            for k, v in engine.table(snap, ctx).items():
                if k in dropped:
                    continue
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    dropped.add(k)
                    out.pop(k, None)
                    continue
                out.setdefault(k, np.empty(len(rows)))[i] = float(v)
    finally:
        # restored even if an engine's table raises, because the caller is
        # mid-run and the next derivative pass would otherwise be handed an
        # empty fast subsystem and silently recompute everything from state
        ctx.fast = fast
    return times, out
