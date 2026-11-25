"""Multirate simulation orchestrator.

Biological processes do not share a timescale.  Receptor binding equilibrates
in milliseconds, cAMP in seconds, transcription in tens of minutes, drug
elimination in hours, behavioural bouts in seconds.  Forcing all of them onto
one fixed step is either wrong or ruinously slow, so the orchestrator:

* integrates every engine's *continuous* contributions as one coupled stiff
  ODE system (so cross-scale feedback is resolved implicitly, not by a lag),
* interleaves *discrete* engine ticks at each engine's own rate using
  operator splitting at exact event times,
* enforces per-block bounds and registered conservation invariants after
  every macro step,
* records a downsampled trajectory for reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
from scipy.integrate import solve_ivp

from .engine import BaseEngine, Context
from .provenance import CausalTrace, ParamSet
from .state import OrganismState, StateLayout


@dataclass
class Invariant:
    name: str
    fn: Callable[[OrganismState, Context], float]
    tol: float
    description: str = ""


#: Most state-vector snapshots a single run will keep.  Four thousand points
#: is finer than any plot resolves and, at 717 states, costs about 23 MB --
#: two orders of magnitude below what an uncapped 20 Hz run over several
#: simulated hours would hold.
MAX_HISTORY_POINTS = 4000


@dataclass
class RunReport:
    t_end: float
    n_macro_steps: int
    n_rhs_evals: int
    solver_failures: int
    invariant_violations: list[dict] = field(default_factory=list)
    stiff_fallbacks: int = 0
    wall_seconds: float = 0.0
    aborted_at: float | None = None
    abort_reason: str = ""
    #: Recording rate actually used, which is the requested ``record_hz``
    #: unless that rate would have stored more snapshots than
    #: ``MAX_HISTORY_POINTS``; reported rather than applied silently, because
    #: a reader comparing two runs needs to know their time resolution
    #: differs.
    effective_record_hz: float = 0.0
    record_hz_reduced: bool = False

    def ok(self) -> bool:
        return self.solver_failures == 0 and not self.invariant_violations


class Orchestrator:
    """Owns the organism: its layout, its engines, its clock."""

    def __init__(
        self,
        engines: Iterable[BaseEngine],
        *,
        rng: np.random.Generator | None = None,
        config: dict | None = None,
        max_macro_dt: float = 0.05,
        record_hz: float = 20.0,
        solver: str = "LSODA",
        rtol: float = 3e-5,
        use_sparsity: bool = False,
    ):
        self.engines = sorted(engines, key=lambda e: e.order)
        names = [e.name for e in self.engines]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate engine names: {names}")
        self.layout = StateLayout()
        for e in self.engines:
            e.declare(self.layout)
        self.layout.seal()
        for e in self.engines:
            e.wire(self.layout)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.ctx = Context(rng=self.rng, trace=CausalTrace(), config=dict(config or {}))
        self.invariants: list[Invariant] = []
        self.max_macro_dt = max_macro_dt
        self.record_hz = record_hz
        self.solver = solver
        self.rtol = rtol
        self.use_sparsity = use_sparsity
        self._sparsity = None
        self._rhs_calls = 0
        self._last_obs: dict[str, float] = {}
        self.state = OrganismState.zeros(self.layout)
        self._continuous = [e for e in self.engines if type(e).rhs is not BaseEngine.rhs]
        self._pre = [e for e in self.engines if type(e).pre_rhs is not BaseEngine.pre_rhs]
        self._ticking = [e for e in self.engines if e.tick_hz]
        self._mutating = [e for e in self._ticking
                          if getattr(e, "mutates_state", True)]

    # ---- setup ----------------------------------------------------------
    def sample_parameters(self, *, perturb: bool = False) -> None:
        """Populate ctx.theta, either at nominal values or sampled from priors."""
        for e in self.engines:
            ps: ParamSet = e.params
            self.ctx.theta[ps.model_id] = ps.sampled(self.rng) if perturb else ps.nominal()

    def initialise(self) -> None:
        self.state = OrganismState.zeros(self.layout)
        self.state.identity = dict(self.ctx.config.get("identity", {}))
        if not self.ctx.theta:
            self.sample_parameters()
        for e in self.engines:
            e.initialise(self.state, self.ctx)
        self.state.enforce_bounds()
        self.state.snapshot()

    def add_invariant(self, inv: Invariant) -> None:
        self.invariants.append(inv)

    # ---- the right-hand side -------------------------------------------
    def _rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        self._rhs_calls += 1
        dy = np.zeros_like(y)
        # Engines read state through a lightweight view sharing ``y`` so that
        # all of them see the *same* instantaneous state: no stale-value lag.
        view = self.state
        prev_y, prev_t = view.y, view.t
        view.y, view.t = y, t
        try:
            for e in self._pre:
                e.pre_rhs(t, y, self.ctx)
            for e in self._continuous:
                e.rhs(t, y, dy, view, self.ctx)
        finally:
            view.y, view.t = prev_y, prev_t
        if not np.all(np.isfinite(dy)):
            bad = np.where(~np.isfinite(dy))[0]
            raise FloatingPointError(f"non-finite derivative at indices {bad[:8].tolist()}")
        return dy

    # ---- Jacobian sparsity ---------------------------------------------
    def detect_sparsity(self, *, probes: int = 3, eps: float = 1e-6):
        """Discover which state variables actually influence which derivatives.

        Probes the right-hand side at several states, so couplings that happen
        to be inactive at rest are not missed.  Two uses: handing the pattern
        to an implicit solver, and reading off the cross-scale coupling
        structure of the assembled organism, which ``coupling_report`` does.
        Measured on this model, LSODA's adaptive stiff/non-stiff switching beats
        a sparsity-aware implicit method, so this is off by default.
        """
        from scipy.sparse import csr_matrix

        n = self.layout.size
        pattern = np.zeros((n, n), dtype=bool)
        rng = np.random.default_rng(12345)
        states = [self.state.y.copy()]
        for _ in range(max(probes - 1, 0)):
            y = self.state.y.copy()
            lo, hi = self.layout.bounds()
            span = np.where(np.isfinite(hi - lo), np.minimum(hi - lo, 1.0), 1.0)
            y = np.clip(y + 0.1 * span * rng.random(n), lo, hi)
            states.append(y)
        for y0 in states:
            f0 = self._rhs(0.0, y0)
            for j in range(n):
                h = max(eps * abs(y0[j]), 1e-9)
                yp = y0.copy()
                yp[j] += h
                df = (self._rhs(0.0, yp) - f0) / h
                pattern[:, j] |= np.abs(df) > 1e-9
        # a variable always influences its own block's derivatives
        for b in self.layout.blocks():
            pattern[b.slice, b.slice] |= np.eye(b.size, dtype=bool)
        self._sparsity = csr_matrix(pattern)
        self._sparsity_density = float(pattern.sum()) / (n * n)
        return self._sparsity

    # ---- the clock ------------------------------------------------------
    def _event_times(self, t0: float, t1: float) -> list[float]:
        """Integration boundaries.

        Only ticks that change what the derivative depends on create a
        boundary.  Observer ticks are executed at the next boundary instead,
        which costs them a fraction of their nominal period in latency and
        saves the solver a restart.
        """
        ts: set[float] = set()
        for e in self._mutating:
            dt = 1.0 / float(e.tick_hz)
            k = math.floor(t0 / dt) + 1
            while k * dt <= t1 + 1e-12:
                ts.add(round(k * dt, 12))
                k += 1
        dt = self.max_macro_dt
        k = math.floor(t0 / dt) + 1
        while k * dt <= t1 + 1e-12:
            ts.add(round(k * dt, 12))
            k += 1
        ts.add(t1)
        return sorted(t for t in ts if t > t0 + 1e-15)

    def run(self, t_end: float, *,
            progress: Callable[[float], None] | None = None,
            wall_budget_s: float | None = None) -> RunReport:
        """Integrate to ``t_end``.

        ``wall_budget_s`` is a hard ceiling on real time.  A multiscale model
        can be driven into a regime where an adaptive solver makes almost no
        progress per step, and a simulator that responds to that by running
        indefinitely is unusable: the result is neither an answer nor an error.
        On exceeding the budget the run stops at the last completed step and
        the report says where and why, so the partial trajectory is still
        usable and the failure is visible.
        """
        return self._run(t_end, progress=progress, wall_budget_s=wall_budget_s)

    def _run(self, t_end: float, *, progress=None,
             wall_budget_s: float | None = None) -> RunReport:
        import time

        wall0 = time.perf_counter()
        report = RunReport(t_end=t_end, n_macro_steps=0, n_rhs_evals=0, solver_failures=0)
        atol = self.layout.atol()
        if self.use_sparsity and self._sparsity is None and self._continuous:
            self.detect_sparsity()
        jac_sparsity = (
            self._sparsity if (self.use_sparsity
                               and self.solver in ("BDF", "Radau", "trf")) else None
        )
        # Passing the argument at all, even as None, makes SciPy warn that it
        # has no effect for LSODA -- which is true, and is why it is omitted
        # rather than silenced.  The default solver is LSODA, so this warning
        # was being raised on every macro step of every run and then hidden by
        # a blanket UserWarning filter in the test configuration.
        sparsity_kw = {} if jac_sparsity is None else {
            "jac_sparsity": jac_sparsity}
        # Every snapshot is a copy of the *whole* state vector, so the history
        # grows as duration x record_hz x n_states.  At the default 20 Hz, a
        # six-hour run would store 432,000 copies of 717 doubles -- about
        # 2.5 GB -- to produce a report that plots a few hundred points.  The
        # rate is therefore capped by a point budget rather than trusted: a
        # short run keeps the resolution it asked for, and a long one is
        # thinned and says so in the report.
        span = max(t_end - self.state.t, 1e-9)
        rec_dt = max(1.0 / self.record_hz, span / MAX_HISTORY_POINTS)
        report.effective_record_hz = 1.0 / rec_dt
        report.record_hz_reduced = rec_dt > 1.0 / self.record_hz * (1.0 + 1e-9)
        if report.record_hz_reduced:
            self.ctx.note(
                f"recording thinned from {self.record_hz:g} Hz to "
                f"{report.effective_record_hz:.4g} Hz to keep the trajectory "
                f"within {MAX_HISTORY_POINTS} snapshots of the state vector")
        next_record = self.state.t + rec_dt
        t = self.state.t
        events = self._event_times(t, t_end)
        last_pct = -1

        for t_next in events:
            if t_next - t > 1e-15 and self._continuous:
                sol = solve_ivp(
                    self._rhs,
                    (t, t_next),
                    self.state.y,
                    method=self.solver,
                    rtol=self.rtol,
                    atol=atol,
                    dense_output=False,
                    # Only the end of the interval is wanted, and asking for
                    # only that is what keeps the run's memory bounded.  With
                    # neither `t_eval` nor `dense_output`, SciPy still returns
                    # every internal step it took: at 717 states and a stiff
                    # interval that needs tens of thousands of steps, `sol.y`
                    # alone reaches gigabytes, which is transient but real --
                    # it was the largest single allocation in the package and
                    # the reason a test could be killed by the out-of-memory
                    # killer on a machine with other work on it.  The states
                    # in between are already captured, at the rate the caller
                    # asked for, by `state.snapshot()` below.
                    t_eval=(t_next,),
                    **sparsity_kw,
                )
                if not sol.success:
                    # One retry with a stiff implicit method and looser tolerance.
                    report.stiff_fallbacks += 1
                    sol = solve_ivp(
                        self._rhs,
                        (t, t_next),
                        self.state.y,
                        method="Radau",
                        rtol=max(self.rtol * 10, 1e-4),
                        atol=atol * 10,
                        t_eval=(t_next,),
                        # the fallback is Radau, which does use it
                        **({"jac_sparsity": self._sparsity}
                           if self.use_sparsity and self._sparsity is not None
                           else {}),
                    )
                if sol.success:
                    self.state.y = np.ascontiguousarray(sol.y[:, -1])
                else:
                    report.solver_failures += 1
                    self.ctx.note(f"solver failed on [{t:.4f},{t_next:.4f}]: {sol.message}")
            self.state.t = t = t_next
            self.state.enforce_bounds()

            for e in self._ticking:
                dt = 1.0 / float(e.tick_hz)
                if e in self._mutating:
                    due = abs((t / dt) - round(t / dt)) < 1e-9
                else:
                    # an observer fires once its nominal period has elapsed
                    last = self._last_obs.get(e.name, self.state.t - dt)
                    due = (t - last) >= dt - 1e-9
                if due:
                    e.tick(t, dt, self.state, self.ctx)
                    self._last_obs[e.name] = t
            self.state.enforce_bounds()
            report.n_macro_steps += 1

            for inv in self.invariants:
                err = abs(inv.fn(self.state, self.ctx))
                if err > inv.tol:
                    report.invariant_violations.append(
                        {"name": inv.name, "t": t, "error": err, "tol": inv.tol}
                    )

            if t >= next_record - 1e-12:
                self.state.snapshot()
                next_record = t + rec_dt

            if wall_budget_s is not None and \
                    (time.perf_counter() - wall0) > wall_budget_s:
                report.aborted_at = t
                report.abort_reason = (
                    f"wall-clock budget of {wall_budget_s:g} s exhausted at "
                    f"simulated t={t:.1f} s of {t_end:.1f} s; the solver was "
                    f"averaging {self._rhs_calls / max(t, 1e-9):.0f} derivative "
                    "evaluations per simulated second, which means the organism "
                    "is in a regime the step controller cannot cross. Reduce "
                    "the dose, lower the resolution, or raise the budget")
                self.ctx.note(report.abort_reason)
                break

            if progress and t_end > 0:
                pct = int(100 * t / t_end)
                if pct != last_pct and pct % 10 == 0:
                    progress(t / t_end)
                    last_pct = pct

        if self.state.history and self.state.history[-1][0] < self.state.t:
            self.state.snapshot()
        report.n_rhs_evals = self._rhs_calls
        report.wall_seconds = time.perf_counter() - wall0
        return report

    # ---- introspection --------------------------------------------------
    def audit(self) -> list[dict]:
        rows: list[dict] = []
        for e in self.engines:
            rows.extend(e.params.audit())
        return rows

    def coupling_report(self) -> dict:
        """Which state blocks actually influence which, from the probed Jacobian."""
        if self._sparsity is None:
            self.detect_sparsity()
        P = self._sparsity.toarray()
        blocks = self.layout.blocks()
        edges = []
        for dst in blocks:
            for src in blocks:
                if dst.name == src.name:
                    continue
                sub = P[dst.slice, src.slice]
                if sub.any():
                    edges.append({"from": src.name, "to": dst.name,
                                  "links": int(sub.sum())})
        return {
            "state_variables": self.layout.size,
            "jacobian_density": round(self._sparsity_density, 5),
            "cross_block_couplings": sorted(edges, key=lambda e: -e["links"]),
        }

    def describe(self) -> str:
        lines = [self.layout.describe(), "", "engines:"]
        for e in self.engines:
            rate = f"{e.tick_hz} Hz" if e.tick_hz else "continuous"
            lines.append(f"  {e.order:>4} {e.name:<28} {rate:<14} {len(e.params)} params")
        return "\n".join(lines)
