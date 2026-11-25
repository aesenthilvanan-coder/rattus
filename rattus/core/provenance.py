"""Provenance and uncertainty metadata for every scalar in the organism model.

Design rule for the whole platform: a number without a stated origin is not
allowed into the organism state.  Each parameter therefore carries an
``Evidence`` tag saying whether it was measured, fitted, derived from theory,
or assumed, together with a spread that the uncertainty engine can sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterator, Mapping


class Evidence(str, Enum):
    """How a parameter value came to exist."""

    MEASURED = "measured"          # direct experimental measurement
    FITTED = "fitted"              # regression / calibration against data
    DERIVED = "derived"            # computed from theory + other parameters
    ALLOMETRIC = "allometric"      # scaled from another species / body size
    ASSUMED = "assumed"            # placeholder chosen for closure
    NOMINAL = "nominal"            # textbook order-of-magnitude value

    @property
    def rank(self) -> int:
        order = {
            Evidence.MEASURED: 0,
            Evidence.FITTED: 1,
            Evidence.DERIVED: 2,
            Evidence.ALLOMETRIC: 3,
            Evidence.NOMINAL: 4,
            Evidence.ASSUMED: 5,
        }
        return order[self]


# Confidence that may be attached to an engine's output.
class Confidence(str, Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    SPECULATIVE = "speculative"

    @property
    def rank(self) -> int:
        return {"high": 0, "moderate": 1, "low": 2, "speculative": 3}[self.value]

    @staticmethod
    def weakest(*items: "Confidence") -> "Confidence":
        if not items:
            return Confidence.SPECULATIVE
        return max(items, key=lambda c: c.rank)


@dataclass(frozen=True)
class Param:
    """A scalar biological parameter with units, provenance and spread.

    ``cv`` is the coefficient of variation used for log-normal sampling of
    strictly positive quantities; ``sd`` is used for quantities that may be
    zero or negative.  Exactly one of the two should be set.
    """

    value: float
    units: str
    evidence: Evidence
    source: str = ""
    cv: float | None = None
    sd: float | None = None
    lower: float | None = None
    upper: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.cv is not None and self.sd is not None:
            raise ValueError(f"{self.source}: give cv or sd, not both")
        if self.cv is not None and self.cv < 0:
            raise ValueError("cv must be >= 0")
        if self.cv and self.value <= 0:
            # A coefficient of variation is multiplicative, so it cannot
            # describe a parameter that is zero or negative -- and a
            # lognormal cannot be centred there either.  Caught here rather
            # than at sampling time: the alternative is what happened, which
            # is a parameter that works in every ordinary simulation and makes
            # every member of an ensemble fail, because sampling is the only
            # path that touches it.  A signed quantity takes ``sd``.
            raise ValueError(
                f"{self.source or 'parameter'}: cv={self.cv} with a "
                f"non-positive value ({self.value}); a coefficient of "
                "variation is multiplicative, so give sd= for a quantity "
                "that can be zero or negative")

    # ---- sampling -------------------------------------------------------
    def sample(self, rng) -> float:
        """Draw one realisation of this parameter."""
        if self.cv:
            if self.value <= 0:
                raise ValueError(
                    f"{self.source}: cv-based sampling needs value > 0 (got {self.value})"
                )
            sigma = math.sqrt(math.log1p(self.cv**2))
            mu = math.log(self.value) - 0.5 * sigma**2
            x = rng.lognormal(mu, sigma)
        elif self.sd:
            x = rng.normal(self.value, self.sd)
        else:
            x = self.value
        return self.clip(x)

    def clip(self, x: float) -> float:
        if self.lower is not None:
            x = max(self.lower, x)
        if self.upper is not None:
            x = min(self.upper, x)
        return x

    def with_value(self, v: float) -> "Param":
        return replace(self, value=v)

    def __float__(self) -> float:  # lets parameters be used directly in math
        return float(self.value)

    def describe(self) -> str:
        spread = f"cv={self.cv:.2f}" if self.cv else (f"sd={self.sd:g}" if self.sd else "point")
        return f"{self.value:g} {self.units} [{self.evidence.value}, {spread}] {self.source}"


class ParamSet(Mapping[str, Param]):
    """Immutable, named collection of parameters belonging to one model."""

    def __init__(self, model_id: str, params: Mapping[str, Param]):
        self.model_id = model_id
        self._p: dict[str, Param] = dict(params)
        self._nominal: dict[str, float] | None = None

    def __getitem__(self, k: str) -> Param:
        return self._p[k]

    def __iter__(self) -> Iterator[str]:
        return iter(self._p)

    def __len__(self) -> int:
        return len(self._p)

    def v(self, k: str) -> float:
        """Nominal value of a parameter."""
        return self._p[k].value

    def sampled(self, rng) -> dict[str, float]:
        """A dict of one sampled realisation of every parameter."""
        return {k: p.sample(rng) for k, p in self._p.items()}

    def nominal(self) -> dict[str, float]:
        """Nominal values of every parameter.

        Cached: this is read on the fallback path of ``BaseEngine.theta`` once
        per engine per derivative evaluation, and rebuilding the dict there was
        a measurable fraction of total runtime.  The set is immutable, so the
        cache cannot go stale.
        """
        if self._nominal is None:
            self._nominal = {k: p.value for k, p in self._p.items()}
        return self._nominal

    def worst_evidence(self) -> Evidence:
        return max(self._p.values(), key=lambda p: p.evidence.rank).evidence

    def audit(self) -> list[dict[str, Any]]:
        return [
            {
                "model": self.model_id,
                "name": k,
                "value": p.value,
                "units": p.units,
                "evidence": p.evidence.value,
                "source": p.source,
                "cv": p.cv,
                "sd": p.sd,
                "note": p.note,
            }
            for k, p in sorted(self._p.items())
        ]

    def merged(self, model_id: str, other: "ParamSet") -> "ParamSet":
        d = dict(self._p)
        d.update(other._p)
        return ParamSet(model_id, d)


@dataclass
class CausalTrace:
    """Ordered record of the mechanistic steps behind a prediction."""

    steps: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        engine: str,
        statement: str,
        *,
        quantities: Mapping[str, Any] | None = None,
        evidence: Evidence = Evidence.DERIVED,
        confidence: Confidence = Confidence.MODERATE,
        depends_on: list[str] | None = None,
    ) -> None:
        self.steps.append(
            {
                "index": len(self.steps) + 1,
                "engine": engine,
                "statement": statement,
                "quantities": dict(quantities or {}),
                "evidence": evidence.value,
                "confidence": confidence.value,
                "depends_on": list(depends_on or []),
            }
        )

    def overall_confidence(self) -> Confidence:
        if not self.steps:
            return Confidence.SPECULATIVE
        return Confidence.weakest(*[Confidence(s["confidence"]) for s in self.steps])

    def render(self) -> str:
        out = []
        for s in self.steps:
            q = ", ".join(f"{k}={_fmt(v)}" for k, v in s["quantities"].items())
            line = f"{s['index']:>2}. [{s['engine']}] {s['statement']}"
            if q:
                line += f"\n      {q}"
            line += f"\n      evidence={s['evidence']} confidence={s['confidence']}"
            out.append(line)
        return "\n".join(out)

    def as_dict(self) -> list[dict[str, Any]]:
        return list(self.steps)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1e4 or abs(v) < 1e-3:
            return f"{v:.3e}"
        return f"{v:.4g}"
    return str(v)
