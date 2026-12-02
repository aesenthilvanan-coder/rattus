"""The in vivo rat corpus: what the literature says a rat actually does.

Everything else in this package is a *parameter* of the organism.  This
subpackage is the opposite: it is the body of published rat observations that
the assembled organism is scored against.  Nothing here is read by an engine.
No engine may import it.  That separation is the point -- if the corpus fed
the engines, agreement with the corpus would stop being evidence of anything.

An observation is one number a rat produced under a stated intervention:

    InVivoObs(compound="haloperidol", dose_mg_kg=0.5, route="ip",
              endpoint="locomotion.distance", value=0.35, units="fraction",
              basis="fraction_of_vehicle", window_min=(0, 60), ...)

The fields that make an observation usable are the ones that are easy to drop:
the *basis* (is 0.35 a fraction of vehicle, a percentage of baseline, an
absolute count?), the *window* over which it was measured, the strain, and the
route.  A number without all four cannot be compared with a simulation, so the
constructor refuses it.

Provenance.  Rows entered by hand in these modules carry
``Evidence.NOMINAL`` and a ``source`` that names the assay and the consensus
they summarise.  They are hand-entered central tendencies of a literature, not
a primary-source extraction, and they exist so the scorecard has something to
run against on a clean checkout.  ``rattus ingest`` replaces them with rows
tagged ``Evidence.MEASURED`` carrying a real citation, and the scorecard
reports which class each score came from, so the two can never be confused in
a result.

    from rattus.data.literature import CORPUS
    CORPUS.for_compound("haloperidol")
    CORPUS.endpoints()
    CORPUS.coverage()
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Iterable, Iterator, Sequence

from ...core.provenance import Evidence

# ---------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------

#: How a reported number relates to the untreated animal.  A simulation can
#: only be compared with an observation once this is known.
BASES = {
    "fraction_of_vehicle",   # value / vehicle value, same study
    "percent_of_baseline",   # 100 * value / own pre-drug baseline
    "fraction_of_baseline",  # value / own pre-drug baseline
    "absolute",              # in the stated units
    "delta_absolute",        # treated minus vehicle, in the stated units
    "fraction_responding",   # proportion of animals showing the sign
    "latency_s",             # seconds to criterion
    "score",                 # ordinal rating scale
}

ROUTES = {"ip", "sc", "iv", "po", "icv", "im", "inhaled", "diet"}

#: Endpoint naming is `domain.measure`.  The domain says which engine's output
#: the scorecard must read; the measure says what to read from it.
DOMAINS = {
    "locomotion",     # distance, rearing, stereotypy, speed
    "dialysis",       # extracellular transmitter concentration
    "pk",             # plasma / brain exposure
    "occupancy",      # in vivo receptor occupancy
    "physiology",     # heart rate, pressure, temperature, respiration
    "endocrine",      # hormone concentrations
    "behaviour",      # discrete ethogram signs and test batteries
    "electro",        # firing rates, EEG band power
    "motor",          # rotarod, grip, gait, catalepsy
    "cognition",      # learning and memory tasks
    "nociception",    # thermal and mechanical thresholds
    "feeding",        # intake and body weight
    "binding",        # ex vivo affinity, kept here when measured in rat tissue
}


@dataclass(frozen=True)
class InVivoObs:
    """One published rat observation under one intervention."""

    compound: str
    endpoint: str
    value: float
    units: str
    basis: str
    dose_mg_kg: float
    route: str
    #: measurement window relative to dosing, in minutes; (0, 60) is the first hour
    window_min: tuple[float, float]
    strain: str = "Wistar"
    sex: str = "male"
    age_weeks: float = 9.0
    n: int = 8
    #: standard error of the reported value, in the same units
    sem: float | None = None
    #: brain region, for dialysis and occupancy endpoints
    region: str = ""
    evidence: Evidence = Evidence.NOMINAL
    source: str = ""
    citation: str = ""
    note: str = ""
    #: free-form assay conditions that change the number materially
    conditions: tuple[str, ...] = ()
    #: For an *absolute* concentration, whether the number is the total
    #: concentration in the matrix or the unbound one.  Empty means unstated,
    #: and an unstated binding basis makes an absolute concentration
    #: unscoreable rather than merely uncertain: the two differ by the free
    #: fraction, which for the compounds in this corpus is five- to
    #: twenty-fold, so reading one as the other is a larger error than any
    #: this model is trying to resolve.  Ratios and fold changes do not need
    #: it, because the factor cancels.
    binding_basis: str = ""
    #: Which statistic over ``window_min`` the value is: the peak effect, the
    #: mean across the window, or the value at its end.  Empty means unstated.
    #:
    #: It matters as much as the window itself.  A drug-challenge microdialysis
    #: value reported as percent of baseline is conventionally the peak, and
    #: for amphetamine in dorsal striatum this model's own trajectory peaks at
    #: 8.1x twenty-two minutes after dosing and has fallen to 1.7x by the end
    #: of a two-hour window -- so reading the wrong one is a fivefold error
    #: before the model has been judged at all.
    window_statistic: str = ""

    def __post_init__(self) -> None:
        if self.basis not in BASES:
            raise ValueError(
                f"{self.compound}/{self.endpoint}: basis {self.basis!r} is not one of "
                f"{sorted(BASES)}; a value whose relation to the untreated animal is "
                "unstated cannot be scored against a simulation"
            )
        if self.route not in ROUTES:
            raise ValueError(f"{self.compound}: unknown route {self.route!r}")
        domain = self.endpoint.split(".")[0]
        if domain not in DOMAINS:
            raise ValueError(
                f"{self.compound}: endpoint {self.endpoint!r} is in no known domain"
            )
        if len(self.window_min) != 2 or self.window_min[1] < self.window_min[0]:
            raise ValueError(f"{self.compound}/{self.endpoint}: bad window {self.window_min}")
        if not self.units:
            raise ValueError(f"{self.compound}/{self.endpoint}: units are required")
        if self.dose_mg_kg < 0:
            raise ValueError(f"{self.compound}: negative dose")
        if self.window_statistic not in ("", "peak", "mean", "endpoint"):
            raise ValueError(
                f"{self.compound}/{self.endpoint}: window_statistic "
                f"{self.window_statistic!r} is not one of 'peak', 'mean', "
                "'endpoint' or '' for unstated")
        if self.binding_basis not in ("", "total", "unbound"):
            raise ValueError(
                f"{self.compound}/{self.endpoint}: binding_basis "
                f"{self.binding_basis!r} is not one of 'total', 'unbound' or "
                "'' for unstated")

    # -- derived views ----------------------------------------------------
    @property
    def domain(self) -> str:
        return self.endpoint.split(".")[0]

    @property
    def measure(self) -> str:
        return self.endpoint.split(".", 1)[1]

    @property
    def midpoint_min(self) -> float:
        return 0.5 * (self.window_min[0] + self.window_min[1])

    def as_fold(self) -> float | None:
        """The observation expressed as a fold change on the untreated animal.

        Returns ``None`` when the basis cannot be converted -- an absolute
        count, a latency or a responder fraction is not a fold change, and
        inventing one is how a scorecard starts flattering itself.
        """
        if self.basis in ("fraction_of_vehicle", "fraction_of_baseline"):
            return self.value
        if self.basis == "percent_of_baseline":
            return self.value / 100.0
        return None

    def key(self) -> tuple:
        return (self.compound, self.endpoint, self.dose_mg_kg, self.route,
                self.region, self.window_min)

    def measured(self, citation: str, source: str = "") -> "InVivoObs":
        return replace(self, evidence=Evidence.MEASURED, citation=citation,
                       source=source or self.source)


# ---------------------------------------------------------------------------
# the corpus
# ---------------------------------------------------------------------------


class Corpus:
    """A queryable collection of in vivo observations.

    Later rows override earlier ones with the same key, which is what lets an
    ingested primary measurement replace a hand-entered consensus value
    in place rather than sitting beside it and being averaged with it.
    """

    def __init__(self, rows: Iterable[InVivoObs] = ()):
        self._rows: dict[tuple, InVivoObs] = {}
        self.extend(rows)

    # -- building ---------------------------------------------------------
    def add(self, obs: InVivoObs) -> None:
        self._rows[obs.key()] = obs

    def extend(self, rows: Iterable[InVivoObs]) -> None:
        for r in rows:
            self.add(r)

    def merge(self, other: "Corpus") -> "Corpus":
        c = Corpus(self._rows.values())
        c.extend(other)
        return c

    # -- access -----------------------------------------------------------
    def __iter__(self) -> Iterator[InVivoObs]:
        return iter(self._rows.values())

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def rows(self) -> list[InVivoObs]:
        return list(self._rows.values())

    def select(
        self,
        *,
        compound: str | None = None,
        compounds: Sequence[str] | None = None,
        domain: str | None = None,
        endpoint: str | None = None,
        route: str | None = None,
        region: str | None = None,
        evidence: Evidence | None = None,
        max_dose: float | None = None,
    ) -> list[InVivoObs]:
        out = []
        for r in self._rows.values():
            if compound and r.compound != compound:
                continue
            if compounds is not None and r.compound not in compounds:
                continue
            if domain and r.domain != domain:
                continue
            if endpoint and r.endpoint != endpoint:
                continue
            if route and r.route != route:
                continue
            if region and r.region != region:
                continue
            if evidence and r.evidence != evidence:
                continue
            if max_dose is not None and r.dose_mg_kg > max_dose:
                continue
            out.append(r)
        return sorted(out, key=lambda r: (r.compound, r.endpoint, r.dose_mg_kg))

    def for_compound(self, name: str) -> list[InVivoObs]:
        return self.select(compound=name)

    def compounds(self) -> list[str]:
        return sorted({r.compound for r in self._rows.values()})

    def endpoints(self) -> list[str]:
        return sorted({r.endpoint for r in self._rows.values()})

    def dose_response(
        self, compound: str, endpoint: str, *, route: str | None = None,
        region: str | None = None,
    ) -> list[InVivoObs]:
        """Every dose of one compound at one endpoint, in ascending order.

        A dose-response series is the unit a mechanistic model should be
        scored on: a single dose can be matched by a gain, a series can only
        be matched by the right shape.
        """
        rows = self.select(compound=compound, endpoint=endpoint, route=route,
                           region=region)
        return sorted(rows, key=lambda r: r.dose_mg_kg)

    def series(self) -> list[tuple[str, str, str, str]]:
        """All (compound, endpoint, route, region) groups with >= 2 doses."""
        groups: dict[tuple, int] = Counter()
        for r in self._rows.values():
            groups[(r.compound, r.endpoint, r.route, r.region)] += 1
        return sorted(k for k, n in groups.items() if n >= 2)

    # -- reporting --------------------------------------------------------
    def coverage(self) -> dict[str, object]:
        by_domain: dict[str, int] = Counter()
        by_evidence: dict[str, int] = Counter()
        by_compound: dict[str, int] = Counter()
        for r in self._rows.values():
            by_domain[r.domain] += 1
            by_evidence[r.evidence.value] += 1
            by_compound[r.compound] += 1
        return {
            "observations": len(self._rows),
            "compounds": len(by_compound),
            "endpoints": len(self.endpoints()),
            "dose_response_series": len(self.series()),
            "by_domain": dict(sorted(by_domain.items())),
            "by_evidence": dict(sorted(by_evidence.items())),
            "best_covered": [c for c, _ in by_compound.most_common(12)],
        }

    def describe(self) -> str:
        cov = self.coverage()
        lines = [
            f"in vivo corpus: {cov['observations']} observations, "
            f"{cov['compounds']} compounds, {cov['endpoints']} endpoints, "
            f"{cov['dose_response_series']} dose-response series",
            "  by domain:   " + ", ".join(
                f"{k}={v}" for k, v in cov["by_domain"].items()),
            "  by evidence: " + ", ".join(
                f"{k}={v}" for k, v in cov["by_evidence"].items()),
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

CORPUS = Corpus()


def _assemble() -> None:
    from . import (          # noqa: F401  (imported for their side effect)
        behaviour,
        cardiorespiratory,
        cognition,
        dialysis,
        electrophysiology,
        endocrine,
        locomotion,
        motor,
        nociception,
        occupancy,
        pkinetics,
        thermal,
    )

    for mod in (locomotion, dialysis, pkinetics, occupancy, cardiorespiratory,
                thermal, endocrine, behaviour, motor, cognition, nociception,
                electrophysiology):
        CORPUS.extend(mod.OBSERVATIONS)


_assemble()

__all__ = ["InVivoObs", "Corpus", "CORPUS", "BASES", "ROUTES", "DOMAINS"]
