"""The twin scorecard: the organism run against the whole in vivo corpus.

This is the only module that is allowed to compare a simulation with the
literature, and it is deliberately the most pessimistic component in the
platform.  Its job is not to show that the model works.  Its job is to produce,
for every published rat observation it can address, a number saying how far the
model is from it, and to refuse to produce a number at all where the model has
no structure capable of representing the measurement.

Three rules make the resulting score mean something.

**No endpoint may be scored by a reader that knows the compound.**  A reader
receives the treated and vehicle simulations and the observation's metadata.
It may read model outputs and compute a ratio.  It may not branch on the
compound name.  A test enforces this by inspecting the readers' bytecode for
loads of the compound name field.

**Out of scope is reported, not scored.**  The model has no nociceptive
pathway, no hippocampal place code and no task representation, so tail-flick
latency and water-maze acquisition cannot be predicted from it.  Those
observations are counted as out of scope with the reason attached.  A model
that quietly scored them by mapping them onto some loosely related internal
variable would report a better aggregate and mean less.

**A series is scored as a series.**  For endpoints whose units the model
cannot match -- an ordinal stereotypy rating, a bar-descent latency in
seconds, a count of head twitches per thirty minutes -- the magnitude is not
comparable, but the *ordering across doses* is.  Those are scored by rank
correlation within the series, and marked ``rank`` so the two kinds of score
are never pooled into one headline figure.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .core.parallel import default_workers, run_tasks
from .core.provenance import Evidence
from .data.literature import CORPUS, Corpus, InVivoObs
from .data.literature.structures import STRUCTURES, UNSTRUCTURED
from .organism import (
    CompoundSpec,
    DoseSpec,
    ExperimentConfig,
    Individual,
    SimulationResult,
    VEHICLE,
    VirtualRat,
)

# ---------------------------------------------------------------------------
# scope
# ---------------------------------------------------------------------------


class OutOfScope(Exception):
    """The model has no structure that represents this measurement."""


#: Which resolution each corpus domain needs.  Running a PK observation at
#: integrated resolution would assemble an arena and an ethogram to read a
#: plasma concentration, which costs about twenty times as much and cannot
#: change the answer.
DOMAIN_RESOLUTION = {
    "pk": "molecular",
    "occupancy": "molecular",
    "dialysis": "organ",
    "physiology": "organ",
    "endocrine": "organ",
    "locomotion": "integrated",
    "behaviour": "integrated",
    "motor": "integrated",
    "cognition": "integrated",
    # Organ resolution, not integrated: the dorsal horn needs the
    # receptor populations and the spinal transmitter tone, and nothing
    # from the arena, the limb model or the ethogram.  Sixty-seven rows
    # at integrated resolution would make this the most expensive
    # domain in the corpus to score, and would pay for a behavioural
    # simulation no analgesia reader looks at.
    "nociception": "organ",
}

_RESOLUTION_RANK = {"molecular": 0, "cellular": 1, "organ": 2, "integrated": 3}

#: Regions that have their own transmitter pool in the model.  A dialysis
#: observation in a region that shares a pool with another is still scored,
#: because the pool is the model's claim about that transmitter, but the
#: aliasing is recorded so the result is not read as regional resolution the
#: model does not have.
_POOL_FOR = {
    ("dopamine", "dorsal_striatum"): ("DA_dorsal_striatum", False),
    ("dopamine", "nucleus_accumbens"): ("DA_accumbens", False),
    ("dopamine", "prefrontal_cortex"): ("DA_cortex", False),
    ("dopamine", "substantia_nigra"): ("DA_midbrain", False),
    ("dopamine", "amygdala"): ("DA_extrastriatal", False),
    ("serotonin", "prefrontal_cortex"): ("5HT_forebrain", True),
    ("serotonin", "hippocampus"): ("5HT_forebrain", True),
    ("serotonin", "dorsal_striatum"): ("5HT_forebrain", True),
    ("noradrenaline", "prefrontal_cortex"): ("NE_forebrain", False),
    ("noradrenaline", "hippocampus"): ("NE_forebrain", True),
    ("acetylcholine", "prefrontal_cortex"): ("ACh_cortex", False),
    ("acetylcholine", "dorsal_striatum"): ("ACh_striatum", False),
    ("acetylcholine", "hippocampus"): ("ACh_cortex", True),
    ("histamine", "prefrontal_cortex"): ("HA_forebrain", False),
    ("adenosine", "prefrontal_cortex"): ("ADO_forebrain", False),
}

#: Tolerances used to turn an absolute difference into a normalised one, per
#: endpoint.  These are the scale on which the measurement itself is
#: reproducible between laboratories: a 15 bpm difference in drug-induced
#: heart-rate change is within the spread of the published values, a 60 bpm
#: difference is not.  They are not fitted and they do not change with the
#: model.
_DELTA_SCALE = {
    "physiology.heart_rate": 15.0,            # bpm
    "physiology.mean_arterial_pressure": 6.0,  # mmHg
    "physiology.qtc": 5.0,                     # ms
    "physiology.core_temperature": 0.3,        # degC
}


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------

Reader = Callable[[SimulationResult, SimulationResult, InVivoObs], float]


#: Fold change within which a value is treated as *no effect* rather than as a
#: direction, on either side of the comparison.
#:
#: Three per cent, set by what the corpus's own null results look like.  A
#: paper reporting no significant effect is entered here as the number it
#: printed, so reboxetine's locomotion appears as 0.98 of vehicle, amphetamine's
#: grip strength as 1.02 and ibuprofen's tail-flick latency as 1.02.  Those are
#: null results, and a band below them would read a null *observation* as a
#: direction -- the same error as reading a null prediction as one, pointing
#: the other way.  The next effects up are 4% and are plausibly real, so the
#: band sits between them.
SIGN_DEAD_BAND = 0.03


def _direction(fold: float) -> int:
    """-1, 0 or +1: down, no effect, up."""
    if fold > 1.0 + SIGN_DEAD_BAND:
        return 1
    if fold < 1.0 - SIGN_DEAD_BAND:
        return -1
    return 0


def _directions_agree(pred_fold: float, obs_fold: float) -> bool:
    """Whether a prediction and an observation point the same way.

    The test used to be ``(pred >= 1) == (obs >= 1)``, which puts *no effect*
    and *an increase* on the same side of the comparison.  A model that
    predicted a pool would not move at all therefore scored a directional
    success against a measured doubling, and 32 of 217 scored rows were
    collecting agreement that way: the headline figure read 91.5% where the
    dead-banded one was 73.7%.

    Predicting nothing where something happens is a directional failure, not a
    neutral outcome, so a flat prediction agrees only with a flat observation.
    This lowers the number, which is the point -- it was measuring the wrong
    thing in the flattering direction.
    """
    return _direction(pred_fold) == _direction(obs_fold)


def _ratio(treated: float | None, vehicle: float | None, obs: InVivoObs) -> float:
    """Express a treated/vehicle ratio in the observation's own basis."""
    if treated is None or vehicle is None:
        raise OutOfScope("the model did not report this quantity")
    if vehicle <= 0:
        raise OutOfScope("the vehicle animal's value is zero, so no ratio exists")
    r = treated / vehicle
    return 100.0 * r if obs.basis == "percent_of_baseline" else r


def _behaviour(res: SimulationResult, key: str) -> float | None:
    v = res.behaviour.get(key)
    return None if v is None else float(v)


def _ethogram(res: SimulationResult, state: str) -> float:
    for row in res.ethogram:
        if row["state"] == state:
            return float(row["fraction"])
    return 0.0


def _ethogram_entries(res: SimulationResult, state: str) -> float:
    for row in res.ethogram:
        if row["state"] == state:
            return float(row.get("entries", 0))
    return 0.0


def read_locomotion(t, v, obs):
    return _ratio(_behaviour(t, "distance_travelled_cm"),
                  _behaviour(v, "distance_travelled_cm"), obs)


def read_rearing(t, v, obs):
    return _ratio(_ethogram_entries(t, "rear") or 1e-9,
                  _ethogram_entries(v, "rear") or 1e-9, obs)


def read_stereotypy(t, v, obs):
    # an ordinal rating has no model counterpart in its own units; the
    # occupancy fraction is monotone in the same underlying quantity, so the
    # series is scored by rank and never by magnitude
    return _ethogram(t, "stereotypy")


#: What statistic to take over an observation's window when the row does not
#: say.  A drug-challenge microdialysis value reported as percent of baseline
#: is conventionally the peak effect, which is why this is the default.
#:
#: The convention is the justification, not the score.  What it replaces was
#: not a window statistic at all: the reader took the concentration at the end
#: of the simulation and compared it with a number measured over a two-hour
#: window, ignoring the window the row states.  For amphetamine in dorsal
#: striatum the model peaks at 8.1x twenty-two minutes after dosing -- which is
#: when microdialysis sees amphetamine peak -- and has fallen to 1.7x by two
#: hours, against a measured 11.5x.  The old reading was wrong by sevenfold
#: before the model had been judged, and in the direction that made the model
#: look worse, which is why it survived so long.
DEFAULT_WINDOW_STATISTIC = "peak"


def _window_fold(t, v, obs, pool: str) -> float:
    """Treated-over-vehicle fold for ``pool``, as a statistic over the window.

    The vehicle is reduced to its own mean over the window first: an untreated
    animal is stationary by construction here, so its mean is its level, and
    using it rather than a matched instant keeps a stray solver step in the
    vehicle run from moving the ratio.
    """
    key = f"transmitter_{pool}_uM"
    # `getattr` rather than attribute access: a cached run from before the
    # trajectories were retained, or any other result without them, has to
    # come back as a stated out-of-scope rather than as an opaque failure.
    t_ts = getattr(t, "timeseries", None) or {}
    v_ts = getattr(v, "timeseries", None) or {}
    tt = np.asarray(t_ts.get("neural_time_h", []), dtype=float)
    ct = np.asarray(t_ts.get(key, []), dtype=float)
    cv = np.asarray(v_ts.get(key, []), dtype=float)
    if tt.size == 0 or ct.size != tt.size or cv.size == 0:
        raise OutOfScope(
            f"no recorded trajectory for {pool}, so the observation's window "
            "cannot be honoured")
    base = float(cv.mean())
    if base <= 0:
        raise OutOfScope("the vehicle animal's level is zero, so no ratio exists")

    lo, hi = obs.window_min
    minutes = tt * 60.0
    inside = (minutes >= lo - 1e-9) & (minutes <= hi + 1e-9)
    if not inside.any():
        raise OutOfScope(
            f"the simulation covers {minutes[-1]:.0f} min and the observation's "
            f"window is {lo:.0f}-{hi:.0f} min, which it does not reach")
    fold = ct[inside] / base

    stat = obs.window_statistic or DEFAULT_WINDOW_STATISTIC
    if stat == "peak":
        # the extremum, on whichever side of baseline the effect lies, so that
        # a suppression is read as a trough rather than as its own rebound
        return float(fold.max() if abs(fold.max() - 1.0) >= abs(fold.min() - 1.0)
                     else fold.min())
    if stat == "mean":
        return float(fold.mean())
    return float(fold[-1])


def read_dialysis(t, v, obs):
    transmitter = obs.measure
    key = (transmitter, obs.region)
    if key not in _POOL_FOR:
        raise OutOfScope(
            f"no model pool represents {transmitter} in {obs.region or 'an unstated region'}")
    pool, _alias = _POOL_FOR[key]
    r = _window_fold(t, v, obs, pool)
    return 100.0 * r if obs.basis == "percent_of_baseline" else r


def read_occupancy(t, v, obs):
    target = obs.measure
    best = None
    for row in t.occupancy:
        site = row["site"]
        name, _, region = site.partition("@")
        if name != target:
            continue
        if obs.region and region != obs.region:
            continue
        best = max(best or 0.0, float(row.get("drug_occupancy", 0.0)))
    if best is None:
        # the target is in the panel but this run produced no interaction with
        # it, which is itself a prediction: zero occupancy
        if any(target == tgt for tgt in _panel_targets()):
            return 0.0
        raise OutOfScope(f"{target} is not in the model's target panel")
    return best


def _panel_targets() -> set[str]:
    from .data.reference import TARGETS
    return set(TARGETS)


#: Absolute-concentration measures, which cannot be scored unless the
#: observation says whether its number is the total or the unbound
#: concentration.  See :data:`UNSTATED_BINDING_BASIS`.
CONCENTRATION_MEASURES = frozenset({"cmax_plasma"})

UNSTATED_BINDING_BASIS = (
    "the observation gives an absolute plasma concentration but does not say "
    "whether it is the total or the unbound concentration, and the two differ "
    "by the free fraction -- five- to twentyfold for these compounds. Read as "
    "total, this corpus's hand-entered Cmax rows sit about sevenfold below "
    "what their own doses and physiology-derived volumes imply; read as "
    "unbound they agree to within a tenth. Choosing the reading that scores "
    "better would be fitting the meaning of the data to the model, so the row "
    "is refused until a source states its basis: `rattus ingest` supplies "
    "rows that do"
)


def read_pk(t, v, obs):
    m = obs.measure
    if m == "cmax_plasma":
        cmax = _need(t.exposure.get("plasma_cmax_uM"), "plasma Cmax")
        if obs.binding_basis == "unbound":
            # The peak unbound concentration, not the unbound concentration at
            # the end of the run: protein binding is linear here, so it is the
            # peak total times the free fraction.
            fu = (t.disposition or {}).get("fu_plasma")
            if not fu:
                raise OutOfScope("no free fraction to convert Cmax to unbound")
            return cmax * float(fu)
        return cmax
    if m == "half_life":
        return _terminal_half_life(t)
    if m == "kp_uu_brain":
        d = t.disposition or {}
        return _need(d.get("kp_uu_brain") or d.get("Kp_uu_brain"), "Kp,uu")
    if m == "kp_brain_total":
        b = t.exposure.get("brain_total_uM_final")
        p = t.exposure.get("plasma_total_uM_final")
        if not b or not p:
            raise OutOfScope("no terminal brain and plasma concentration")
        return b / p
    if m == "fu_plasma":
        d = t.disposition or {}
        return _need(d.get("fu_plasma"), "unbound fraction")
    if m == "clearance":
        d = t.disposition or {}
        return _need(d.get("CL_systemic_mL_per_min_per_kg"),
                     "systemic clearance")
    if m == "bioavailability_oral":
        raise OutOfScope(
            "oral bioavailability needs a first-pass simulation of the same "
            "dose given intravenously, which the single-run scorecard does not "
            "perform")
    raise OutOfScope(f"no reader for pk.{m}")


_BODY_KG = 0.3


def _need(v, what: str) -> float:
    if v is None:
        raise OutOfScope(f"the model did not report {what}")
    return float(v)


def _terminal_half_life(res: SimulationResult) -> float:
    ts = res.timeseries
    t = np.asarray(ts.get("time_h", []), dtype=float)
    c = np.asarray(ts.get("plasma_uM", []), dtype=float)
    if t.size < 6 or c.max() <= 0:
        raise OutOfScope("no plasma trajectory to fit a terminal slope to")
    k = int(np.argmax(c))
    t, c = t[k:], c[k:]
    keep = c > 0.02 * c[0]
    t, c = t[keep], c[keep]
    if t.size < 4:
        raise OutOfScope(
            "the elimination phase is shorter than the recording interval")
    # last half of the post-peak trajectory, which is where the terminal phase is
    j = t.size // 2
    slope = np.polyfit(t[j:], np.log(c[j:]), 1)[0]
    if slope >= 0:
        raise OutOfScope(
            "plasma concentration is not yet falling, so no terminal half-life "
            "is defined over the simulated window")
    return float(math.log(2.0) / -slope)


def read_physiology(t, v, obs):
    m = obs.measure
    st, sv = t.systemic, v.systemic
    if m == "heart_rate":
        return _need(st.get("heart_rate_bpm"), "heart rate") - _need(
            sv.get("heart_rate_bpm"), "heart rate")
    if m == "mean_arterial_pressure":
        return _need(st.get("mean_arterial_pressure_mmHg"), "pressure") - _need(
            sv.get("mean_arterial_pressure_mmHg"), "pressure")
    if m == "qtc":
        return _need(st.get("QTc_ms"), "QTc") - _need(sv.get("QTc_ms"), "QTc")
    if m == "core_temperature":
        return _need(st.get("core_temperature_c"), "temperature") - _need(
            sv.get("core_temperature_c"), "temperature")
    if m == "respiratory_rate":
        return _ratio(st.get("respiratory_rate_per_min"),
                      sv.get("respiratory_rate_per_min"), obs)
    if m == "arterial_oxygen_saturation":
        raise OutOfScope(
            "the model carries ventilation but no gas exchange, so arterial "
            "saturation is not a state variable")
    raise OutOfScope(f"no reader for physiology.{m}")


_HORMONE_KEY = {
    "prolactin": "prolactin_ng_ml",
    "corticosterone": "corticosterone_ng_ml",
    "acth": "acth_pg_ml",
    "tsh": "tsh_ng_ml",
    "oxytocin": "oxytocin_pg_ml",
    "insulin": "insulin_ng_ml",
    "glucose": "glucose_mM",
    "leptin": "leptin_ng_ml",
}


def read_endocrine(t, v, obs):
    m = obs.measure
    if m not in _HORMONE_KEY:
        raise OutOfScope(
            f"{m} is not one of the hormones the endocrine engine integrates")
    k = _HORMONE_KEY[m]
    return _ratio(t.endocrine.get(k), v.endocrine.get(k), obs)


_SIGN_STATE = {
    "head_twitch": "head_twitch",
    "wet_dog_shake": "wet_dog_shake",
    "yawn": "yawn",
    "freezing": "freeze",
    "grooming": "groom",
    "social_interaction": "social",
}


def read_behaviour(t, v, obs):
    m = obs.measure
    if m in _SIGN_STATE:
        state = _SIGN_STATE[m]
        if m in ("head_twitch", "wet_dog_shake", "yawn"):
            return _ethogram_entries(t, state)
        if obs.basis in ("fraction_of_vehicle", "percent_of_baseline"):
            return _ratio(_ethogram(t, state) or 1e-9,
                          _ethogram(v, state) or 1e-9, obs)
        return _ethogram(t, state)
    if m in ("flat_body_posture", "forepaw_treading"):
        raise OutOfScope(
            "the ethogram has no posture states for the 5-HT1A syndrome; "
            "adding them needs a postural model, not a new rate")
    if m == "prepulse_inhibition":
        raise OutOfScope(
            "prepulse inhibition needs a startle circuit with a prepulse "
            "gating pathway, which the 51-node network does not contain")
    if m == "startle_amplitude":
        raise OutOfScope("no startle circuit in the model")
    if m == "open_arm_time":
        return _need(t.environment.get("centre_time_fraction"),
                     "arena occupancy")
    if m == "immobility_time":
        raise OutOfScope(
            "forced-swim immobility needs a swim task; the arena the model "
            "simulates is a dry open field and the two are not the same measure")
    if m == "self_administration":
        raise OutOfScope(
            "self-administration needs an operant schedule and a drug-delivery "
            "contingency, which is an experimental apparatus the model does "
            "not simulate")
    raise OutOfScope(f"no reader for behaviour.{m}")


def read_motor(t, v, obs):
    m = obs.measure
    if m in ("catalepsy_latency", "catalepsy_fraction"):
        # the index is monotone in the same quantity as bar-descent latency but
        # is not in seconds; scored by rank within the series
        return _need(_behaviour(t, "catalepsy_index"), "catalepsy index")
    if m == "stride_length":
        return _ratio(t.gait.get("stride_length_cm"),
                      v.gait.get("stride_length_cm"), obs)
    if m == "stride_frequency":
        return _ratio(t.gait.get("freq_hz"), v.gait.get("freq_hz"), obs)
    if m == "tremor":
        return _ethogram(t, "tremor")
    if m == "rotarod_latency":
        raise OutOfScope(
            "the rotarod needs a balance task on a moving substrate; the limb "
            "model is sagittal and has no balance controller")
    if m == "grip_strength":
        raise OutOfScope("no isometric force model")
    if m == "contralateral_rotation":
        raise OutOfScope(
            "rotation needs a unilaterally lesioned organism; the lesion is "
            "representable but is a separate experiment, not a dose of a drug")
    raise OutOfScope(f"no reader for motor.{m}")


def read_cognition(t, v, obs):
    m = obs.measure
    if m == "conditioned_approach":
        return _ratio(t.cognition.get("max_learned_value"),
                      v.cognition.get("max_learned_value"), obs)
    if m == "progressive_ratio_breakpoint":
        raise OutOfScope(
            "breakpoint needs an operant schedule with an escalating response "
            "requirement, which the model does not simulate")
    raise OutOfScope(
        f"cognition.{m} needs a task representation (a rule, a delay buffer or "
        "a place code) that the model does not have")


#: Domains no reader can ever score, and why.
#:
#: These are not failures and not gaps in the corpus: they are endpoints the
#: organism has no mechanism for, so no simulation of it can produce them.
#: Naming them here rather than only raising inside the reader has a practical
#: effect -- the planner does not schedule simulations whose every observation
#: is unscoreable.
#:
#: Nociception was the only entry and is no longer one.  The organism now has
#: a dorsal horn, so its sixty-seven analgesia rows are scored rather than
#: refused, and what used to be written here is in `rattus/engines/nociception.py`
#: instead.
UNREPRESENTED_DOMAINS: dict[str, str] = {}


#: Which preparation each nociception endpoint is measured in.  The
#: preparation is part of the measurement and not a detail of it: a
#: gabapentinoid does nothing to a naive tail flick and reverses nerve-injury
#: allodynia, and a cyclooxygenase inhibitor does nothing to a naive threshold
#: and raises an inflamed one, so scoring either against the wrong preparation
#: would be scoring a different experiment.
#:
#: A vehicle animal is run in the same preparation as its treated counterpart,
#: because the corpus reports these as a fraction of vehicle and in an
#: allodynia study the vehicle animal is nerve-injured too.
NOCICEPTION_PREPARATION: dict[str, str] = {
    "nociception.tail_flick_latency": "naive",
    "nociception.hot_plate_latency": "naive",
    "nociception.von_frey_threshold": "naive",
    "nociception.von_frey_threshold_inflamed": "inflamed",
    "nociception.formalin_phase1": "inflamed",
    "nociception.formalin_phase2": "inflamed",
    "nociception.mechanical_allodynia_snl": "nerve_injury",
}

#: Which drive each endpoint reads, and whether the measured quantity rises or
#: falls when the dorsal horn is inhibited.
#:
#: The sign is the part worth stating.  A latency and a withdrawal threshold
#: both go *up* under an analgesic, so they vary inversely with dorsal-horn
#: output.  Formalin phases are counts of pain behaviour and go *down*, so they
#: vary with it directly.  Getting that backwards would make every analgesic in
#: the corpus score as a hyperalgesic on eight rows and nothing in the
#: magnitude would reveal it.
_NOCI_READ: dict[str, tuple[str, bool]] = {
    "nociception.tail_flick_latency": ("tail_flick", True),
    "nociception.hot_plate_latency": ("hot_plate", True),
    "nociception.von_frey_threshold": ("mechanical", True),
    "nociception.von_frey_threshold_inflamed": ("mechanical", True),
    "nociception.mechanical_allodynia_snl": ("mechanical", True),
    "nociception.formalin_phase1": ("mechanical", False),
    "nociception.formalin_phase2": ("mechanical", False),
}


#: What each assay's cut-off allows the reported ratio to reach.
#:
#: These are properties of the apparatus.  A radiant-heat tail flick with a
#: ten-second cut-off on a baseline near three seconds cannot report more than
#: about 3.4; a 52-degree hot plate cut off at sixty seconds on a baseline near
#: twenty cannot report more than about 3.0; a von Frey series runs out of
#: filaments.  The corpus's own maxima sit exactly at these values, which is
#: what censoring looks like.
NOCICEPTION_ASSAY_CEILING: dict[str, float] = {
    "nociception.tail_flick_latency": 3.4,
    "nociception.hot_plate_latency": 3.0,
    "nociception.von_frey_threshold": 4.0,
    "nociception.von_frey_threshold_inflamed": 4.0,
    "nociception.mechanical_allodynia_snl": 4.0,
}


def read_nociception(t, v, obs):
    """Latency, threshold or pain behaviour, as a fraction of vehicle.

    Read over the window the row states, like every other trajectory endpoint
    here, and for the same reason: an analgesic's effect peaks and then wanes,
    and the value at the end of the run is a different quantity from the one
    the paper reports.

    A latency is inversely proportional to dorsal-horn output, which is what
    `latency_exponent` being one means: a reflex fires when an integrator
    crosses a threshold, so for a constant stimulus the time to cross goes as
    the reciprocal of the rate.
    """
    spec = _NOCI_READ.get(obs.endpoint)
    if spec is None:
        raise OutOfScope(
            f"{obs.endpoint} is a nociception endpoint this model has no "
            "readout for")
    drive, inverse = spec
    key = f"noci_{drive}_drive"
    ceiling = NOCICEPTION_ASSAY_CEILING.get(obs.endpoint)
    t_ts = getattr(t, "timeseries", None) or {}
    v_ts = getattr(v, "timeseries", None) or {}
    tt = np.asarray(t_ts.get("noci_time_h", []), dtype=float)
    ct = np.asarray(t_ts.get(key, []), dtype=float)
    cv = np.asarray(v_ts.get(key, []), dtype=float)
    if tt.size == 0 or ct.size != tt.size or cv.size == 0:
        raise OutOfScope(
            "no recorded dorsal-horn trajectory, so the observation's window "
            "cannot be honoured")
    base = float(cv.mean())
    if base <= 0:
        raise OutOfScope("the vehicle animal's dorsal-horn drive is zero")

    lo, hi = obs.window_min
    minutes = tt * 60.0
    inside = (minutes >= lo - 1e-9) & (minutes <= hi + 1e-9)
    if not inside.any():
        raise OutOfScope(
            f"the simulation covers {minutes[-1]:.0f} min and the "
            f"observation's window is {lo:.0f}-{hi:.0f} min")
    ratio = ct[inside] / base
    # peak effect over the window, which is what an analgesia time course is
    # reported at; for an inverse endpoint the peak effect is the trough of
    # the drive
    eff = float(ratio.min()) if inverse else float(ratio.max())
    if inverse:
        if eff <= 0:
            raise OutOfScope("dorsal-horn drive reached zero, so a latency "
                             "ratio is unbounded rather than large")
        ratio = eff ** -1.0
        # The cut-off is the assay's, not the animal's, and it belongs here
        # rather than in the engine for that reason.  A tail-flick study stops
        # the lamp at ten seconds to avoid burning the rat, so a drug that
        # would have produced a thirty-second latency is recorded at ten, and
        # every value in the corpus is censored at that ceiling.  Comparing an
        # uncensored prediction with a censored observation would score the
        # ceiling as a model error.
        return min(ratio, ceiling) if ceiling else ratio
    return eff


READERS: dict[str, Reader] = {
    "locomotion.distance": read_locomotion,
    "locomotion.rearing": read_rearing,
    "locomotion.stereotypy": read_stereotypy,
    "dialysis": read_dialysis,
    "occupancy": read_occupancy,
    "pk": read_pk,
    "physiology": read_physiology,
    "endocrine": read_endocrine,
    "behaviour": read_behaviour,
    "motor": read_motor,
    "cognition": read_cognition,
    "nociception": read_nociception,
}

#: Endpoints scored by rank within a dose series rather than by magnitude,
#: because the model's output is monotone in the measured quantity but is not
#: in the same units.
RANK_ONLY = {
    "locomotion.stereotypy",
    "motor.catalepsy_latency",
    "motor.catalepsy_fraction",
    "motor.tremor",
    "behaviour.head_twitch",
    "behaviour.wet_dog_shake",
    "behaviour.yawn",
    "behaviour.freezing",
    "cognition.conditioned_approach",
}


def reader_for(obs: InVivoObs) -> Reader:
    # Refused here rather than inside the reader, so that the refusal is
    # visible before any simulation is scheduled, the same way an endpoint with
    # no mechanism is.  The row is unscoreable because of what it fails to say,
    # not because of anything the simulation did.
    if (obs.measure in CONCENTRATION_MEASURES and obs.basis == "absolute"
            and not obs.binding_basis):
        raise OutOfScope(UNSTATED_BINDING_BASIS)
    if obs.endpoint in READERS:
        return READERS[obs.endpoint]
    if obs.domain in READERS:
        return READERS[obs.domain]
    raise OutOfScope(f"no reader for {obs.endpoint}")


# ---------------------------------------------------------------------------
# run planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunRequest:
    """One simulation that several observations will be scored against."""

    compound: str
    dose_mg_kg: float
    route: str
    resolution: str
    hours: float
    #: which nociceptive preparation the animal is in; "naive" for everything
    #: outside the analgesia domain, and part of the cache key because two
    #: preparations are two different experiments
    preparation: str = "naive"

    def key(self) -> str:
        return (f"{self.compound}|{self.dose_mg_kg:g}|{self.route}|"
                f"{self.resolution}|{self.hours:g}|{self.preparation}")


def plan(corpus: Corpus, *, domains: Sequence[str] | None = None,
         compounds: Sequence[str] | None = None,
         max_hours: float = 4.0) -> tuple[list[RunRequest], list[InVivoObs]]:
    """Group the corpus into the smallest set of simulations that covers it.

    One simulation serves every observation that shares a compound, dose and
    route, as long as it is run at a resolution deep enough and for long enough
    to cover the latest measurement window.  Requests are merged upwards, so
    an observation needing the arena pulls the whole group to integrated
    resolution rather than causing a second run.
    """
    wanted: dict[tuple[str, float, str, str], dict[str, float]] = {}
    scope: list[InVivoObs] = []
    for obs in corpus:
        if obs.compound == "vehicle":
            continue
        if domains and obs.domain not in domains:
            continue
        if compounds and obs.compound not in compounds:
            continue
        if obs.compound in UNSTRUCTURED or obs.compound not in STRUCTURES:
            scope.append(obs)
            continue
        if obs.domain in UNREPRESENTED_DOMAINS:
            # in scope for reporting, but nothing to simulate for it
            scope.append(obs)
            continue
        res = DOMAIN_RESOLUTION.get(obs.domain, "integrated")
        hours = min(max(0.5, (obs.window_min[1] + 20.0) / 60.0), max_hours)
        prep = NOCICEPTION_PREPARATION.get(obs.endpoint, "naive")
        k = (obs.compound, obs.dose_mg_kg, obs.route, prep)
        cur = wanted.setdefault(k, {"rank": -1, "hours": 0.0})
        if _RESOLUTION_RANK[res] > cur["rank"]:
            cur["rank"] = _RESOLUTION_RANK[res]
        cur["hours"] = max(cur["hours"], hours)
        scope.append(obs)
    inv = {v: k for k, v in _RESOLUTION_RANK.items()}
    requests = [
        RunRequest(c, d, r, inv[int(spec["rank"])], float(spec["hours"]), p)
        for (c, d, r, p), spec in sorted(wanted.items())
    ]
    return requests, scope


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------


def _config(resolution: str, hours: float, *, wall_budget_s: float) -> ExperimentConfig:
    return ExperimentConfig(
        duration_hours=hours,
        resolution=resolution,          # type: ignore[arg-type]
        behaviour=resolution == "integrated",
        calibrate_biomechanics=resolution == "integrated",
        wall_budget_s=wall_budget_s,
    )


def simulate(req: RunRequest, *, wall_budget_s: float = 300.0,
             individual: Individual | None = None) -> dict[str, Any]:
    """Run one request plus its matched vehicle control.

    The vehicle is run at the same resolution and duration as the treated
    animal, from the same individual, because every ratio in the corpus is a
    ratio against a control measured in the same session.  Reusing one vehicle
    run across resolutions would compare a treated organism with a differently
    assembled untreated one.
    """
    rat = VirtualRat(individual)
    cfg = _config(req.resolution, req.hours, wall_budget_s=wall_budget_s)
    spec = CompoundSpec(
        name=req.compound,
        smiles=STRUCTURES[req.compound],
        doses=[DoseSpec(mg_per_kg=req.dose_mg_kg, route=req.route)],
        nociceptive_preparation=req.preparation,
    )
    t0 = time.perf_counter()
    treated = rat.run(spec, cfg)
    vehicle = _vehicle(req.resolution, req.hours, wall_budget_s, individual,
                       req.preparation)
    return {
        "request": asdict(req),
        "treated": treated,
        "vehicle": vehicle,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


#: Untreated runs, keyed by what actually determines them.
#:
#: The vehicle animal is the same computation for every compound at a given
#: resolution and duration -- same individual, same parameters, no drug -- so
#: running it once per dose group would spend half the scorecard's budget
#: recomputing an identical trajectory.  It is keyed on resolution and
#: duration because those are the only two things that change it, and it is
#: held per process, so each worker pays for one untreated animal per
#: configuration rather than one per observation.
_VEHICLE_RUNS: dict[tuple[str, float, float], SimulationResult] = {}  # see above


def _vehicle(resolution: str, hours: float, wall_budget_s: float,
             individual: Individual | None,
             preparation: str = "naive") -> SimulationResult:
    """The untreated control, in the same preparation as its treated animal.

    The preparation is part of the key because it is part of the experiment.
    In an allodynia study the control animal is nerve-injured and given
    vehicle, so its withdrawal threshold is already low; scoring a treated
    nerve-injured animal against a naive control would read the injury itself
    as a drug effect, in the direction that makes every analgesic look
    stronger than it is.
    """
    who = repr(sorted((individual.as_dict() if individual else {}).items()))
    key = (f"{resolution}|{who}|{preparation}", round(hours, 6),
           round(wall_budget_s, 3))
    cached = _VEHICLE_RUNS.get(key)
    if cached is None:
        spec = replace(VEHICLE, nociceptive_preparation=preparation)
        cached = VirtualRat(individual).run(
            spec, _config(resolution, hours, wall_budget_s=wall_budget_s))
        _VEHICLE_RUNS[key] = cached
    return cached


def _vehicle_worker(args) -> dict[str, Any]:
    """The untreated animal for one resolution-and-duration, compressed.

    Run as a task of its own so that the sweep pays for one untreated animal
    per configuration rather than one per dose group.  With a process per
    simulation the in-process cache below cannot be shared between tasks, and
    recomputing an identical trajectory for every dose would double the cost
    of a sweep -- so the parent runs this once and hands the result to each
    treated run.
    """
    resolution, hours, wall, preparation = args
    return _compress_part(_vehicle(resolution, hours, wall, None, preparation))


def _simulate_worker(args) -> dict[str, Any]:
    """One simulation, in whatever process it is handed to.

    Raises rather than returning an error string: the runner reports a failed
    task and keeps the sweep going, so an exception here is data, not a crash.

    ``vehicle`` is the already-compressed untreated animal for this request's
    configuration when the parent has one, in which case only the treated
    animal is simulated here.  Passing it in rather than recomputing it is
    what keeps a process-per-simulation sweep the same cost as a pooled one.
    """
    req, wall, vehicle = args
    if vehicle is None:
        return _compress(simulate(req, wall_budget_s=wall))
    rat = VirtualRat(None)
    cfg = _config(req.resolution, req.hours, wall_budget_s=wall)
    spec = CompoundSpec(
        name=req.compound,
        smiles=STRUCTURES[req.compound],
        doses=[DoseSpec(mg_per_kg=req.dose_mg_kg, route=req.route)],
        nociceptive_preparation=req.preparation,
    )
    t0 = time.perf_counter()
    treated = rat.run(spec, cfg)
    return {"request": asdict(req), "wall_s": round(time.perf_counter() - t0, 2),
            "treated": _compress_part(treated), "vehicle": vehicle}


def _compress(run: dict[str, Any]) -> dict[str, Any]:
    """Keep only what the readers use, so results can be cached and passed
    between processes without carrying every trajectory."""
    return {"request": run["request"], "wall_s": run["wall_s"],
            "treated": _compress_part(run["treated"]),
            "vehicle": _compress_part(run["vehicle"])}


def _compress_part(res: SimulationResult) -> dict[str, Any]:
    """The readable parts of one run, which is what every reader works from."""
    return {
        "behaviour": res.behaviour,
        "ethogram": res.ethogram,
        "systemic": res.systemic,
        "endocrine": res.endocrine,
        "transmitters": res.transmitters,
        "occupancy": res.occupancy,
        "exposure": res.exposure,
        "disposition": res.disposition,
        "environment": res.environment,
        "cognition": res.cognition,
        "gait": res.gait,
        "confidence": res.confidence,
        "warnings": res.warnings,
        # The transmitter trajectories travel with the compressed run because
        # the dialysis reader needs them: its observations are statistics over
        # a stated window, and a single end-of-run value cannot answer them.
        # Eleven pools at the recording rate is a few hundred floats, which is
        # nothing beside the arrays this discards.
        "nociception": res.nociception,
        "timeseries": {k: res.timeseries.get(k)
                       for k in ("time_h", "plasma_uM", "brain_uM",
                                 "neural_time_h", "noci_time_h",
                                 "noci_sensitisation")
                       if k in res.timeseries}
        | {k: v for k, v in res.timeseries.items()
           if k.startswith("noci_") and k.endswith("_drive")}
        | {k: v for k, v in res.timeseries.items()
           if k.startswith("transmitter_")},
    }


class _Shim:
    """Gives a cached dict the attribute access the readers expect."""

    def __init__(self, d: dict[str, Any]):
        self._d = d

    def __getattr__(self, k: str):
        try:
            return self._d[k]
        except KeyError as exc:
            raise AttributeError(k) from exc


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


@dataclass
class Score:
    compound: str
    endpoint: str
    dose_mg_kg: float
    route: str
    region: str
    observed: float
    predicted: float | None
    status: str                      # scored | out_of_scope | failed | no_run
    mode: str                        # magnitude | delta | rank | none
    basis: str
    error: float | None = None       # normalised, comparable within a mode
    log2_fold_error: float | None = None
    sign_agrees: bool | None = None
    evidence: str = Evidence.NOMINAL.value
    reason: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


#: Domains whose observations are downstream of target engagement.  Everything
#: here needs the molecular engine to have found *something* for the compound;
#: ``pk`` does not, because a free fraction or a clearance comes from the
#: structure's physical chemistry whether or not the molecule binds anything.
PHARMACODYNAMIC_DOMAINS = frozenset({
    "dialysis", "occupancy", "locomotion", "behaviour", "motor", "cognition",
    "endocrine", "physiology", "nociception",
})


def _require_a_pharmacology(obs: InVivoObs, treated) -> None:
    """Refuse a downstream endpoint when the compound engaged no target at all.

    The affinity model has an applicability gate: a target whose nearest
    annotated ligand is below a similarity floor is reported as not assessable
    rather than predicted.  For twenty of the corpus's eighty-two compounds
    *every* target is refused that way -- MK-801, DOI, MDMA, pentobarbital,
    THC, venlafaxine, modafinil among them -- so the organism is pharmacolog-
    ically inert to them and every pool, rate and behaviour stays exactly at
    baseline.

    Declining to invent an affinity is right.  Reporting the resulting
    stillness as a *prediction of no effect* is not: it is the model being
    scored on an answer it never gave, and across 138 corpus rows it was
    collecting either credit or blame for one.  So the refusal is passed
    downstream, where it belongs, and the row is out of scope with the reason.

    Pharmacokinetic endpoints are unaffected and stay scored, because they are
    derived from the structure rather than from what it binds.
    """
    if obs.domain not in PHARMACODYNAMIC_DOMAINS:
        return
    inter = getattr(treated, "interactions", None)
    if inter is None:
        return
    if len(inter) == 0:
        raise OutOfScope(
            "the affinity model declined every target for this structure, so "
            "the organism is pharmacologically inert to it and nothing "
            "downstream can respond. That is an applicability-domain refusal, "
            "not a prediction that the compound has no effect: supply a "
            "measured affinity, or add the target, to make this row scoreable")


def _score_one(obs: InVivoObs, treated, vehicle) -> Score:
    base = dict(compound=obs.compound, endpoint=obs.endpoint,
                dose_mg_kg=obs.dose_mg_kg, route=obs.route, region=obs.region,
                observed=obs.value, basis=obs.basis,
                evidence=obs.evidence.value)
    try:
        _require_a_pharmacology(obs, treated)
        reader = reader_for(obs)
        pred = reader(treated, vehicle, obs)
    except OutOfScope as exc:
        return Score(predicted=None, status="out_of_scope", mode="none",
                     reason=str(exc), **base)
    except Exception as exc:                       # pragma: no cover - defensive
        return Score(predicted=None, status="failed", mode="none",
                     reason=f"{type(exc).__name__}: {exc}", **base)

    if obs.endpoint in RANK_ONLY:
        return Score(predicted=float(pred), status="scored", mode="rank",
                     reason="scored by rank within the dose series: the model's "
                            "output is monotone in the measured quantity but is "
                            "not in its units",
                     **base)

    if obs.basis == "delta_absolute":
        scale = _DELTA_SCALE.get(obs.endpoint, max(abs(obs.value), 1e-9))
        err = (pred - obs.value) / scale
        agree = (pred >= 0) == (obs.value >= 0) if abs(obs.value) > 1e-9 else None
        return Score(predicted=float(pred), status="scored", mode="delta",
                     error=float(abs(err)), sign_agrees=agree, **base)

    obs_fold = obs.as_fold()
    if obs_fold is not None:
        pred_fold = pred / 100.0 if obs.basis == "percent_of_baseline" else pred
        if pred_fold <= 0 or obs_fold <= 0:
            return Score(predicted=float(pred), status="failed", mode="magnitude",
                         reason="a non-positive fold change has no logarithm",
                         **base)
        l2 = math.log2(pred_fold) - math.log2(obs_fold)
        agree = _directions_agree(pred_fold, obs_fold)
        return Score(predicted=float(pred), status="scored", mode="magnitude",
                     error=float(abs(l2)), log2_fold_error=float(l2),
                     sign_agrees=agree, **base)

    # absolute quantities: occupancy fractions, exposures, hormone levels
    if obs.endpoint.startswith("occupancy."):
        err = abs(pred - obs.value)          # already a fraction of receptors
        return Score(predicted=float(pred), status="scored", mode="delta",
                     error=float(err),
                     sign_agrees=(pred >= 0.5) == (obs.value >= 0.5), **base)
    if obs.value > 0 and pred > 0:
        l2 = math.log2(pred) - math.log2(obs.value)
        return Score(predicted=float(pred), status="scored", mode="magnitude",
                     error=float(abs(l2)), log2_fold_error=float(l2), **base)
    return Score(predicted=float(pred), status="failed", mode="magnitude",
                 reason="a non-positive value has no logarithm", **base)


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Rank correlation, written out because the whole platform depends only
    on NumPy and SciPy and this needs to work on three points."""
    n = len(x)
    if n < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx = _ranks(x)
    ry = _ranks(y)
    rx = np.asarray(rx) - np.mean(rx)
    ry = np.asarray(ry) - np.mean(ry)
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 0:
        return None
    return float((rx * ry).sum() / denom)


def _ranks(v: Sequence[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = r
        i = j + 1
    return out


# ---------------------------------------------------------------------------
# the scorecard
# ---------------------------------------------------------------------------


@dataclass
class SeriesScore:
    compound: str
    endpoint: str
    route: str
    region: str
    n_doses: int
    spearman: float | None
    observed: list[float] = field(default_factory=list)
    predicted: list[float] = field(default_factory=list)
    doses: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Scorecard:
    scores: list[Score]
    series: list[SeriesScore]
    runs: int
    wall_s: float
    failures: dict[str, str] = field(default_factory=dict)
    corpus_coverage: dict[str, Any] = field(default_factory=dict)

    # -- aggregation ------------------------------------------------------
    def scored(self) -> list[Score]:
        return [s for s in self.scores if s.status == "scored"]

    def by_domain(self) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[Score]] = defaultdict(list)
        for s in self.scores:
            groups[s.endpoint.split(".")[0]].append(s)
        out: dict[str, dict[str, Any]] = {}
        for dom, rows in sorted(groups.items()):
            mag = [s.error for s in rows
                   if s.status == "scored" and s.mode == "magnitude"
                   and s.error is not None]
            dlt = [s.error for s in rows
                   if s.status == "scored" and s.mode == "delta"
                   and s.error is not None]
            signs = [s.sign_agrees for s in rows if s.sign_agrees is not None]
            ser = [x.spearman for x in self.series
                   if x.endpoint.split(".")[0] == dom and x.spearman is not None]
            out[dom] = {
                "observations": len(rows),
                "scored": sum(1 for s in rows if s.status == "scored"),
                "out_of_scope": sum(1 for s in rows if s.status == "out_of_scope"),
                "failed": sum(1 for s in rows if s.status == "failed"),
                "median_abs_log2_error": _median(mag),
                "median_normalised_delta_error": _median(dlt),
                "fold_error_within_2x": _frac([m <= 1.0 for m in mag]),
                "sign_agreement": _frac(signs),
                "median_series_spearman": _median(ser),
                "series": len(ser),
            }
        return out

    def headline(self) -> dict[str, Any]:
        mag = [s.error for s in self.scored()
               if s.mode == "magnitude" and s.error is not None]
        signs = [s.sign_agrees for s in self.scores if s.sign_agrees is not None]
        ser = [x.spearman for x in self.series if x.spearman is not None]
        return {
            "observations": len(self.scores),
            "scored": len(self.scored()),
            "out_of_scope": sum(1 for s in self.scores
                                if s.status == "out_of_scope"),
            "failed": sum(1 for s in self.scores if s.status == "failed"),
            "simulations": self.runs,
            "wall_minutes": round(self.wall_s / 60.0, 1),
            "median_fold_error": (None if not mag else round(2 ** _median(mag), 2)),
            "within_2x": _frac([m <= 1.0 for m in mag]),
            "within_3x": _frac([m <= math.log2(3.0) for m in mag]),
            "sign_agreement": _frac(signs),
            "median_series_spearman": _median(ser),
            "series_monotone_agreement": _frac([s >= 0.5 for s in ser]),
        }

    def worst(self, n: int = 15) -> list[Score]:
        rows = [s for s in self.scored() if s.error is not None]
        rows.sort(key=lambda s: -s.error)
        return rows[:n]

    def best(self, n: int = 15) -> list[Score]:
        rows = [s for s in self.scored() if s.error is not None]
        rows.sort(key=lambda s: s.error)
        return rows[:n]

    def scope_gaps(self) -> list[tuple[str, int, str]]:
        c: Counter = Counter()
        why: dict[str, str] = {}
        for s in self.scores:
            if s.status == "out_of_scope":
                c[s.endpoint] += 1
                why.setdefault(s.endpoint, s.reason)
        return [(ep, n, why[ep]) for ep, n in c.most_common()]

    def as_dict(self) -> dict:
        return {
            "headline": self.headline(),
            "by_domain": self.by_domain(),
            "scope_gaps": [{"endpoint": e, "observations": n, "reason": r}
                           for e, n, r in self.scope_gaps()],
            "scores": [s.as_dict() for s in self.scores],
            "series": [s.as_dict() for s in self.series],
            "failures": self.failures,
            "corpus_coverage": self.corpus_coverage,
        }


def _median(v: Sequence[float | None]) -> float | None:
    vals = [float(x) for x in v if x is not None]
    if not vals:
        return None
    return round(float(np.median(vals)), 4)


def _frac(v: Sequence[bool | None]) -> float | None:
    vals = [bool(x) for x in v if x is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 3)


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------


def run_scorecard(
    corpus: Corpus | None = None,
    *,
    domains: Sequence[str] | None = None,
    compounds: Sequence[str] | None = None,
    limit: int | None = None,
    workers: int | None = None,
    wall_budget_s: float = 300.0,
    cache: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Scorecard:
    """Score the model against the corpus, one simulation per dose group.

    ``cache`` points at a JSON file of compressed runs.  Scoring is cheap and
    simulation is not, so a cached run is reused and only the readers are
    re-applied; that makes it possible to change a reader, or add an
    observation, and rescore in seconds.  The cache is keyed on compound,
    dose, route, resolution and duration only, so it must be deleted when the
    model's parameters change -- which is why the file carries the engine
    fingerprint and the loader refuses a mismatch.
    """
    corpus = corpus or CORPUS
    say = progress or (lambda _m: None)
    requests, in_scope = plan(corpus, domains=domains, compounds=compounds)
    if limit:
        requests = requests[:limit]
        keep = {(r.compound, r.dose_mg_kg, r.route) for r in requests}
        in_scope = [o for o in in_scope
                    if (o.compound, o.dose_mg_kg, o.route) in keep
                    or o.compound in UNSTRUCTURED or o.compound not in STRUCTURES]

    cache_path = Path(cache) if cache else None
    runs: dict[str, dict[str, Any]] = {}
    fingerprint = _fingerprint()
    if cache_path and cache_path.exists():
        blob = json.loads(cache_path.read_text())
        if blob.get("fingerprint") == fingerprint:
            runs = blob.get("runs", {})
            say(f"reusing {len(runs)} cached simulations")
        else:
            say("cache fingerprint does not match the current model; ignoring it")

    todo = [r for r in requests if r.key() not in runs]
    failures: dict[str, str] = {}
    t0 = time.perf_counter()
    if todo:
        workers = default_workers(workers)
        say(f"{len(todo)} simulations to run on {workers} workers "
            f"({len(requests) - len(todo)} already cached)")
        done = 0
        # One process per simulation, through the runner in ``core.parallel``
        # rather than a process pool.  Two reasons, both of which showed up in
        # practice: memory is handed back to the operating system between runs
        # instead of ratcheting up until a long pass is killed, and a worker
        # that dies -- out-of-memory kill, native crash -- is reported as a
        # failed simulation instead of deadlocking the sweep.
        def note(key: str, _value: Any, err: str | None) -> None:
            nonlocal done
            done += 1
            say(f"  [{done}/{len(todo)}] {key} {err or 'ok'}")

        # The untreated animal first, once per resolution-and-duration.  It is
        # the same computation for every compound in that configuration, and
        # with a process per simulation it cannot be cached between tasks, so
        # the parent runs it here and hands it to each treated run.  A vehicle
        # that fails is not fatal: those requests fall back to running their
        # own, which is slower but still correct.
        configs = sorted({(r.resolution, round(r.hours, 6), r.preparation)
                          for r in todo})
        say(f"vehicle runs: {len(configs)}")
        vehicles, veh_failed = run_tasks(
            _vehicle_worker,
            [(f"{res}|{hrs}|{prep}", (res, hrs, wall_budget_s, prep))
             for res, hrs, prep in configs],
            workers=min(workers, len(configs)),
            task_timeout_s=wall_budget_s * 2.0,
        )
        for key, err in veh_failed.items():
            say(f"  vehicle {key} failed ({err}); its runs will each run "
                "their own")

        got, bad = run_tasks(
            _simulate_worker,
            [(r.key(),
              (r, wall_budget_s,
               vehicles.get(
                   f"{r.resolution}|{round(r.hours, 6)}|{r.preparation}")))
             for r in todo],
            workers=workers,
            # one task is a treated run *and* its matched vehicle, so the
            # deadline is twice the per-simulation budget; a deadline equal to
            # the budget would kill healthy long runs half way through
            task_timeout_s=wall_budget_s * 2.0,
            on_done=note,
        )
        runs.update(got)
        failures.update(bad)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(
                {"fingerprint": fingerprint, "runs": runs}, indent=0))
    wall = time.perf_counter() - t0

    # -- apply the readers -------------------------------------------------
    by_group: dict[tuple[str, float, str], RunRequest] = {
        (r.compound, r.dose_mg_kg, r.route): r for r in requests}
    scores: list[Score] = []
    for obs in in_scope:
        if obs.compound in UNSTRUCTURED:
            scores.append(Score(
                compound=obs.compound, endpoint=obs.endpoint,
                dose_mg_kg=obs.dose_mg_kg, route=obs.route, region=obs.region,
                observed=obs.value, predicted=None, status="out_of_scope",
                mode="none", basis=obs.basis, evidence=obs.evidence.value,
                reason=UNSTRUCTURED[obs.compound]))
            continue
        if obs.domain in UNREPRESENTED_DOMAINS:
            scores.append(Score(
                compound=obs.compound, endpoint=obs.endpoint,
                dose_mg_kg=obs.dose_mg_kg, route=obs.route, region=obs.region,
                observed=obs.value, predicted=None, status="out_of_scope",
                mode="none", basis=obs.basis, evidence=obs.evidence.value,
                reason=UNREPRESENTED_DOMAINS[obs.domain]))
            continue
        req = by_group.get((obs.compound, obs.dose_mg_kg, obs.route))
        run = runs.get(req.key()) if req else None
        if run is None:
            scores.append(Score(
                compound=obs.compound, endpoint=obs.endpoint,
                dose_mg_kg=obs.dose_mg_kg, route=obs.route, region=obs.region,
                observed=obs.value, predicted=None, status="no_run",
                mode="none", basis=obs.basis, evidence=obs.evidence.value,
                reason=failures.get(req.key(), "no simulation for this group")
                if req else "not planned"))
            continue
        scores.append(_score_one(obs, _Shim(run["treated"]),
                                 _Shim(run["vehicle"])))

    series = _series_scores(in_scope, scores)
    return Scorecard(scores=scores, series=series, runs=len(runs), wall_s=wall,
                     failures=failures, corpus_coverage=corpus.coverage())


def _series_scores(observations: Iterable[InVivoObs],
                   scores: Sequence[Score]) -> list[SeriesScore]:
    """Rank-correlate predicted against observed within each dose series.

    This is the measure that cannot be satisfied by a gain.  Getting the
    ordering of five doses right, at an endpoint whose magnitude the model
    cannot express, still says the model's internal quantity moves with the
    drug the way the animal's does.
    """
    index = {(s.compound, s.endpoint, s.dose_mg_kg, s.route, s.region): s
             for s in scores}
    groups: dict[tuple[str, str, str, str], list[InVivoObs]] = defaultdict(list)
    for obs in observations:
        groups[(obs.compound, obs.endpoint, obs.route, obs.region)].append(obs)
    out: list[SeriesScore] = []
    for (compound, endpoint, route, region), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r.dose_mg_kg)
        if len(rows) < 3:
            continue
        doses, obsv, pred = [], [], []
        for r in rows:
            s = index.get((r.compound, r.endpoint, r.dose_mg_kg, r.route,
                           r.region))
            if s is None or s.status != "scored" or s.predicted is None:
                continue
            doses.append(r.dose_mg_kg)
            obsv.append(r.value)
            pred.append(s.predicted)
        if len(doses) < 3:
            continue
        out.append(SeriesScore(compound=compound, endpoint=endpoint,
                               route=route, region=region, n_doses=len(doses),
                               spearman=_spearman(obsv, pred),
                               observed=obsv, predicted=pred, doses=doses))
    return out


def _fingerprint() -> str:
    """A hash over the assembled organism's parameters *and* its source.

    Two scorecards are comparable only if they came from the same model, and a
    stale cache silently presents an old result as a current one -- which is
    the one failure mode of a validation tool that matters, because it
    manufactures improvements that never happened.

    Hashing the parameter audit alone is not enough, and the gap is not
    hypothetical: an absorption route rewritten in terms of module-level
    constants and a changed derivative changed every intraperitoneal
    simulation in the package while leaving the audit byte-identical, because
    none of it was a registered ``Param``.  The cache was reused and the
    scorecard reported numbers from the previous model.

    So the source of every module that can affect a simulation is hashed too.
    That invalidates the cache on any edit, including a comment, which is the
    conservative direction: a cache miss costs wall time, and a false hit costs
    a wrong conclusion.
    """
    import hashlib

    rat = VirtualRat()
    orc, _handles = rat.build(VEHICLE, _config("integrated", 0.05,
                                               wall_budget_s=60.0))
    h = hashlib.sha256()
    for row in orc.audit():
        h.update(f"{row['model']}.{row['name']}={row['value']!r};".encode())
    package = Path(__file__).parent
    for path in sorted(package.rglob("*.py")):
        h.update(path.relative_to(package).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def render_scorecard(card: Scorecard, *, worst: int = 12) -> str:
    h = card.headline()
    L: list[str] = []
    L.append("=" * 78)
    L.append("TWIN SCORECARD -- the organism against the in vivo rat corpus")
    L.append("=" * 78)
    L.append("")
    L.append(f"observations addressed : {h['observations']}")
    L.append(f"  scored               : {h['scored']}")
    L.append(f"  out of scope         : {h['out_of_scope']}")
    L.append(f"  failed               : {h['failed']}")
    L.append(f"simulations            : {h['simulations']} "
             f"({h['wall_minutes']} wall minutes)")
    L.append("")
    L.append("magnitude agreement (ratio endpoints)")
    L.append(f"  median fold error    : {_fmt(h['median_fold_error'])}x")
    L.append(f"  within 2x            : {_pct(h['within_2x'])}")
    L.append(f"  within 3x            : {_pct(h['within_3x'])}")
    L.append("direction agreement")
    L.append(f"  sign of effect        : {_pct(h['sign_agreement'])}")
    L.append("dose-ordering agreement (rank correlation within a series)")
    L.append(f"  median Spearman       : {_fmt(h['median_series_spearman'])}")
    L.append(f"  series with rho>=0.5  : {_pct(h['series_monotone_agreement'])}")
    L.append("")
    L.append("-" * 78)
    L.append("BY DOMAIN")
    L.append("-" * 78)
    L.append(f"{'domain':14s} {'obs':>5s} {'scor':>5s} {'oos':>4s} "
             f"{'fold':>7s} {'<2x':>6s} {'sign':>6s} {'rho':>6s}")
    for dom, d in card.by_domain().items():
        fold = (None if d["median_abs_log2_error"] is None
                else 2 ** d["median_abs_log2_error"])
        L.append(f"{dom:14s} {d['observations']:5d} {d['scored']:5d} "
                 f"{d['out_of_scope']:4d} {_fmt(fold):>7s} "
                 f"{_pct(d['fold_error_within_2x']):>6s} "
                 f"{_pct(d['sign_agreement']):>6s} "
                 f"{_fmt(d['median_series_spearman']):>6s}")
    L.append("")
    L.append("-" * 78)
    L.append(f"WORST {worst} SCORED OBSERVATIONS")
    L.append("-" * 78)
    for s in card.worst(worst):
        L.append(f"  {s.compound:16s} {s.endpoint:34s} {s.dose_mg_kg:7g} mg/kg "
                 f"obs={s.observed:9.3g} pred={_fmt(s.predicted):>9s} "
                 f"err={s.error:.2f}")
    L.append("")
    L.append("-" * 78)
    L.append("OUT OF SCOPE: WHAT THE MODEL CANNOT REPRESENT")
    L.append("-" * 78)
    for ep, n, reason in card.scope_gaps():
        L.append(f"  {ep:36s} {n:4d} observations")
        L.append(f"      {reason}")
    if card.failures:
        L.append("")
        L.append("-" * 78)
        L.append("SIMULATION FAILURES")
        L.append("-" * 78)
        for k, v in sorted(card.failures.items()):
            L.append(f"  {k}: {v}")
    L.append("")
    L.append("Every corpus row used here is hand-entered literature consensus "
             "tagged NOMINAL unless")
    L.append("ingestion has replaced it; `rattus ingest` substitutes primary "
             "measurements and the")
    L.append("per-row evidence class travels into this table, so the two are "
             "never pooled silently.")
    return "\n".join(L)


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3g}"


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100.0 * v:.0f}%"
