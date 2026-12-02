"""Fitting the disposition relationships to measured rat pharmacokinetics.

The structure-to-disposition step is the one place in the platform where a
regression is the right tool.  Unbound fraction, tissue partitioning, brain
penetration and hepatic clearance are not derivable from first principles at
useful accuracy, and the in vivo corpus carries measured rat values for all
four.  So they are fitted, and the fit is reported the way a fit should be:
with leave-one-compound-out error, not training error.

What makes this a calibration rather than a tuning exercise is that the
fitted quantities are *measurable physical properties of the compound*, not
model gains.  Fitting a behavioural coefficient to a behavioural endpoint
would make the behavioural prediction unfalsifiable; fitting an unbound
fraction to measured unbound fractions leaves every downstream prediction
free to be wrong, and the scorecard still scores it.  The dividing line is
enforced by ``FITTABLE``: nothing outside the disposition coefficient set can
be fitted here, and a test asserts that no behavioural, receptor or circuit
parameter appears in it.

Four separate fits, each with its own data:

* ``fu``        measured plasma unbound fraction, log-odds scale
* ``kpuu``      measured unbound brain-to-plasma ratio, log scale
* ``kp``        measured total brain-to-plasma ratio, log scale, given Kp,uu
* ``clint``     measured systemic plasma clearance, log scale, through the
                well-stirred liver rather than against intrinsic clearance,
                because intrinsic clearance is not what was measured

The clearance fit is the one that needs the indirect route.  Measured
clearance saturates at hepatic blood flow, so regressing it directly on
lipophilicity fits the saturation rather than the metabolism.  Inverting the
well-stirred expression first recovers the intrinsic clearance each
observation implies, and the regression is then on a quantity that is
genuinely log-linear in lipophilicity.  Compounds whose measured clearance
is at or above hepatic blood flow carry no information about intrinsic
clearance at all -- the inversion is singular -- and are dropped with that
stated, rather than being allowed to pull the fit towards infinity.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .chem import Compound, fraction_ionised_base, pgp_efflux_score
from .data.literature import CORPUS, Corpus
from .data.literature.structures import STRUCTURES
from .engines.molecular import MolecularEngine
from .engines.pharmacokinetics import (
    DISPOSITION_COEFFS,
    DISPOSITION_DEFAULTS,
    Q_FRACTION,
    cardiac_output,
    derive_disposition,
    load_fitted,
    reset_coefficients,
)

#: The only coefficients this module is permitted to change.  Everything here
#: is a property of a molecule that can be measured in a tube; nothing here is
#: a gain between two simulated quantities.
FITTABLE = frozenset(DISPOSITION_DEFAULTS)

_BW_KG = 0.25


# ---------------------------------------------------------------------------
# feature extraction
# ---------------------------------------------------------------------------


def _compounds(names: Sequence[str]) -> dict[str, Compound]:
    eng = MolecularEngine()
    out: dict[str, Compound] = {}
    for n in names:
        s = STRUCTURES.get(n)
        if s:
            out[n] = eng.register(n, s)
    return out


@dataclass
class FitResult:
    name: str
    coefficients: dict[str, float]
    n: int
    train_rmse: float
    loo_rmse: float | None
    loo_predictions: dict[str, float] = field(default_factory=dict)
    observed: dict[str, float] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    #: Observations kept as one-sided bounds rather than exact values, and why.
    #: Separate from ``dropped`` because a censored row is still in the fit,
    #: and calling it dropped would understate what the fit rests on.
    bounds: dict[str, str] = field(default_factory=dict)
    scale: str = ""
    before_rmse: float | None = None
    #: What was installed: the term list of the chosen relationship, or
    #: "prior retained" when no candidate generalised better than the shipped
    #: relationship.  Reported separately from ``scale`` because a test and a
    #: reader both need to know *which* of the two happened without parsing
    #: prose.
    chosen: str = ""
    #: Every candidate relationship that was tried, with its training and
    #: cross-validated error and whether a coefficient came out with the wrong
    #: physical sign.  Kept so a reader can see what the installed
    #: relationship was chosen *over*, rather than only what won.
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _ols(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Ridge-regularised least squares.

    The regulariser is tiny and exists only so a rank-deficient design -- two
    descriptors that happen to be collinear across fifteen compounds -- gives
    a finite answer instead of a numerically enormous one.  With this many
    observations and this few coefficients, collinearity is the normal case,
    not the exception.
    """
    n_features = X.shape[1]
    A = X.T @ X + ridge * np.eye(n_features)
    return np.linalg.solve(A, X.T @ y)


def _loo(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Leave-one-out predictions, each from a refit without that row."""
    preds = np.empty_like(y)
    idx = np.arange(len(y))
    for i in range(len(y)):
        keep = idx != i
        beta = _ols(X[keep], y[keep], ridge)
        preds[i] = float(X[i] @ beta)
    return preds


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------------------------------------------------------------------------
# model selection
# ---------------------------------------------------------------------------
#
# With nine to seventeen compounds per fit, an unconstrained regression on
# seven descriptors does two bad things, and both showed up on the first pass:
# it produces a cross-validated error *worse* than the textbook prior it was
# meant to improve on, and it assigns coefficients whose sign contradicts the
# physics -- an unbound fraction rising with lipophilicity, a permanently
# charged base penetrating the brain better than a neutral one.  Either is
# fatal for a model whose purpose is extrapolation to a molecule nobody has
# measured, which is exactly where a noise-fitted sign does the most damage.
#
# So three rules apply to every fit below.
#
# 1. Candidate feature subsets are enumerated, from the prior's own terms
#    upwards, and the winner is the one with the lowest leave-one-out error --
#    not the lowest training error, which always prefers the largest model.
# 2. A coefficient whose sign is physically determined is constrained.  A fit
#    that wants the wrong sign is told to use zero instead, which drops the
#    term rather than keeping a relationship that inverts outside the training
#    set.
# 3. A fit is installed only if its leave-one-out error beats the prior's
#    error on the same data.  Otherwise the prior is retained and the attempt
#    is reported.  A fitted relationship that generalises worse than the
#    textbook one has no claim on the model.


def _fit_subset(X: np.ndarray, y: np.ndarray, cols: Sequence[int],
                ridge: float) -> tuple[np.ndarray, float, float]:
    Xs = X[:, list(cols)]
    beta = _ols(Xs, y, ridge)
    loo = _loo(Xs, y, ridge)
    return beta, _rmse(Xs @ beta, y), _rmse(loo, y)


def _bound_direction(mask) -> np.ndarray:
    """Decode a censoring mask into -1 upper bound, 0 exact, +1 lower bound.

    A boolean array still means what it always meant -- True is a lower bound
    -- so every existing caller and test is unaffected.  Signed values let a
    row say the opposite, which clearance needed: a compound metabolised to
    under five per cent of a dose does not give an intrinsic clearance, it
    gives a ceiling on one, and entering that ceiling as a value asks a
    lipophilicity relationship to reach a number it cannot reach and drags the
    whole line down to fail at it.
    """
    a = np.asarray(mask)
    if a.dtype == bool:
        return a.astype(int)
    return np.sign(a).astype(int)


def _fit_censored(X: np.ndarray, y: np.ndarray, lower: np.ndarray,
                  cols: Sequence[int], ridge: float) -> np.ndarray:
    """Least squares where some observations are lower bounds, not values.

    ``lower`` is a boolean mask: those rows say only that the true value is at
    least ``y``.  An exact observation contributes its squared residual as
    usual; a bound contributes nothing while the prediction sits above it, and
    a squared hinge once the prediction falls below it.  That is the standard
    one-sided (Tobit-style) treatment of censoring, and it is the honest use
    of a measurement that is real but not invertible.

    The alternative, which this replaces for clearance, is to drop the
    censored rows.  That is not neutral: for hepatic clearance the censored
    compounds are precisely the fast-cleared ones, so dropping them selects a
    slow-chemistry sample and biases the whole exposure scale low.
    """
    from scipy.optimize import least_squares

    Xs = X[:, list(cols)]
    d = _bound_direction(lower)
    exact = d == 0
    lo = d > 0
    hi = d < 0
    reg = math.sqrt(max(ridge, 0.0))

    def residuals(beta: np.ndarray) -> np.ndarray:
        pred = Xs @ beta
        r_exact = pred[exact] - y[exact]
        # a LOWER bound is violated when the prediction falls below it, an
        # UPPER bound when it rises above: the hinge is the same device
        # pointing the other way
        r_lo = np.maximum(y[lo] - pred[lo], 0.0)
        r_hi = np.maximum(pred[hi] - y[hi], 0.0)
        # the intercept is not regularised; it carries the scale
        r_ridge = reg * beta[1:] if len(beta) > 1 else np.zeros(0)
        return np.concatenate([r_exact, r_lo, r_hi, r_ridge])

    start = np.zeros(Xs.shape[1])
    if exact.any():
        start[0] = float(np.mean(y[exact]))
    out = least_squares(residuals, start, method="trf")
    return np.asarray(out.x, dtype=float)


def _censored_rmse(pred: np.ndarray, y: np.ndarray,
                   lower: np.ndarray) -> float:
    """Error with bounds scored one-sidedly.

    A bound that the prediction respects contributes zero -- it was never a
    target, only a constraint -- and one it violates contributes the size of
    the violation.  Reported alongside the count of each kind, because an
    error averaged over mostly-satisfied bounds would look better than the
    same model scored on exact values alone.
    """
    d = _bound_direction(lower)
    err = np.where(d > 0, np.maximum(y - pred, 0.0),
                   np.where(d < 0, np.maximum(pred - y, 0.0), pred - y))
    return float(np.sqrt(float(np.mean(err ** 2)))) if len(err) else float("nan")


def _loo_censored(X: np.ndarray, y: np.ndarray, lower: np.ndarray,
                  cols: Sequence[int], ridge: float) -> np.ndarray:
    """Leave-one-compound-out predictions under censoring.

    No closed form here: the hinge makes the fit non-linear, so each fold is
    refitted.  With nine observations that costs nothing, and it keeps the
    reported error a genuine out-of-sample one.
    """
    preds = np.empty(len(y))
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        beta = _fit_censored(X[keep], y[keep], lower[keep], cols, ridge)
        preds[i] = float(X[i, list(cols)] @ beta)
    return preds


def select_model_censored(
    X: np.ndarray,
    y: np.ndarray,
    lower: np.ndarray,
    terms: Sequence[str],
    *,
    candidates: Sequence[Sequence[str]],
    prior: dict[str, float],
    signs: dict[str, int] | None = None,
    ridge: float = 1e-2,
) -> dict[str, Any]:
    """``select_model`` with lower-bound observations, same four rules."""
    signs = signs or {}
    index = {t: i for i, t in enumerate(terms)}
    prior_vec = np.array([prior.get(t, 0.0) for t in terms])
    prior_rmse = _censored_rmse(X @ prior_vec, y, lower)

    attempts: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for cand in candidates:
        cols = [index[t] for t in cand]
        beta = _fit_censored(X, y, lower, cols, ridge)
        train = _censored_rmse(X[:, cols] @ beta, y, lower)
        loo = _censored_rmse(_loo_censored(X, y, lower, cols, ridge), y, lower)
        bad = [t for t, b in zip(cand, beta)
               if t in signs and b * signs[t] < 0]
        attempts.append({"terms": list(cand), "train_rmse": round(train, 4),
                         "loo_rmse": round(loo, 4),
                         "rejected_for_sign": bad})
        if bad:
            continue
        if best is None or loo < best["loo_rmse"]:
            best = {"terms": list(cand), "beta": beta, "train_rmse": train,
                    "loo_rmse": loo}

    if best is None or best["loo_rmse"] >= prior_rmse:
        return {
            "coefficients": {t: prior.get(t, 0.0) for t in terms},
            "train_rmse": prior_rmse,
            "loo_rmse": None if best is None else best["loo_rmse"],
            "prior_rmse": prior_rmse,
            "chosen": "prior retained",
            "attempts": attempts,
            "note": ("no fitted subset generalised better than the shipped "
                     "relationship on this data, so the prior was kept"),
        }

    coeffs = {t: 0.0 for t in terms}
    for t, b in zip(best["terms"], best["beta"]):
        coeffs[t] = float(b)
    return {
        "coefficients": coeffs,
        "train_rmse": best["train_rmse"],
        "loo_rmse": best["loo_rmse"],
        "prior_rmse": prior_rmse,
        "chosen": " + ".join(best["terms"]),
        "attempts": attempts,
        "note": "",
    }


def select_model(
    X: np.ndarray,
    y: np.ndarray,
    terms: Sequence[str],
    *,
    candidates: Sequence[Sequence[str]],
    prior: dict[str, float],
    signs: dict[str, int] | None = None,
    ridge: float = 1e-2,
) -> dict[str, Any]:
    """Pick the feature subset with the lowest leave-one-out error.

    Returns the chosen coefficients (terms not chosen are zero), the errors,
    and a record of what was rejected and why, so the calibration report can
    say which relationship was actually installed.
    """
    signs = signs or {}
    index = {t: i for i, t in enumerate(terms)}
    prior_vec = np.array([prior.get(t, 0.0) for t in terms])
    prior_rmse = _rmse(X @ prior_vec, y)

    attempts: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for cand in candidates:
        cols = [index[t] for t in cand]
        beta, train, loo = _fit_subset(X, y, cols, ridge)
        bad = [t for t, b in zip(cand, beta)
               if t in signs and b * signs[t] < 0]
        attempts.append({"terms": list(cand), "train_rmse": round(train, 4),
                         "loo_rmse": round(loo, 4),
                         "rejected_for_sign": bad})
        if bad:
            continue
        if best is None or loo < best["loo_rmse"]:
            best = {"terms": list(cand), "beta": beta, "train_rmse": train,
                    "loo_rmse": loo}

    if best is None or best["loo_rmse"] >= prior_rmse:
        return {
            "coefficients": {t: prior.get(t, 0.0) for t in terms},
            "train_rmse": prior_rmse,
            "loo_rmse": None if best is None else best["loo_rmse"],
            "prior_rmse": prior_rmse,
            "chosen": "prior retained",
            "attempts": attempts,
            "note": ("no fitted subset generalised better than the shipped "
                     "relationship on this data, so the prior was kept"),
        }

    coeffs = {t: 0.0 for t in terms}
    for t, b in zip(best["terms"], best["beta"]):
        coeffs[t] = float(b)
    return {
        "coefficients": coeffs,
        "train_rmse": best["train_rmse"],
        "loo_rmse": best["loo_rmse"],
        "prior_rmse": prior_rmse,
        "chosen": " + ".join(best["terms"]),
        "attempts": attempts,
        "note": "",
    }


# ---------------------------------------------------------------------------
# the four fits
# ---------------------------------------------------------------------------


def fit_fu(corpus: Corpus) -> FitResult:
    """Fit plasma protein binding, separately for acids and bases.

    Which lipophilicity scale a class binds on is offered to the model
    selector rather than assumed, because it is a question about the binding
    protein and the two scales differ by orders of magnitude for an ionised
    compound.  Albumin binds the *anion* of an acidic drug, so for an acid
    with a pKa of four the distribution coefficient at pH 7.4 sits three log
    units below the partition coefficient and carries almost no information
    about how hard it binds; regressing acids on logD produced a fitted slope
    of the wrong sign on the first pass, which is the symptom of exactly that.
    Alpha-1-acid glycoprotein binds the *cation* of a basic drug, which is the
    same argument with the sign reversed, so logP is offered for bases too and
    the leave-one-out error decides.

    On this corpus's thirteen basic compounds it decides for logP: 0.536
    against 0.596 log-odds units held out, and fluoxetine -- the compound
    whose exposure error the occupancy audit traced to its unbound fraction,
    measured 0.015 -- moves from a held-out prediction of 0.156 to 0.044.
    Both scales enter as separate coefficients of which at most one is
    installed, so the relationship that was fitted is the relationship the
    engine applies.  That was not true before: the acid slope was fitted
    against logP and applied to logD.
    """
    rows = corpus.select(endpoint="pk.fu_plasma")
    cmps = _compounds([r.compound for r in rows])
    groups: dict[str, dict[str, list]] = {
        "base": {"names": [], "X": [], "y": []},
        "acid": {"names": [], "X": [], "y": []},
    }
    dropped: dict[str, str] = {}
    for r in rows:
        c = cmps.get(r.compound)
        if c is None:
            dropped[r.compound] = "no structure"
            continue
        fu = min(max(r.value, 1e-4), 0.999)
        d = c.desc
        acidic = d.strongest_acid_pka is not None and d.strongest_acid_pka < 7.0
        cls = "acid" if acidic else "base"
        groups[cls]["X"].append([1.0, -c.logd74, -c.logp])
        groups[cls]["y"].append(math.log10(fu / (1.0 - fu)))
        groups[cls]["names"].append(r.compound)

    coeffs: dict[str, float] = {}
    trains, loos, priors, notes, names_all, loo_all, obs_all = [], [], [], [], [], [], []
    for cls in ("base", "acid"):
        g = groups[cls]
        if len(g["y"]) < 4:
            for k in (f"fu_icpt_{cls}", f"fu_slope_{cls}",
                      f"fu_slope_{cls}_logp"):
                coeffs[k] = DISPOSITION_DEFAULTS[k]
            n_g = len(g["y"])
            dropped[f"{cls}s"] = (
                f"only {n_g} measured unbound "
                f"fraction{'' if n_g == 1 else 's'} in this class; "
                "the prior was kept")
            continue
        X_, y_ = np.array(g["X"]), np.array(g["y"])
        icpt, s_d, s_p = (f"fu_icpt_{cls}", f"fu_slope_{cls}",
                          f"fu_slope_{cls}_logp")
        sel = select_model(
            X_, y_, [icpt, s_d, s_p],
            # one lipophilicity scale or the other, never both: they are two
            # measurements of the same property and fitting both would split a
            # coefficient between collinear columns rather than choose
            candidates=[[icpt], [icpt, s_d], [icpt, s_p]],
            prior={k: DISPOSITION_DEFAULTS[k] for k in (icpt, s_d, s_p)},
            # binding rises with lipophilicity on whichever scale
            signs={s_d: +1, s_p: +1},
            ridge=1e-2,
        )
        coeffs.update(sel["coefficients"])
        trains.append(sel["train_rmse"])
        loos.append(sel["loo_rmse"])
        priors.append(sel["prior_rmse"])
        notes.append(f"{cls}s: {sel['chosen']}"
                     + (f" ({sel['note']})" if sel["note"] else ""))
        names_all += [f"{n} [{cls}]" for n in g["names"]]
        obs_all += np.round(y_, 3).tolist()
    return FitResult(
        name="fu", coefficients=coeffs,
        n=sum(len(groups[c]["y"]) for c in groups),
        train_rmse=float(np.mean(trains)) if trains else float("nan"),
        loo_rmse=(float(np.mean([l for l in loos if l is not None]))
                  if any(l is not None for l in loos) else None),
        observed=dict(zip(names_all, obs_all)),
        dropped=dropped,
        scale="log10(fu/(1-fu)); " + "; ".join(notes),
        before_rmse=float(np.mean(priors)) if priors else None,
        chosen="; ".join(notes),
    )


_KPUU_TERMS = ("kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp", "kpuu_ion",
               "kpuu_hba", "kpuu_mw100", "kpuu_pgp")


def _kpuu_features(c: Compound) -> list[float]:
    d = c.desc
    f_ion = (fraction_ionised_base(d.strongest_base_pka, 7.4)
             if d.strongest_base_pka else 0.0)
    return [1.0, d.tpsa, float(d.hbd), min(c.logp, 4.0), f_ion,
            float(d.hba), d.mw / 100.0, pgp_efflux_score(d)]


def fit_kpuu(corpus: Corpus) -> FitResult:
    rows = corpus.select(endpoint="pk.kp_uu_brain")
    cmps = _compounds([r.compound for r in rows])
    names, X, y, dropped = [], [], [], {}
    for r in rows:
        c = cmps.get(r.compound)
        if c is None:
            dropped[r.compound] = "no structure"
            continue
        if r.value <= 0:
            dropped[r.compound] = "non-positive Kp,uu"
            continue
        X.append(_kpuu_features(c))
        y.append(math.log10(r.value))
        names.append(r.compound)
    X_, y_ = np.array(X), np.array(y)
    sel = select_model(
        X_, y_, list(_KPUU_TERMS),
        candidates=[
            ["kpuu_icpt", "kpuu_tpsa"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_logp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp", "kpuu_ion"],
            # mass is the one term with no passive-permeability reading: it is
            # in the candidate set because efflux liability rises with size,
            # and the model has no transporter, so if it earns its place by
            # cross-validation it is standing in for the missing mechanism
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp", "kpuu_mw100"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp", "kpuu_ion",
             "kpuu_mw100"],
            # the efflux-liability score, which is a mechanism rather than a
            # descriptor: it enters on its own and alongside each passive
            # subset, so cross-validation can say whether it adds anything the
            # passive terms were not already carrying
            ["kpuu_icpt", "kpuu_pgp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_pgp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_pgp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_logp", "kpuu_pgp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp", "kpuu_pgp"],
            ["kpuu_icpt", "kpuu_tpsa", "kpuu_hbd", "kpuu_logp", "kpuu_ion",
             "kpuu_pgp"],
            list(_KPUU_TERMS),
        ],
        prior={k: DISPOSITION_DEFAULTS[k] for k in _KPUU_TERMS},
        signs={"kpuu_tpsa": -1, "kpuu_hbd": -1, "kpuu_logp": +1,
               "kpuu_ion": -1, "kpuu_mw100": -1, "kpuu_pgp": -1},
        ridge=0.02,
    )
    return FitResult(
        name="kpuu", coefficients=sel["coefficients"],
        n=len(y_), train_rmse=sel["train_rmse"], loo_rmse=sel["loo_rmse"],
        observed=dict(zip(names, y_.round(3).tolist())),
        dropped=dropped,
        scale="log10(Kp,uu); " + sel["chosen"] + (
            f" ({sel['note']})" if sel["note"] else ""),
        before_rmse=sel["prior_rmse"],
        chosen=sel["chosen"],
        attempts=sel["attempts"],
    )


def fit_kp(corpus: Corpus, *, kpuu_coeffs: dict[str, float]) -> FitResult:
    """Fit the tissue-partitioning scale against measured total brain:plasma.

    Total brain-to-plasma is the product of the neutral partitioning, the
    acidic-phospholipid term and Kp,uu, so this fit is conditioned on the
    Kp,uu fit rather than being independent of it.  Two coefficients only --
    a global scale and the phospholipid strength -- because with nine
    observations anything more is fitting the compounds rather than the
    relationship.
    """
    rows = corpus.select(endpoint="pk.kp_brain_total")
    cmps = _compounds([r.compound for r in rows])
    names, X, y, dropped = [], [], [], {}
    from .engines.pharmacokinetics import TISSUE_COMPOSITION

    nl_p, np_p, w_p = TISSUE_COMPOSITION["plasma"]
    nl_b, np_b, w_b = TISSUE_COMPOSITION["brain"]
    for r in rows:
        c = cmps.get(r.compound)
        if c is None or r.value <= 0:
            dropped[r.compound] = "no structure or non-positive ratio"
            continue
        pow_ = 10.0 ** c.logp
        neutral = (((nl_b + 0.3 * np_b) * pow_ + (w_b + 0.7 * np_b))
                   / max((nl_p + 0.3 * np_p) * pow_ + (w_p + 0.7 * np_p), 1e-9))
        disp = derive_disposition(c, bw_kg=_BW_KG)
        fi = (fraction_ionised_base(c.desc.strongest_base_pka, 7.0)
              if c.desc.strongest_base_pka else 0.0)
        kpuu = 10.0 ** float(np.dot(_kpuu_features(c),
                                    [kpuu_coeffs[k] for k in _KPUU_TERMS]))
        kpuu = min(max(kpuu, 5e-3), 1.5)
        # log Kp_total = log(scale) + log(neutral*fu*kpuu) + log(1 + ap*fi*10^(e*logp))
        # linearised in log(scale) and in the phospholipid amplitude, which is
        # what the two free coefficients are
        base = math.log10(max(neutral * disp.fu_plasma * kpuu, 1e-12))
        amp = fi * (10 ** (DISPOSITION_DEFAULTS["kp_ap_logp_exp"]
                           * max(c.logp, 0.0)))
        X.append([1.0, math.log10(1.0 + amp)])
        y.append(math.log10(r.value) - base)
        names.append(r.compound)
    X_, y_ = np.array(X), np.array(y)
    sel = select_model(
        X_, y_, ["kp_log_scale", "kp_ap_gain"],
        candidates=[["kp_log_scale"], ["kp_log_scale", "kp_ap_gain"]],
        prior={"kp_log_scale": 0.0, "kp_ap_gain": 1.0},
        signs={"kp_ap_gain": +1},   # a protonated base cannot be *excluded*
        ridge=1e-2,
    )
    scale = 10.0 ** sel["coefficients"]["kp_log_scale"]
    # the gain scales the phospholipid log-term; convert it back into the
    # amplitude the model actually applies
    ap = max(DISPOSITION_DEFAULTS["kp_ap_coeff"]
             * sel["coefficients"]["kp_ap_gain"], 0.0)
    return FitResult(
        name="kp",
        coefficients={"kp_scale": float(np.clip(scale, 0.05, 50.0)),
                      "kp_ap_coeff": float(np.clip(ap, 0.0, 20.0)),
                      "kp_ap_logp_exp": DISPOSITION_DEFAULTS["kp_ap_logp_exp"]},
        n=len(y_), train_rmse=sel["train_rmse"], loo_rmse=sel["loo_rmse"],
        observed=dict(zip(names, y_.round(3).tolist())),
        dropped=dropped,
        scale="log10(Kp,brain,total) residual; " + sel["chosen"] + (
            f" ({sel['note']})" if sel["note"] else ""),
        before_rmse=sel["prior_rmse"],
        chosen=sel["chosen"],
        attempts=sel["attempts"],
    )


#: Blood clearance at or above this fraction of hepatic blood flow is treated
#: as flow-limited.  The same number is where the lower bound on intrinsic
#: clearance is read off, so it is one constant rather than two.
_FLOW_LIMIT_FRACTION = 0.92

#: Above this measured fraction excreted unchanged, the non-renal remainder of
#: a measured clearance is treated as a ceiling rather than a value: at fe
#: 0.998 it is two tenths of one per cent of a number that is itself known to
#: maybe two significant figures.
_FE_RESOLUTION_LIMIT = 0.95


def fit_clint(corpus: Corpus, *, fu_coeffs: dict[str, float]) -> FitResult:
    """Fit intrinsic clearance by inverting the well-stirred liver.

    Each measured plasma clearance implies an intrinsic clearance, and that
    inversion is where the information is.  A compound cleared at or above
    hepatic blood flow is flow-limited: its measured clearance is the same
    number whatever its metabolism is, so the inversion is singular and no
    finite intrinsic clearance can be read off it.

    Such a compound is **censored, not missing**.  Hepatic extraction is
    monotone in intrinsic clearance, so a clearance at the flow limit says the
    intrinsic clearance is at least the value that would produce the limiting
    extraction -- a lower bound, which is real information.  Dropping those
    rows instead, as this fit used to, is a selection effect with a direction:
    the censored compounds are the fast-cleared ones, so what is left is a
    slow-chemistry sample, and the fitted relationship that sets the whole
    exposure scale comes out biased low.  Here they enter as bounds through
    ``select_model_censored``, which scores a bound one-sidedly: nothing while
    the prediction respects it, the size of the violation once it does not.
    """
    rows = corpus.select(endpoint="pk.clearance")
    cmps = _compounds([r.compound for r in rows])
    q_hep = cardiac_output(_BW_KG) * (Q_FRACTION["liver_arterial"]
                                      + Q_FRACTION["gut"])
    q_hep_ml_min_kg = q_hep * 60.0 / _BW_KG
    names, X, y, dropped = [], [], [], {}
    censored: list[bool] = []
    note: dict[str, str] = {}
    split: dict[str, str] = {}
    fe_by_compound = {o.compound: float(o.value)
                      for o in corpus.select(endpoint="pk.fe_urine")
                      if o.value is not None and 0.0 <= o.value < 1.0}
    for r in rows:
        c = cmps.get(r.compound)
        if c is None:
            dropped[r.compound] = "no structure"
            continue
        disp = derive_disposition(c, bw_kg=_BW_KG)
        fu_b = _predicted_fu(c, fu_coeffs) / max(disp.blood_plasma_ratio, 1e-6)
        # Split the measured clearance into its renal and non-renal parts with
        # a MEASUREMENT where one exists.  The corpus's `pk.fe_urine` rows are
        # the fraction of a dose excreted unchanged, so CL x (1 - fe) is the
        # non-renal clearance without the model's own renal term appearing
        # anywhere in the inversion.
        #
        # This matters most at the low end, which is where this fit has no
        # anchor otherwise.  Gabapentin is metabolised to under five per cent
        # of a dose: measured against measured, its non-renal clearance is
        # 9.5 x 0.002 = 0.019 mL/min/kg, which is a near-zero intrinsic
        # clearance and the only one in the corpus.  Subtracting the PREDICTED
        # renal clearance instead threw the row away entirely -- the
        # prediction is slightly larger than the whole measured clearance, so
        # the remainder came out negative -- and with it went the only
        # evidence that a polar molecule need not be metabolised at all.
        upper_bound_row = False
        if r.compound in fe_by_compound:
            fe = fe_by_compound[r.compound]
            cl_hep = r.value * (1.0 - fe)
            split[r.compound] = (
                f"non-renal clearance from the measured fe of {fe:.3f}: "
                f"{r.value:.1f} x {1 - fe:.3f} = {cl_hep:.3f} mL/min/kg")
            if fe >= _FE_RESOLUTION_LIMIT:
                # Almost all of the dose left unchanged in the urine, so the
                # non-renal remainder is a difference between two numbers in
                # which the small one is below the precision of either.  It is
                # a CEILING on intrinsic clearance, not a measurement of one.
                upper_bound_row = True
                split[r.compound] += (
                    "; entered as an UPPER bound, because at this fe the "
                    "non-renal part is within the measurement's resolution")
        else:
            cl_renal_ml_min_kg = disp.cl_renal * 60.0 / _BW_KG
            cl_hep = r.value - cl_renal_ml_min_kg
        if cl_hep <= 0:
            dropped[r.compound] = ("measured clearance is below the predicted "
                                   "renal component, so it carries no hepatic "
                                   "information")
            continue
        cl_blood = cl_hep / max(disp.blood_plasma_ratio, 1e-6)
        censored_row = False
        if cl_blood >= _FLOW_LIMIT_FRACTION * q_hep_ml_min_kg:
            # Censor rather than discard: read the bound at the extraction
            # ratio the flow limit corresponds to, which is the most that can
            # be claimed from a measurement at or above hepatic blood flow.
            censored_row = True
            note[r.compound] = (
                f"flow-limited: blood clearance {cl_blood:.0f} is at or above "
                f"hepatic blood flow {q_hep_ml_min_kg:.0f} mL/min/kg, so the "
                "well-stirred inversion is singular; entered as a lower bound "
                "on intrinsic clearance rather than dropped")
            cl_blood = _FLOW_LIMIT_FRACTION * q_hep_ml_min_kg
        # invert CL = Q*fu*CLint/(Q + fu*CLint)
        clint_b = q_hep_ml_min_kg * cl_blood / (q_hep_ml_min_kg - cl_blood)
        clint = clint_b / max(fu_b, 1e-6)                 # mL/min/kg
        # back to uL/min/mg microsomal protein, the scale the model regresses on
        liver_g = 0.0366 * _BW_KG * 1000.0
        mg_protein = 45.0 * liver_g
        clint_ul_min_mg = clint * _BW_KG * 1000.0 / mg_protein
        if clint_ul_min_mg <= 0:
            dropped[r.compound] = "non-positive implied intrinsic clearance"
            continue
        acid = 1.0 if (c.desc.strongest_acid_pka is not None
                       and c.desc.strongest_acid_pka < 7.0) else 0.0
        X.append([1.0, c.logp, c.desc.tpsa, acid])
        y.append(math.log10(clint_ul_min_mg))
        names.append(r.compound)
        censored.append(-1 if upper_bound_row else (1 if censored_row else 0))
    if len(y) < 4:
        return FitResult(name="clint",
                         coefficients={k: DISPOSITION_DEFAULTS[k] for k in
                                       ("clint_icpt", "clint_logp",
                                        "clint_tpsa", "clint_acid")},
                         n=len(y), train_rmse=float("nan"), loo_rmse=None,
                         dropped=dropped,
                         scale="log10(CLint uL/min/mg); too few usable "
                               "observations, priors retained")
    X_, y_ = np.array(X), np.array(y)
    cen = np.array(censored, dtype=int)
    sel = select_model_censored(
        X_, y_, cen,
        ["clint_icpt", "clint_logp", "clint_tpsa", "clint_acid"],
        candidates=[["clint_icpt"],
                    ["clint_icpt", "clint_logp"],
                    ["clint_icpt", "clint_logp", "clint_tpsa"],
                    # The acid class offset, offered alone and with each
                    # lipophilicity subset.  OFFERED AND REJECTED, and the
                    # rejection is the informative part: it improves the
                    # training fit (1.018 -> 0.918) and worsens leave-one-out
                    # (1.204 -> 1.282), because the acids in this corpus are
                    # not a class with respect to metabolism at all --
                    # gabapentin is barely metabolised and diclofenac is
                    # extensively metabolised, two thousandfold apart in
                    # intrinsic clearance.  What determines hepatic turnover
                    # is whether the molecule has a metabolisable site, which
                    # neither a lipophilicity nor an ionisation term knows.
                    # The candidate stays here so the rejection is re-run and
                    # re-reported every calibration rather than remembered.
                    ["clint_icpt", "clint_acid"],
                    ["clint_icpt", "clint_logp", "clint_acid"],
                    ["clint_icpt", "clint_logp", "clint_tpsa", "clint_acid"]],
        prior={k: DISPOSITION_DEFAULTS[k]
               for k in ("clint_icpt", "clint_logp", "clint_tpsa",
                         "clint_acid")},
        # an acid is metabolised LESS by this route, not more, so a positive
        # offset would be the symptom of fitting noise rather than a class
        signs={"clint_logp": +1, "clint_tpsa": -1, "clint_acid": -1},
        ridge=1e-2,
    )
    n_exact = int((cen == 0).sum())
    return FitResult(
        name="clint", coefficients=sel["coefficients"],
        n=len(y_), train_rmse=sel["train_rmse"], loo_rmse=sel["loo_rmse"],
        observed={(f"{n} (>=)" if c > 0 else f"{n} (<=)" if c < 0 else n): v
                  for n, v, c in zip(names, y_.round(3).tolist(), censored)},
        dropped=dropped,
        bounds={**note, **split},
        scale=(f"log10(CLint uL/min/mg); {n_exact} exact + "
               f"{len(y_) - n_exact} lower bounds; " + sel["chosen"] + (
                   f" ({sel['note']})" if sel["note"] else "")),
        before_rmse=sel["prior_rmse"],
        chosen=sel["chosen"],
        attempts=sel["attempts"],
    )


def _predicted_fu(c: Compound, coeffs: dict[str, float]) -> float:
    """The same expression `derive_disposition` applies, kept in step with it.

    Both lipophilicity scales appear here for the same reason they appear
    there: the calibration installs at most one per class, and a coefficient
    has to be applied to the scale it was fitted against.  The clearance fit
    reads this to get the unbound fraction each measured clearance implies, so
    a divergence between the two would put the fu fit's chosen scale and the
    clearance fit's assumed scale quietly out of agreement.
    """
    d = c.desc
    acidic = d.strongest_acid_pka is not None and d.strongest_acid_pka < 7.0
    cls = "acid" if acidic else "base"
    lr = (coeffs[f"fu_icpt_{cls}"]
          - coeffs[f"fu_slope_{cls}"] * c.logd74
          - coeffs.get(f"fu_slope_{cls}_logp", 0.0) * c.logp)
    return float(np.clip(1.0 / (1.0 + 10 ** (-lr)), 5e-4, 1.0))


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------


@dataclass
class Calibration:
    fits: list[FitResult]
    coefficients: dict[str, float]
    dataset: str

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "coefficients": self.coefficients,
            "loo": {f.name: f.loo_rmse for f in self.fits},
            "train": {f.name: f.train_rmse for f in self.fits},
            "prior": {f.name: f.before_rmse for f in self.fits},
            "n": {f.name: f.n for f in self.fits},
            "fits": [f.as_dict() for f in self.fits],
        }

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_dict(), indent=1))
        return p

    def render(self) -> str:
        L = ["=" * 76,
             "DISPOSITION CALIBRATION against measured rat pharmacokinetics",
             "=" * 76, "",
             f"{'fit':8s} {'n':>4s} {'scale':34s} {'prior':>8s} "
             f"{'fitted':>8s} {'LOO':>8s}"]
        for f in self.fits:
            L.append(f"{f.name:8s} {f.n:4d} {f.scale[:34]:34s} "
                     f"{_f(f.before_rmse):>8s} {_f(f.train_rmse):>8s} "
                     f"{_f(f.loo_rmse):>8s}")
        L.append("")
        L.append("RMSE in the units of each fit's scale. 'prior' is the error of "
                 "the shipped")
        L.append("textbook relationship on the same data; 'LOO' is the fitted "
                 "relationship's")
        L.append("error on compounds it never saw, and is the only one of the "
                 "three that")
        L.append("says anything about a new molecule.")
        L.append("")
        for f in self.fits:
            if f.dropped:
                L.append(f"{f.name}: dropped")
                for k, v in sorted(f.dropped.items()):
                    L.append(f"  {k}: {v}")
            if f.bounds:
                L.append(f"{f.name}: kept as lower bounds, not exact values")
                for k, v in sorted(f.bounds.items()):
                    L.append(f"  {k}: {v}")
        L.append("")
        L.append("-" * 76)
        L.append("COEFFICIENTS")
        L.append("-" * 76)
        for k in sorted(self.coefficients):
            before = DISPOSITION_DEFAULTS[k]
            after = self.coefficients[k]
            flag = "" if abs(after - before) < 1e-9 else "  <- changed"
            L.append(f"  {k:18s} {before:10.4f} -> {after:10.4f}{flag}")
        return "\n".join(L)


def _f(v: float | None) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) \
        else f"{v:.3f}"


def calibrate(corpus: Corpus | None = None, *,
              write_to: str | Path | None = None) -> Calibration:
    """Run all four fits and return the coefficient set they imply.

    Run against the shipped priors, not against whatever is currently
    installed, so calibrating twice gives the same answer rather than drifting
    with each pass.
    """
    corpus = corpus or CORPUS
    reset_coefficients()
    f_fu = fit_fu(corpus)
    f_kpuu = fit_kpuu(corpus)
    f_kp = fit_kp(corpus, kpuu_coeffs={**DISPOSITION_DEFAULTS,
                                       **f_kpuu.coefficients})
    f_cl = fit_clint(corpus, fu_coeffs={**DISPOSITION_DEFAULTS,
                                        **f_fu.coefficients})
    coeffs = dict(DISPOSITION_DEFAULTS)
    for f in (f_fu, f_kpuu, f_kp, f_cl):
        coeffs.update(f.coefficients)
    outside = sorted(set(coeffs) - FITTABLE)
    if outside:
        raise AssertionError(
            f"calibration produced coefficients outside the disposition set: "
            f"{outside}. Only measurable molecular properties may be fitted "
            "here; fitting anything downstream would make the prediction it "
            "feeds unfalsifiable")
    cal = Calibration(fits=[f_fu, f_kpuu, f_kp, f_cl], coefficients=coeffs,
                      dataset=f"{len(corpus.select(domain='pk'))} measured rat "
                              "pharmacokinetic observations from the in vivo "
                              "corpus")
    if write_to:
        cal.write(write_to)
    return cal


def install(path: str | Path | None = None) -> dict[str, float]:
    """Load a written calibration into the running process."""
    return load_fitted(path)
