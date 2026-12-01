"""R02 - Molecular engine.

Turns a structure that has never been tested into quantitative interaction
parameters, keeping three things strictly separate because they are separate
biological facts:

  1. *recognition*  - does the molecule bind, and how tightly (pKi -> KD)
  2. *kinetics*     - how fast does it bind and leave (kon, koff)
  3. *efficacy*     - what does binding do to the receptor (Black-Leff tau)

Affinity is predicted by Gaussian-process regression with a composite
Tanimoto-plus-descriptor kernel, fitted per target against the reference
table.  A GP is used deliberately: it returns a predictive *variance* that
grows as the query moves away from the training chemistry, which is exactly
the quantity the uncertainty engine needs and which a point-prediction model
cannot supply.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..chem import (
    Compound,
    Descriptors,
    fraction_neutral,
    make_compound,
    monoamine_substrate_score,
    morgan_fingerprint,
    parse_smiles,
    descriptors as compute_descriptors,
    tanimoto,
)
from ..core.engine import BaseEngine
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..data import reference as ref

AVOGADRO = 6.02214076e23
GAS_R = 8.314462618         # J/(mol K)
BODY_T = 310.15             # K, rat core temperature


# ---------------------------------------------------------------------------
# descriptor feature vector shared by logP calibration and the affinity GP
# ---------------------------------------------------------------------------

FEATURES = (
    "logp_raw", "mw", "tpsa", "hbd", "hba", "rotb", "rings", "aromatic_rings",
    "fraction_csp3", "n_basic", "halogens", "formal_charge",
)


def feature_vector(d: Descriptors) -> np.ndarray:
    return np.array(
        [
            d.logp_raw,
            d.mw / 100.0,
            d.tpsa / 100.0,
            d.hbd,
            d.hba,
            d.rotb,
            d.rings,
            d.aromatic_rings,
            d.fraction_csp3,
            d.n_basic,
            d.halogens,
            d.formal_charge,
        ],
        dtype=float,
    )


@dataclass
class Calibration:
    """Affine-plus-linear correction of the atom-contribution logP."""

    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    loo_rmse: float
    loo_mae: float
    n: int

    def predict(self, d: Descriptors) -> float:
        x = (feature_vector(d) - self.mean) / self.scale
        return float(self.weights[0] + x @ self.weights[1:])


def _ridge_loo(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Ridge fit with exact leave-one-out error via the hat matrix."""
    n, p = X.shape
    Xa = np.hstack([np.ones((n, 1)), X])
    P = np.eye(p + 1) * lam
    P[0, 0] = 0.0
    A = Xa.T @ Xa + P
    w = np.linalg.solve(A, Xa.T @ y)
    H = Xa @ np.linalg.solve(A, Xa.T)
    h = np.clip(np.diag(H), 0, 1 - 1e-9)
    resid = y - Xa @ w
    loo = resid / (1.0 - h)
    return w, float(np.sqrt(np.mean(loo**2)))


def calibrate_logp(entries: dict[str, tuple[str, float]]) -> Calibration:
    rows, ys = [], []
    for name, (smi, logp) in entries.items():
        try:
            d = compute_descriptors(parse_smiles(smi))
        except Exception:  # unparsable reference entries are skipped, not guessed
            continue
        rows.append(feature_vector(d))
        ys.append(logp)
    X = np.array(rows)
    y = np.array(ys)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    Xs = (X - mean) / scale
    best = None
    for lam in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        w, loo = _ridge_loo(Xs, y, lam)
        if best is None or loo < best[1]:
            best = (w, loo, lam)
    w, loo, lam = best
    Xa = np.hstack([np.ones((len(y), 1)), Xs])
    mae = float(np.mean(np.abs(y - Xa @ w)))
    return Calibration(weights=w, mean=mean, scale=scale, loo_rmse=loo,
                       loo_mae=mae, n=len(y))


# ---------------------------------------------------------------------------
# Gaussian process on chemical space
# ---------------------------------------------------------------------------


@dataclass
class TargetGP:
    """GP regression of pKi for one target over a composite chemical kernel."""

    target: str
    names: list[str]
    fps: list[np.ndarray]
    Xd: np.ndarray
    y: np.ndarray
    noise: np.ndarray
    alpha_mix: float = 0.7
    length: float = 2.0
    sigma_f: float = 1.0
    #: Prior mean of the process.  This must be an *inactive* pKi, not the mean
    #: of the training actives: the kernel decays towards the prior mean as a
    #: query moves away from known chemistry, so a data-mean prior makes the
    #: model assert high affinity, confidently, for molecules it has never seen
    #: anything like.  With an inactive prior the same query decays to "no
    #: measurable interaction", which is the correct default.
    prior_mean: float = 4.5
    L: np.ndarray | None = None
    weights: np.ndarray | None = None
    loo_rmse: float = float("nan")
    log_ml: float = float("nan")

    # ---- kernel -------------------------------------------------------
    def _k_rows(self, fps: list[np.ndarray], Xd: np.ndarray,
                fps2: list[np.ndarray], Xd2: np.ndarray) -> np.ndarray:
        nt = np.array([[tanimoto(a, b) for b in fps2] for a in fps])
        d2 = (
            np.sum(Xd**2, axis=1)[:, None]
            + np.sum(Xd2**2, axis=1)[None, :]
            - 2 * Xd @ Xd2.T
        )
        rbf = np.exp(-0.5 * np.maximum(d2, 0) / self.length**2)
        return self.sigma_f**2 * (self.alpha_mix * nt + (1 - self.alpha_mix) * rbf)

    def fit(self) -> None:
        n = len(self.y)
        best = None
        grid_a = (0.5, 0.7, 0.9) if n >= 6 else (0.8,)
        grid_l = (1.0, 2.0, 4.0) if n >= 6 else (2.0,)
        grid_s = (0.5, 1.0, 1.5)
        for a in grid_a:
            for l in grid_l:
                for s in grid_s:
                    self.alpha_mix, self.length, self.sigma_f = a, l, s
                    try:
                        ml, loo = self._fit_once()
                    except np.linalg.LinAlgError:
                        continue
                    if best is None or ml > best[0]:
                        best = (ml, loo, a, l, s)
        if best is None:
            raise RuntimeError(f"GP fit failed for target {self.target}")
        self.log_ml, self.loo_rmse, self.alpha_mix, self.length, self.sigma_f = best
        self._fit_once()

    def _fit_once(self) -> tuple[float, float]:
        K = self._k_rows(self.fps, self.Xd, self.fps, self.Xd)
        K = K + np.diag(self.noise**2) + 1e-8 * np.eye(len(self.y))
        self.L = np.linalg.cholesky(K)
        yc = self.y - self.prior_mean
        self.weights = np.linalg.solve(self.L.T, np.linalg.solve(self.L, yc))
        # log marginal likelihood
        log_ml = float(
            -0.5 * yc @ self.weights
            - np.sum(np.log(np.diag(self.L)))
            - 0.5 * len(yc) * math.log(2 * math.pi)
        )
        # exact LOO for a GP: mu_i - y_i = -alpha_i / Kinv_ii
        Kinv = np.linalg.inv(K)
        loo_res = self.weights / np.diag(Kinv)
        loo = float(np.sqrt(np.mean(loo_res**2)))
        return log_ml, loo

    def predict(self, fp: np.ndarray, xd: np.ndarray) -> tuple[float, float, float]:
        """Return (pKi mean, pKi sd, max similarity to the training set)."""
        ks = self._k_rows([fp], xd[None, :], self.fps, self.Xd)[0]
        mu = self.prior_mean + float(ks @ self.weights)
        v = np.linalg.solve(self.L, ks)
        kss = self.sigma_f**2 * (self.alpha_mix * 1.0 + (1 - self.alpha_mix) * 1.0)
        var = max(kss - float(v @ v), 1e-6)
        sim = max(tanimoto(fp, f) for f in self.fps)
        # inflate the GP sd by the fitted LOO error: the GP variance reflects
        # kernel distance, the LOO reflects the irreducible model error
        sd = math.sqrt(var + (self.loo_rmse if np.isfinite(self.loo_rmse) else 1.0) ** 2)
        return mu, sd, sim


@dataclass
class Interaction:
    """One predicted molecule-target interaction with its full parameter set."""

    target: str
    pKi: float
    pKi_sd: float
    KD_nM: float
    kon: float          # 1/(M s)
    koff: float         # 1/s
    tau: float          # Black-Leff transducer ratio
    tau_sd: float
    mechanism: str      # agonist | partial_agonist | antagonist | inverse_agonist
                        # | uptake_blocker | releaser | channel_blocker
    releaser_efficacy: float
    #: Measured EC50 for *releasing* this transporter's transmitter, in nM, or
    #: zero when no release assay has been entered for this compound.  It is
    #: not the binding constant and must not be derived from one: at a
    #: monoamine transporter the two differ by one to two orders of magnitude,
    #: because occupying a carrier and being carried through it are different
    #: events with different concentration-responses.  Zero means the drive
    #: has to fall back on occupancy, which the engine says out loud.
    release_ec50_nM: float
    similarity: float   # nearest-neighbour Tanimoto in the training set
    confidence: Confidence
    evidence: Evidence
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "target": self.target,
            "pKi": round(self.pKi, 2),
            "pKi_sd": round(self.pKi_sd, 2),
            "KD_nM": float(f"{self.KD_nM:.4g}"),
            "kon_M-1s-1": float(f"{self.kon:.3g}"),
            "koff_s-1": float(f"{self.koff:.3g}"),
            "residence_time_s": float(f"{1.0/max(self.koff,1e-12):.3g}"),
            "tau": round(self.tau, 3),
            "mechanism": self.mechanism,
            "nearest_training_similarity": round(self.similarity, 3),
            "confidence": self.confidence.value,
        }


class MolecularEngine(BaseEngine):
    name = "molecular"
    order = 10

    def __init__(self, *, affinity_rows: list[dict] | None = None,
                 pki_cutoff: float = 4.0, max_targets: int = 16,
                 inactive_pki: float = 4.5,
                 min_similarity: float = 0.30):
        self.pki_cutoff = pki_cutoff
        self.max_targets = max_targets
        self.inactive_pki = inactive_pki
        self.min_similarity = min_similarity
        self.domain_report: list[dict] = []
        rows = list(ref.affinity_rows())
        if affinity_rows:
            # user rows override the prior for the same (name,target)
            override = {(r["name"], r["target"]) for r in affinity_rows}
            rows = [r for r in rows if (r["name"], r["target"]) not in override]
            rows += affinity_rows
        self.rows = rows
        self.logp_cal = calibrate_logp(ref.LOGP_REFERENCE)
        self._cache: dict[str, Compound] = {}
        self.gps: dict[str, TargetGP] = {}
        self._build_gps()
        self.params = ParamSet(
            "molecular.v1",
            {
                "kon_diffusion_limit": Param(
                    1.0e9, "1/(M s)", Evidence.NOMINAL,
                    "Smoluchowski diffusion limit for a small ligand",
                    cv=0.4, lower=1e6, upper=1e10,
                ),
                "kon_efficiency": Param(
                    0.02, "dimensionless", Evidence.ASSUMED,
                    "fraction of encounters that are productive; governs kon",
                    cv=0.8, lower=1e-5, upper=1.0,
                ),
                "logp_calibration_rmse": Param(
                    self.logp_cal.loo_rmse, "log units", Evidence.FITTED,
                    "leave-one-out error of the calibrated logP model",
                    sd=0.0,
                ),
                "tau_similarity_floor": Param(
                    0.35, "Tanimoto", Evidence.ASSUMED,
                    "below this nearest-neighbour similarity, efficacy is not inferred",
                    cv=0.2, lower=0.0, upper=1.0,
                ),
                "inactive_pki_prior": Param(
                    self.inactive_pki, "pKi", Evidence.ASSUMED,
                    "prior mean of the affinity process, i.e. the affinity "
                    "assumed in the absence of any similar training ligand",
                    cv=0.0, lower=3.0, upper=6.0,
                ),
            },
        )

    # ---- model construction --------------------------------------------
    def _build_gps(self) -> None:
        by_target: dict[str, list[dict]] = {}
        for r in self.rows:
            by_target.setdefault(r["target"], []).append(r)
        for tgt, rs in by_target.items():
            fps, Xd, ys, noise, names = [], [], [], [], []
            for r in rs:
                try:
                    mol = parse_smiles(r["smiles"])
                except Exception:
                    continue
                d = compute_descriptors(mol)
                fps.append(morgan_fingerprint(mol))
                Xd.append(self._gp_features(d))
                ys.append(r["pKi"])
                noise.append(r.get("sd", 0.5))
                names.append(r["name"])
            if len(ys) < 3:
                continue
            gp = TargetGP(
                target=tgt, names=names, fps=fps, Xd=np.array(Xd),
                y=np.array(ys), noise=np.array(noise),
                prior_mean=self.inactive_pki,
            )
            gp.fit()
            self.gps[tgt] = gp

    def _gp_features(self, d: Descriptors) -> np.ndarray:
        """Standardised descriptor block used inside the GP kernel."""
        logp = self.logp_cal.predict(d)
        return np.array(
            [
                logp / 2.0,
                d.tpsa / 50.0,
                d.mw / 150.0,
                d.aromatic_rings / 2.0,
                d.n_basic,
                (d.strongest_base_pka or 0.0) / 10.0,
                d.rotb / 5.0,
                d.hbd / 2.0,
                d.fraction_csp3,
                d.halogens / 2.0,
            ],
            dtype=float,
        )

    # ---- compound registration -----------------------------------------
    def register(self, name: str, smiles: str, *, meta: dict | None = None) -> Compound:
        key = f"{name}|{smiles}"
        if key in self._cache:
            return self._cache[key]
        mol = parse_smiles(smiles)
        d = compute_descriptors(mol)
        logp = self.logp_cal.predict(d)
        fn = fraction_neutral(d)
        c = Compound(
            name=name, smiles=smiles, mol=mol, desc=d,
            fp=morgan_fingerprint(mol), logp=logp,
            logd74=logp + math.log10(max(fn, 1e-6)),
            meta=dict(meta or {}),
        )
        self._cache[key] = c
        return c

    # ---- the core prediction -------------------------------------------
    def profile(self, cmp: Compound, *, rng: np.random.Generator | None = None,
                sample: bool = False) -> list[Interaction]:
        """Predicted interaction profile of a compound across all targets."""
        xd = self._gp_features(cmp.desc)
        th = self.params.nominal()
        out: list[Interaction] = []
        self.domain_report = []
        for tgt, gp in self.gps.items():
            mu, sd, sim = gp.predict(cmp.fp, xd)
            if sim < self.min_similarity:
                # Outside the applicability domain.  Reporting "no interaction"
                # here would be a claim the data cannot support, so the target
                # is reported as not assessable instead.
                self.domain_report.append({
                    "target": tgt,
                    "status": "not_assessable",
                    "nearest_training_similarity": round(sim, 3),
                    "reason": f"nearest training ligand at {tgt} is only "
                              f"{sim:.2f} Tanimoto away; neither activity nor "
                              "inactivity can be inferred",
                })
                continue
            pki = mu
            if sample and rng is not None:
                pki = rng.normal(mu, sd)
            if pki < self.pki_cutoff:
                self.domain_report.append({
                    "target": tgt, "status": "predicted_inactive",
                    "nearest_training_similarity": round(sim, 3),
                    "predicted_pKi": round(float(pki), 2)})
                continue
            kd_M = 10.0 ** (-pki)
            kon = th["kon_diffusion_limit"] * th["kon_efficiency"]
            # heavier, more flexible ligands associate more slowly
            kon *= (300.0 / max(cmp.desc.mw, 80.0)) ** 0.5
            kon *= math.exp(-0.05 * cmp.desc.rotb)
            koff = kon * kd_M
            tau, tau_sd, mech, rel, notes, conf = self._efficacy(cmp, tgt, sim)
            rel_ec50 = self._release_potency(cmp, tgt, rel, notes)
            out.append(
                Interaction(
                    target=tgt, pKi=pki, pKi_sd=sd, KD_nM=kd_M * 1e9,
                    kon=kon, koff=koff, tau=tau, tau_sd=tau_sd,
                    mechanism=mech, releaser_efficacy=rel,
                    release_ec50_nM=rel_ec50, similarity=sim,
                    confidence=conf,
                    evidence=Evidence.FITTED if sim > 0.6 else Evidence.DERIVED,
                    notes=notes,
                )
            )
        out.sort(key=lambda i: -i.pKi)
        return out[: self.max_targets]

    @staticmethod
    def _release_potency(cmp: Compound, target: str, releaser_efficacy: float,
                        notes: list[str]) -> float:
        """Measured EC50 for releasing, in nM, by exact compound name or zero.

        Exact match only, deliberately.  Everything else in this engine is
        inferred across chemical space by similarity, and a release potency is
        the one quantity where that would be worse than refusing: the same
        scaffold spans two orders of magnitude -- amphetamine releases dopamine
        with an EC50 of 24.8 nM and fenfluramine, which is an amphetamine with
        a trifluoromethyl and an N-ethyl, releases none at all below 10 uM --
        so a neighbour's potency carries no information about this compound's.

        Returning zero is a statement that the release concentration-response
        has not been measured for this compound, and the note says so, because
        the alternative the engine then falls back on -- occupancy at the
        binding constant -- is known to put the drive in the wrong regime by
        about seventy-fold for the compounds where both are known.
        """
        table = ref.RELEASE_EC50_nM.get(cmp.name, None)
        if table is None:
            for nm, row in ref.RELEASE_EC50_nM.items():
                if nm.lower() == cmp.name.lower():
                    table = row
                    break
        if releaser_efficacy <= 0.0:
            return 0.0
        if table is None or target not in table:
            notes.append(
                "no measured release EC50 for this compound at this "
                "transporter; reverse transport is driven by binding "
                "occupancy instead, which for the compounds where both are "
                "known is about seventyfold too weak a potency")
            return 0.0
        ec50 = float(table[target])
        notes.append(
            f"release EC50 {ec50:.3g} nM, measured in rat synaptosomes; "
            "reverse transport is driven by this and not by the binding "
            "constant")
        return ec50

    def _efficacy(self, cmp: Compound, target: str, sim: float):
        """Similarity-weighted inference of functional efficacy.

        Deliberately conservative.  If the compound is not close to any
        reference ligand with annotated efficacy at this target, the engine
        returns a wide distribution spanning antagonist to partial agonist and
        marks the step as the limiting uncertainty, rather than inventing an
        activation profile.
        """
        tg = ref.TARGETS.get(target)
        notes: list[str] = []
        # exact match on a known ligand
        for (lig, t), tau in ref.EFFICACY_PRIOR.items():
            if t == target and lig.lower() == cmp.name.lower():
                mech = self._mechanism(target, tau, ref.RELEASER_PRIOR.get(lig, {}).get(target, 0.0))
                rel = ref.RELEASER_PRIOR.get(lig, {}).get(target, 0.0)
                notes.append("efficacy taken from annotated reference ligand")
                return tau, 0.15 * abs(tau) + 0.05, mech, rel, notes, Confidence.MODERATE
        # similarity-weighted average over annotated ligands at this target
        gp = self.gps.get(target)
        pairs: list[tuple[float, float, float]] = []  # (weight, tau, releaser)
        if gp is not None:
            for nm, fp in zip(gp.names, gp.fps):
                tau = ref.EFFICACY_PRIOR.get((nm, target))
                if tau is None:
                    continue
                s = tanimoto(cmp.fp, fp)
                pairs.append((s, tau, ref.RELEASER_PRIOR.get(nm, {}).get(target, 0.0)))
        floor = self.params.v("tau_similarity_floor")
        if not pairs:
            notes.append("no annotated efficacy data at this target")
            rel = self._structural_releaser(cmp, target, notes)
            return (0.0, 1.0, self._unknown_mechanism(target, rel), rel, notes,
                    Confidence.SPECULATIVE)
        pairs.sort(key=lambda p: -p[0])
        top = pairs[:5]
        if top[0][0] < floor:
            notes.append(
                f"nearest efficacy-annotated ligand at {target} is only "
                f"{top[0][0]:.2f} Tanimoto away; efficacy not inferred"
            )
            # widest honest statement: unknown sign and magnitude
            rel = self._structural_releaser(cmp, target, notes)
            return (0.0, 1.5, self._unknown_mechanism(target, rel), rel, notes,
                    Confidence.SPECULATIVE)
        w = np.array([max(p[0] - floor, 1e-6) ** 3 for p in top])
        w = w / w.sum()
        taus = np.array([p[1] for p in top])
        rels = np.array([p[2] for p in top])
        tau = float(w @ taus)
        spread = float(np.sqrt(w @ (taus - tau) ** 2))
        rel = float(w @ rels)
        tau_sd = max(spread, 0.3 * (1.0 - top[0][0]) * (abs(tau) + 1.0))
        conf = (
            Confidence.MODERATE if top[0][0] > 0.7
            else Confidence.LOW if top[0][0] > 0.45
            else Confidence.SPECULATIVE
        )
        notes.append(
            f"efficacy inferred from {len(top)} neighbours "
            f"(max similarity {top[0][0]:.2f})"
        )
        return tau, tau_sd, self._mechanism(target, tau, rel), rel, notes, conf

    @staticmethod
    def _unknown_mechanism(target: str, releaser: float) -> str:
        """What to call an interaction whose efficacy could not be inferred.

        The answer is almost always "we do not know", and the label says so
        rather than defaulting to antagonist, because an unannotated chemotype
        at a receptor could be anything and ``tau = 0`` is the midpoint of a
        wide distribution rather than a conclusion.  A transporter is the one
        exception: there the structural rule *does* reach a conclusion about
        the mechanism -- translocated or not -- even though it says nothing
        about intrinsic activity, so suppressing it would discard the only
        thing that was actually established.
        """
        tg = ref.TARGETS.get(target)
        if tg is not None and tg.transduction == "transporter":
            return "releaser" if releaser > 0.3 else "uptake_blocker"
        return "binding_only_unknown_efficacy"

    @staticmethod
    def _structural_releaser(cmp: Compound, target: str,
                             notes: list[str]) -> float:
        """Substrate status from structure, for a ligand similarity cannot place.

        Reached only where the engine has no efficacy evidence at all at this
        target.  The old behaviour there was to return zero releasing efficacy,
        which is not an absence of a claim: it is the specific claim that the
        molecule is a pure uptake blocker, and for a monoamine transporter that
        is the difference between a small rise in extracellular transmitter and
        a tenfold one.  Returning the structural score instead means a novel
        arylalkylamine is predicted to reverse the carrier because of what it
        is shaped like, which is the mechanism, rather than because something
        similar to it was once annotated.

        Only transporters are treated this way; at a receptor or a channel
        there is no translocation to predict and the score is not consulted.
        """
        tg = ref.TARGETS.get(target)
        if tg is None or tg.transduction != "transporter":
            return 0.0
        score = monoamine_substrate_score(cmp.mol, cmp.desc)
        if score <= 0.05:
            notes.append(
                f"structure carries no monoamine transporter substrate motif, "
                f"so {target} is treated as uptake blockade")
            return 0.0
        notes.append(
            f"substrate motif recognised structurally (score {score:.2f}): "
            f"predicted to be translocated by {target} and therefore to "
            "reverse it, not merely occupy it")
        return float(score)

    @staticmethod
    def _mechanism(target: str, tau: float, releaser: float) -> str:
        tg = ref.TARGETS.get(target)
        if tg and tg.transduction == "transporter":
            return "releaser" if releaser > 0.3 else "uptake_blocker"
        if tg and tg.transduction == "channel":
            return "channel_blocker"
        if tau <= -0.05:
            return "inverse_agonist"
        if tau < 0.05:
            return "antagonist"
        if tau < 3.0:
            return "partial_agonist"
        return "agonist"

    # ---- diagnostics ----------------------------------------------------
    def model_report(self) -> dict:
        return {
            "logP_model": {
                "n_reference": self.logp_cal.n,
                "loo_rmse_log_units": round(self.logp_cal.loo_rmse, 3),
                "train_mae_log_units": round(self.logp_cal.loo_mae, 3),
            },
            "applicability_domain": {
                "inactive_prior_pKi": self.inactive_pki,
                "min_similarity_to_predict": self.min_similarity,
            },
            "affinity_models": {
                t: {
                    "n_train": len(gp.y),
                    "loo_rmse_pKi": round(gp.loo_rmse, 3),
                    "kernel_mix_tanimoto": gp.alpha_mix,
                    "log_marginal_likelihood": round(gp.log_ml, 2),
                }
                for t, gp in sorted(self.gps.items())
            },
        }
