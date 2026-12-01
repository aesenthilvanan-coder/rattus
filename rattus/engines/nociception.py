"""R12 - nociception: primary afferents, the dorsal horn, and what modulates it.

This is the domain the organism had no mechanism for at all, and the one where
that showed most: sixty-seven corpus rows across seven endpoints were refused
outright, because an analgesia measurement cannot be derived from a model with
no afferent, no dorsal horn and no descending control.  Refusing them was
right.  Building the pathway is better.

The design follows what the measurements actually separate, because an
analgesic assay is not one assay:

* **A naive thermal withdrawal** -- tail flick, hot plate -- is a spinal reflex
  driven by an unsensitised A-delta and C-fibre barrage.  An opioid shifts it;
  a non-steroidal anti-inflammatory barely does, because there is no
  prostaglandin to remove; a gabapentinoid does not move it at all.
* **An inflamed threshold** -- formalin's second phase, von Frey after
  carrageenan -- is prostaglandin-sensitised.  Here a cyclooxygenase inhibitor
  works, and works in proportion to how much sensitisation there is to undo.
* **A neuropathic threshold** -- von Frey after spinal nerve ligation -- is
  maintained by alpha-2-delta-dependent trafficking and by a loss of
  descending inhibition.  This is where a gabapentinoid is effective and a
  non-steroidal is not, and where a noradrenaline reuptake inhibitor is
  effective although it does nothing to a naive tail flick.

Those three dissociations are the content of the domain.  A model that scored
well on tail flick by applying one analgesia gain to everything would have
learnt nothing, so the preparation is part of the simulation: the organism is
naive, inflamed or nerve-injured, and which one it is changes which mechanisms
can reach the output.

Every modulator enters through a receptor population at a real site, so none
of it is an analgesia table.  Opioid inhibition is read at the spinal cord and
at the brainstem separately, because the two have different roles and because
that is what makes intrathecal and systemic morphine differ.  Descending
monoaminergic inhibition is read from the spinal noradrenaline and serotonin
the transmitter engine already integrates, so a reuptake inhibitor becomes an
analgesic in the neuropathic preparation without anything being added for it.
"""

from __future__ import annotations

import numpy as np

from ..core.engine import BaseEngine, Context
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout

#: The three preparations the corpus's endpoints imply, and the only ones.
PREPARATIONS = ("naive", "inflamed", "nerve_injury")


class NociceptionEngine(BaseEngine):
    """Afferent drive, dorsal-horn gain, and descending and segmental control."""

    name = "nociception"
    #: after the neural engine, because descending inhibition is read from the
    #: spinal transmitter pools it solves, and before behaviour, which uses the
    #: nociceptive output to set guarding and freezing
    order = 70
    tick_hz = 1.0
    #: an observer: it integrates sensitisation but reads everything else, and
    #: nothing in any other engine's right-hand side depends on its output
    #: within a tick
    mutates_state = True

    def __init__(self, *, receptor=None, preparation: str = "naive"):
        if preparation not in PREPARATIONS:
            raise ValueError(
                f"preparation {preparation!r} is not one of {PREPARATIONS}")
        self.receptor = receptor
        self.preparation = preparation
        self.params = ParamSet(
            "nociception.v1",
            {
                "afferent_gain": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "drive from a noxious stimulus to the dorsal horn in a "
                    "naive animal, normalised so that a vehicle animal's "
                    "output is 1.0",
                    cv=0.3, lower=0.1, upper=5.0,
                    note="Normalised rather than physical.  Every endpoint in "
                         "the corpus is a ratio to a vehicle animal, so an "
                         "absolute afferent firing rate would be a number the "
                         "measurements cannot test, and asserting one would "
                         "be worse than normalising."),
                "prostaglandin_gain": Param(
                    1.6, "x per unit PG", Evidence.NOMINAL,
                    "peripheral and spinal sensitisation per unit "
                    "prostaglandin above resting",
                    cv=0.4, lower=0.0, upper=6.0,
                    note="Set by how much a non-steroidal anti-inflammatory "
                         "can recover rather than by a prostaglandin "
                         "concentration: a full cyclooxygenase block returns "
                         "an inflamed threshold most of the way to naive and "
                         "not past it, which bounds this from above, and "
                         "leaves a naive threshold alone, which is what makes "
                         "it a sensitisation term and not an analgesia term."),
                "cox2_spinal_share": Param(
                    0.75, "fraction", Evidence.NOMINAL,
                    "share of the prostaglandin that sets nociceptive gain "
                    "which comes from COX-2 rather than COX-1",
                    cv=0.25, lower=0.0, upper=1.0,
                    note="The dissociation this carries is a real one: a "
                         "COX-2-selective inhibitor is as analgesic as a "
                         "non-selective one and not as ulcerogenic, so most "
                         "of the antinociceptive effect has to come from the "
                         "inducible isoform while the gastric liability comes "
                         "from the constitutive one."),
                "opioid_spinal_gain": Param(
                    0.90, "fraction", Evidence.FITTED,
                    "maximum fractional inhibition of dorsal-horn output by a "
                    "full mu-opioid response at the spinal cord",
                    cv=0.2, lower=0.0, upper=1.0,
                    note="FITTED, against the morphine tail-flick dose "
                         "series, and the analgesia magnitude domain is "
                         "therefore calibration for this parameter and not a "
                         "test of it -- the same discipline the releaser gain "
                         "is held to.  What stays a test is everything the "
                         "two opioid gains cannot absorb: the ordering of "
                         "tail flick against hot plate, the ordering of mu "
                         "against kappa, the dose-response shape, naloxone "
                         "reversing it, and every compound that reaches the "
                         "dorsal horn by another route."),
                "opioid_supraspinal_gain": Param(
                    0.55, "fraction", Evidence.FITTED,
                    "maximum fractional inhibition from the brainstem mu "
                    "population, acting through descending control",
                    cv=0.3, lower=0.0, upper=1.0),
                "kappa_gain": Param(
                    0.45, "fraction", Evidence.NOMINAL,
                    "maximum fractional inhibition by a full kappa response",
                    cv=0.3, lower=0.0, upper=1.0,
                    note="Lower than mu against a thermal stimulus, which is "
                         "the measured ordering: a kappa agonist is "
                         "antinociceptive in a visceral or mechanical test and "
                         "weak in tail flick."),
                "delta_gain": Param(
                    0.25, "fraction", Evidence.ASSUMED,
                    "maximum fractional inhibition by a full delta response",
                    cv=0.4, lower=0.0, upper=1.0),
                "cb1_gain": Param(
                    0.50, "fraction", Evidence.NOMINAL,
                    "maximum fractional inhibition by a full CB1 response at "
                    "the spinal cord and brainstem",
                    cv=0.3, lower=0.0, upper=1.0),
                "alpha2_gain": Param(
                    0.45, "fraction", Evidence.NOMINAL,
                    "maximum fractional inhibition by a full alpha-2A "
                    "response, the spinal arm of descending noradrenergic "
                    "control",
                    cv=0.3, lower=0.0, upper=1.0),
                "monoamine_descending_gain": Param(
                    0.35, "fraction per fold", Evidence.ASSUMED,
                    "inhibition per fold rise in spinal noradrenaline and "
                    "serotonin above resting",
                    cv=0.5, lower=0.0, upper=1.5,
                    note="This is the term that makes a noradrenaline "
                         "reuptake inhibitor an analgesic in the neuropathic "
                         "preparation without anything being entered for it: "
                         "the drug raises the transmitter the transmitter "
                         "engine already integrates, and descending "
                         "inhibition follows.  It is gated by sensitisation, "
                         "because the same drugs do little to a naive thermal "
                         "threshold."),
                "nmda_windup_gain": Param(
                    0.9, "x", Evidence.NOMINAL,
                    "additional dorsal-horn gain from NMDA-dependent wind-up "
                    "at full sensitisation",
                    cv=0.4, lower=0.0, upper=3.0,
                    note="Wind-up is why an NMDA channel blocker is "
                         "antinociceptive in formalin's second phase and in "
                         "neuropathic allodynia and close to inactive in the "
                         "first phase and in naive tail flick.  Gating it on "
                         "sensitisation is what produces that pattern; a "
                         "flat NMDA analgesia term would not."),
                "a2d_gain": Param(
                    0.55, "fraction", Evidence.NOMINAL,
                    "maximum fractional reduction in evoked dorsal-horn "
                    "transmission by a full alpha-2-delta occupancy, at full "
                    "sensitisation",
                    cv=0.3, lower=0.0, upper=1.0,
                    note="Gated on sensitisation, and that gate is the "
                         "mechanism rather than a convenience.  A "
                         "gabapentinoid acts on the trafficking of calcium "
                         "channels to the terminal, and the subunit is "
                         "upregulated in an injured dorsal root ganglion, so "
                         "the drug has a target to act on in a neuropathic "
                         "animal and very little in a naive one.  That is "
                         "exactly the measured selectivity: effective against "
                         "nerve-injury allodynia, inactive against naive tail "
                         "flick."),
                "sensitisation_inflamed": Param(
                    1.0, "normalised", Evidence.NOMINAL,
                    "sensitisation reached in the inflamed preparation",
                    cv=0.3, lower=0.0, upper=3.0),
                "sensitisation_nerve_injury": Param(
                    1.2, "normalised", Evidence.NOMINAL,
                    "sensitisation reached after spinal nerve ligation",
                    cv=0.3, lower=0.0, upper=3.0,
                    note="Slightly above the inflamed preparation, which is "
                         "the measured ordering of the two allodynias, and "
                         "the reason a nerve-injured threshold falls further "
                         "than an inflamed one."),
                "sensitisation_tau_s": Param(
                    900.0, "s", Evidence.ASSUMED,
                    "time constant over which a preparation reaches its "
                    "sensitised state", cv=0.5, lower=60.0, upper=7200.0),
                "immune_sensitisation_gain": Param(
                    0.8, "per unit", Evidence.ASSUMED,
                    "sensitisation contributed by a circulating inflammatory "
                    "signal, which is how a lipopolysaccharide challenge "
                    "produces hyperalgesia without a separate preparation",
                    cv=0.5, lower=0.0, upper=3.0),
                "functional_affinity_shift": Param(
                    100.0, "x KD", Evidence.NOMINAL,
                    "ratio of an agonist's functional EC50 at a circuit to "
                    "its binding dissociation constant",
                    cv=0.6, lower=1.0, upper=1000.0,
                    note="One global number, applied to every modulator this "
                         "engine reads, rather than a per-compound fudge.  "
                         "The basis is the standard one: a radioligand "
                         "displacement assay measures affinity for the "
                         "high-affinity G-protein-coupled state, and "
                         "functional EC50 values for Gi-coupled agonists "
                         "routinely sit one to two orders of magnitude above "
                         "the Ki for the same ligand at the same receptor.  "
                         "A hundred is the middle of that range.\n\n"
                         "It is doing real work and is the weakest assumption "
                         "in this engine, so it is worth being plain about "
                         "what would overturn it: a measured occupancy and a "
                         "measured effect at the same dose for any one of "
                         "these ligands.  The corpus has occupancy rows, and "
                         "they are scored independently of this parameter, "
                         "because receptor occupancy is read from the binding "
                         "constant as it should be -- this shift applies only "
                         "where an occupancy is being turned into a circuit "
                         "effect."),
                "residual_transmission": Param(
                    0.08, "fraction", Evidence.NOMINAL,
                    "share of the afferent barrage that reaches the brain "
                    "however completely the dorsal horn is inhibited",
                    cv=0.4, lower=0.01, upper=0.5,
                    note="Not a numerical guard, although it also prevents a "
                         "divide-by-zero.  No analgesic abolishes "
                         "nociception: a fully occupied dorsal horn still "
                         "transmits, which is why an opioid dose-response "
                         "reaches a plateau rather than an asymptote at "
                         "infinity and why a rat on a high dose of morphine "
                         "still withdraws eventually.  Without it the model "
                         "predicts an infinite withdrawal latency, which is "
                         "not a large number but a different kind of "
                         "statement."),
                "drive_tau_s": Param(
                    10.0, "s", Evidence.ASSUMED,
                    "time constant over which dorsal-horn gain follows its "
                    "modulators", cv=0.5, lower=1.0, upper=120.0,
                    note="Short compared with every measurement window in the "
                         "corpus, so it does not shape any scored number; it "
                         "exists so that the drives are state and a window "
                         "statistic has a trajectory to take."),
                "latency_exponent": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "exponent relating a withdrawal latency to the inverse of "
                    "dorsal-horn output",
                    cv=0.3, lower=0.3, upper=2.0,
                    note="One, meaning latency is inversely proportional to "
                         "output.  A reflex fires when an integrator crosses "
                         "a threshold, and for a constant stimulus the time "
                         "to cross goes as the reciprocal of the rate, so the "
                         "exponent is a consequence of the threshold model "
                         "rather than a fitted shape."),
                "supraspinal_share_hot_plate": Param(
                    0.55, "fraction", Evidence.NOMINAL,
                    "share of the hot-plate response that is supraspinal, "
                    "against a tail flick that is spinal",
                    cv=0.3, lower=0.0, upper=1.0,
                    note="The two assays are separated here because they are "
                         "separated experimentally: spinal transection "
                         "abolishes the hot-plate response and leaves the "
                         "tail flick, so a drug acting only at the brainstem "
                         "moves one and not the other."),
            },
        )

    # ---- state ----------------------------------------------------------
    #: The three drives, which are state rather than algebraic for one
    #: reason: every nociception row in the corpus states a measurement
    #: window, and a window statistic needs a trajectory.  Reading the value
    #: at the end of a run instead is the error that made the dialysis reader
    #: wrong by sixfold, and it would be the same error here.  Dorsal-horn
    #: gain does not change instantaneously in any case.
    DRIVES = ("tail_flick", "hot_plate", "mechanical")

    def declare(self, layout: StateLayout) -> None:
        layout.add("noci.sensitisation", ["dorsal_horn"], units="normalised",
                   scale=1.0, lower=0.0)
        layout.add("noci.drive", list(self.DRIVES), units="x vehicle",
                   scale=1.0, lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl = layout.block("noci.sensitisation").slice
        self._sl_drive = layout.block("noci.drive").slice
        self._idx: dict[str, list[int]] = {}
        if self.receptor is None:
            return
        want = {
            "mu_spinal": ("MOR", ("spinal_cord",)),
            "mu_supra": ("MOR", ("brainstem", "thalamus")),
            "kappa": ("KOR", ("spinal_cord", "brainstem")),
            "delta": ("DOR", ("spinal_cord", "brainstem")),
            "cb1": ("CB1", ("spinal_cord", "brainstem")),
            "alpha2": ("A2A_adr", ("spinal_cord", "brainstem")),
            "nmda": ("NMDA", ("spinal_cord",)),
            "a2d": ("CACNA2D1", ("spinal_cord",)),
            "cox1": ("COX1", ("spinal_cord", "vasculature")),
            "cox2": ("COX2", ("spinal_cord", "hypothalamus")),
        }
        for key, (target, sites) in want.items():
            idx = [self.receptor.index[f"{target}@{s}"] for s in sites
                   if f"{target}@{s}" in self.receptor.index]
            self._idx[key] = idx

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        th = self.theta(ctx)
        self._target = {
            "naive": 0.0,
            "inflamed": th["sensitisation_inflamed"],
            "nerve_injury": th["sensitisation_nerve_injury"],
        }[self.preparation]
        # The preparation starts at its target, not at zero.  It is
        # established before the drug is given and not during the session: a
        # spinal nerve ligation is done one to two weeks before testing and a
        # carrageenan paw is inflamed for hours before the first threshold is
        # taken.  Ramping it up during the run would leave the vehicle animal
        # drifting through the measurement window, and since every corpus row
        # is a fraction of that animal, a drifting control is read as a drug
        # effect in whichever direction it drifts.  The time constant is still
        # used, for the part of sensitisation that genuinely is within-session:
        # an inflammatory challenge delivered during the simulation.
        state.set("noci.sensitisation", [self._target])
        state.set("noci.drive", [1.0] * len(self.DRIVES))
        self._settle_drive = True
        self.explain(
            ctx,
            f"nociceptive pathway initialised in the {self.preparation} "
            "preparation",
            quantities={"preparation": self.preparation,
                        "sensitisation_target": self._target,
                        "modulator_populations":
                            sum(len(v) for v in self._idx.values())},
            evidence=Evidence.NOMINAL,
            confidence=Confidence.LOW,
        )

    # ---- helpers --------------------------------------------------------
    def _resp(self, y, ctx, key: str) -> float:
        """Mean response above baseline for one modulator group, 0 if absent."""
        idx = self._idx.get(key) or []
        if not idx or self.receptor is None:
            return 0.0
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None:
            slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
            resp = self.receptor.responses(y, slope, ctx)
        base = self.receptor.baseline_responses(ctx)
        return float(np.mean(np.asarray(resp)[idx] - np.asarray(base)[idx]))

    def _activation(self, y, ctx, key: str) -> float:
        """Occupancy times intrinsic efficacy, averaged over a group's sites.

        Not the transducer response, and the difference decides whether this
        engine can reproduce an analgesia dose-response at all.  The Black-Leff
        response is the right quantity for a second-messenger readout and it
        saturates: morphine's mu response runs from 0.67 at 1 mg/kg to 0.84 at
        5, a range of 1.3, while the measured tail-flick effect over the same
        doses runs from 1.25-fold to 2.6, which needs the driving term to
        change by about 3.5.  A saturating term cannot produce a steep
        endpoint, and no gain fixes that because the shape is wrong rather
        than the scale.

        What a circuit-level inhibition tracks is how many receptors are
        modulated and how hard each one pushes, so this is fractional
        occupancy multiplied by the ligand's intrinsic activity,
        ``tau / (1 + tau)``.  That keeps the three things the corpus actually
        separates:

        * an antagonist has ``tau = 0`` and contributes nothing, so naloxone is
          not an analgesic -- which using occupancy alone would have made it;
        * it still *occupies*, and occupancy here is competitive, so naloxone
          reverses morphine without any term being written for the
          interaction;
        * a partial agonist is partial, so buprenorphine sits between.
        """
        idx = self._idx.get(key) or []
        if not idx or self.receptor is None:
            return 0.0
        th = self.theta(ctx)
        cd = np.asarray(self.receptor.drug_conc_M(y))[idx]
        kd = np.asarray(self.receptor.kd_d)[idx]
        tau = np.asarray(self.receptor.tau_d)[idx]
        e = np.abs(tau) / (1.0 + np.abs(tau))
        # The functional potency of an agonist is not its binding constant.
        # A displacement assay reports affinity for the high-affinity,
        # G-protein-coupled state, and the fraction of receptor in that state
        # in a membrane preparation is far higher than the fraction a
        # concentration has to activate to move a circuit, so a functional
        # EC50 sits one to two orders above a binding Ki for the same ligand.
        #
        # Without this the engine cannot have a dose-response at all, and the
        # reason is worth recording because it is not obvious: morphine's
        # binding constant at mu is 2.6 nM and the unbound brain concentration
        # after 1 mg/kg is about 170 nM, so occupancy is already 98 per cent
        # at the lowest dose in the corpus and 99 per cent at the highest.
        # Nothing computed from that occupancy can be graded, whatever gain it
        # is multiplied by, while the measured tail-flick effect runs from
        # 1.25-fold to 3.4 over the same range.  The flatness was not a
        # calibration error; it was the wrong affinity constant.
        ec50 = kd * th["functional_affinity_shift"]
        act = np.where(ec50 > 0, cd / (cd + np.maximum(ec50, 1e-30)), 0.0)
        return float(np.mean(act * e))

    def _occ(self, y, ctx, key: str) -> float:
        """Mean drug occupancy for one group, for a target whose action is loss.

        An enzyme or a trafficking subunit has no response to read: what
        matters is how much of it a ligand is sitting on, which is the
        occupancy itself.
        """
        idx = self._idx.get(key) or []
        if not idx or self.receptor is None:
            return 0.0
        od = ctx.fast.get("occ")[0] if (ctx.fast and ctx.fast.get("occ")) else None
        if od is None:
            od = self.receptor.occupancies(y, ctx)[0]
        return float(np.mean(np.asarray(od)[idx]))

    # ---- dynamics -------------------------------------------------------
    def _drives(self, y, ctx, th) -> tuple[float, float, float, dict]:
        """The three algebraic drives, and the terms that made them."""
        s = max(float(y[self._sl][0]), 0.0)

        # ---- prostaglandin, and what a cyclooxygenase inhibitor removes ----
        # Resting prostaglandin contributes nothing: the gain term is written
        # as a *rise* above resting, so a naive animal's threshold does not
        # depend on cyclooxygenase and an inhibitor cannot move it.  That is
        # the measured behaviour, and it is what makes this a sensitisation
        # term rather than an analgesia term.
        cox_block = (th["cox2_spinal_share"] * self._occ(y, ctx, "cox2")
                     + (1.0 - th["cox2_spinal_share"])
                     * self._occ(y, ctx, "cox1"))
        pg = s * (1.0 - min(cox_block, 1.0))
        peripheral = 1.0 + th["prostaglandin_gain"] * pg

        # ---- wind-up, which needs a sensitised cord to exist at all --------
        nmda_block = self._occ(y, ctx, "nmda")
        windup = 1.0 + th["nmda_windup_gain"] * s * (1.0 - min(nmda_block, 1.0))

        # ---- segmental and descending inhibition ---------------------------
        # Each of these is an occupancy times an intrinsic efficacy, not a
        # transducer response -- see `_activation` for why the distinction
        # decides whether a dose-response can have the measured shape.  They
        # are non-negative by construction, and the clamp is there only for a
        # ligand annotated with a negative tau.
        mu_spinal = max(self._activation(y, ctx, "mu_spinal"), 0.0)
        mu_supra = max(self._activation(y, ctx, "mu_supra"), 0.0)
        segmental = (
            th["opioid_spinal_gain"] * mu_spinal
            + th["kappa_gain"] * max(self._activation(y, ctx, "kappa"), 0.0)
            + th["delta_gain"] * max(self._activation(y, ctx, "delta"), 0.0)
            + th["cb1_gain"] * max(self._activation(y, ctx, "cb1"), 0.0)
            + th["alpha2_gain"] * max(self._activation(y, ctx, "alpha2"), 0.0)
        )
        supraspinal = th["opioid_supraspinal_gain"] * mu_supra

        # Descending monoaminergic control, read from the spinal transmitter
        # pools rather than from a drug.  Both the noradrenaline and the
        # serotonin pool are declared with no region list, which in this model
        # means every site whose endogenous ligand they are -- the spinal cord
        # among them -- so this is the cord's own tone and not a forebrain
        # proxy.  It is gated by sensitisation, because a reuptake inhibitor
        # does little to a naive thermal threshold and a great deal to a
        # neuropathic one.
        mono = 0.0
        for pool in ("NE_forebrain", "5HT_forebrain"):
            val = float(ctx.read(f"transmitter.{pool}", 0.0))
            b = self._basal(pool)
            if b > 0 and val > 0:
                mono += max(val / b - 1.0, 0.0)
        descending = th["monoamine_descending_gain"] * min(s, 1.0) * mono

        # alpha-2-delta: a reduction in evoked transmission, present only
        # where the subunit has been upregulated
        a2d = th["a2d_gain"] * min(s, 1.0) * self._occ(y, ctx, "a2d")

        base = th["afferent_gain"] * peripheral * windup
        inhib_spinal = segmental + descending + a2d

        # The tail flick is a spinal reflex and sees the segmental inhibition
        # whole.  A hot-plate response is supraspinally integrated, so spinal
        # inhibition does not abolish it: the animal still has the information
        # and still organises a response.  Weighting the two arms rather than
        # adding them is what reproduces the measured ordering, which is that
        # morphine lengthens a tail flick *more* than a hot-plate latency --
        # 2.6-fold against 2.2 at 5 mg/kg.  Adding the supraspinal arm on top
        # of the spinal one gives the opposite ordering, and it is the kind of
        # error that a magnitude score alone would never localise.
        share = th["supraspinal_share_hot_plate"]
        inhib_hot = share * supraspinal + (1.0 - share) * inhib_spinal

        floor = th["residual_transmission"]
        tail = base * max(1.0 - inhib_spinal, floor)
        hot = base * max(1.0 - inhib_hot, floor)
        # A mechanical withdrawal threshold is a behaviour rather than a
        # reflex, so it sees the supraspinal arm as well as the spinal one.
        mech = base * max(1.0 - (inhib_spinal + supraspinal), floor)
        terms = {"sensitisation": s, "prostaglandin": pg,
                 "peripheral_gain": peripheral, "windup": windup,
                 "segmental_inhibition": segmental,
                 "supraspinal_inhibition": supraspinal,
                 "descending_monoamine": descending, "alpha2delta": a2d}
        return tail, hot, mech, terms

    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        s = float(y[self._sl][0])
        inflam = float(ctx.read("immune.inflammation", 0.0))
        target = self._target + th["immune_sensitisation_gain"] * inflam
        dy[self._sl] += (target - s) / th["sensitisation_tau_s"]

        tail, hot, mech, _ = self._drives(y, ctx, th)
        cur = y[self._sl_drive]
        tgt = np.array([tail, hot, mech])
        dy[self._sl_drive] += (tgt - cur) / th["drive_tau_s"]

    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        tail, hot, mech, terms = self._drives(state.y, ctx, th)
        if getattr(self, "_settle_drive", False):
            # Snap to the algebraic value once, rather than relaxing to it
            # from 1.0 over the first half-minute.  In a sensitised
            # preparation that relaxation is a sixfold transient at t = 0,
            # which a window statistic starting at twenty minutes would not
            # see but a formalin first phase would.
            state.y[self._sl_drive] = np.array([tail, hot, mech])
            self._settle_drive = False
        for k, v in terms.items():
            ctx.emit(f"noci.{k}", v)
        d = state.y[self._sl_drive]
        ctx.emit("noci.tail_flick_drive", float(d[0]))
        ctx.emit("noci.hot_plate_drive", float(d[1]))
        ctx.emit("noci.mechanical_drive", float(d[2]))
        # behaviour already consumes this as an aversive drive
        ctx.emit("sensory.nociception", float(np.clip(d[2] - 1.0, 0.0, 5.0)))

    @staticmethod
    def _basal(pool: str) -> float:
        from ..data.transmitters import pools as _pools
        for p in _pools():
            if p.name == pool:
                return p.basal_uM
        return 0.0

    # ---- readouts -------------------------------------------------------
    def table(self, state: OrganismState, ctx: Context) -> dict:
        y = state.y
        d = y[self._sl_drive]
        th = self.theta(ctx)
        _, _, _, terms = self._drives(y, ctx, th)
        out = {
            "preparation": self.preparation,
            "sensitisation": round(float(y[self._sl][0]), 4),
            "tail_flick_drive": round(float(d[0]), 5),
            "hot_plate_drive": round(float(d[1]), 5),
            "mechanical_drive": round(float(d[2]), 5),
        }
        out.update({k: round(float(v), 5) for k, v in terms.items()})
        return out
