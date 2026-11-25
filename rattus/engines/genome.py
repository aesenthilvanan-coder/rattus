"""R01 - Genome engine: regulation, transcription, and slow adaptation.

The genome is not a static sequence here.  Intracellular signalling drives
transcription factors, transcription factors drive transcript levels,
transcript levels change protein abundance, and changed protein abundance
feeds back into the receptor pool the pharmacology acts on.  That feedback is
what makes repeated exposure different from a single exposure: receptor
up-regulation under sustained blockade, down-regulation under sustained
agonism, and the immediate-early gene response that behavioural pharmacology
uses as a marker of regional engagement.

Immediate-early genes (Fos, Arc) respond within minutes and decay within
hours.  Receptor genes respond over many hours, which is why tolerance and
sensitisation need a multi-day simulation to appear rather than being asserted.

Genotype enters as a per-allele multiplier on basal expression and on the
regulatory gain of each gene, so a variant line is a parameter change rather
than a different model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.engine import BaseEngine, Context
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout


@dataclass
class Gene:
    """One transcript with its regulatory wiring."""

    name: str
    #: cell populations in which it is modelled
    populations: tuple[str, ...]
    #: sensitivity to PKA/CREB signalling (positive = induced by cAMP)
    pka_gain: float = 0.0
    #: sensitivity to the slow calcium pool
    ca_gain: float = 0.0
    #: transcript degradation rate, 1/s
    decay: float = 1.0 / 1800.0
    #: receptor population whose density this transcript sets, if any
    sets_receptor: str | None = None
    note: str = ""


def default_genes() -> list[Gene]:
    """The modelled transcriptional response.

    Three timescales, which is the point of including transcription at all:
    immediate-early genes answer within minutes and are the standard marker of
    which region an intervention engaged; neuropeptide and plasticity genes
    answer over hours; receptor and synthetic-enzyme genes answer over a day
    and are the route by which repeated exposure stops resembling a single
    exposure.
    """
    msn = ("D1_MSN_dorsal", "D2_MSN_dorsal")
    msn_acc = ("D1_MSN_accumbens", "D2_MSN_accumbens")
    ctx = ("pyramidal_pfc", "pyramidal_motor", "pyramidal_cingulate")
    hip = ("pyramidal_ca1", "granule_cell")
    return [
        # ---- immediate-early: minutes ---------------------------------
        Gene("Fos", msn + msn_acc + ctx + ("bla_pyramidal",),
             pka_gain=3.2, ca_gain=1.8, decay=1.0 / 1500.0,
             note="the standard marker of regional engagement; induced in "
                  "indirect-pathway neurons by D2 blockade and in cortex by "
                  "5-HT2A activation"),
        Gene("Arc", msn + ctx + hip, pka_gain=2.4, ca_gain=2.4,
             decay=1.0 / 1800.0),
        Gene("Egr1", msn + ctx, pka_gain=2.6, ca_gain=1.5, decay=1.0 / 1500.0),
        Gene("Junb", msn + ctx, pka_gain=2.0, ca_gain=1.4, decay=1.0 / 1800.0),
        Gene("Npas4", ctx + hip, ca_gain=3.4, pka_gain=0.4,
             decay=1.0 / 1500.0,
             note="activity-dependent and calcium-selective, so it separates "
                  "depolarisation from cyclase signalling"),
        Gene("Homer1a", msn + ctx, pka_gain=1.8, ca_gain=1.6,
             decay=1.0 / 2400.0),
        # ---- neuropeptides and plasticity: hours -----------------------
        Gene("Penk", ("D2_MSN_dorsal", "D2_MSN_accumbens"), pka_gain=1.5,
             decay=1.0 / 21600.0, note="proenkephalin, indirect pathway"),
        Gene("Tac1", ("D1_MSN_dorsal", "D1_MSN_accumbens"), pka_gain=1.4,
             decay=1.0 / 21600.0, note="substance P, direct pathway"),
        Gene("Pdyn", ("D1_MSN_dorsal", "D1_MSN_accumbens"), pka_gain=1.7,
             decay=1.0 / 21600.0,
             note="prodynorphin; its induction by sustained D1 drive is the "
                  "model's negative-feedback brake on reward"),
        Gene("Bdnf", msn + ctx + hip, pka_gain=1.1, ca_gain=1.6,
             decay=1.0 / 14400.0),
        Gene("Ntrk2", ctx + hip, pka_gain=0.6, ca_gain=0.8,
             decay=1.0 / 28800.0),
        Gene("Crh", ("pvn_neuron", "cea_neuron", "bnst_neuron"),
             pka_gain=1.3, ca_gain=1.1, decay=1.0 / 10800.0,
             note="the stress-axis transcript; the endocrine engine reads its "
                  "consequence as corticotropin-releasing hormone"),
        Gene("Nr3c1", ("pvn_neuron", "pyramidal_ca1"), pka_gain=-0.5,
             decay=1.0 / 86400.0,
             note="glucocorticoid receptor; its down-regulation under "
                  "sustained signalling weakens stress-axis feedback"),
        Gene("Hcrt", ("orexin_neuron",), pka_gain=0.8, decay=1.0 / 43200.0),
        Gene("Pomc", ("arc_neuron",), pka_gain=1.0, decay=1.0 / 21600.0),
        Gene("Agrp", ("arc_neuron",), pka_gain=-0.8, decay=1.0 / 21600.0,
             note="orexigenic, and reciprocally regulated to Pomc"),
        Gene("Oxt", ("pvn_neuron",), pka_gain=0.7, ca_gain=0.6,
             decay=1.0 / 43200.0),
        # ---- receptors and synthetic enzymes: a day ---------------------
        Gene("Drd2", ("D2_MSN_dorsal",), pka_gain=0.55, decay=1.0 / 86400.0,
             sets_receptor="D2@dorsal_striatum",
             note="sustained loss of D2 signalling raises cyclase activity, "
                  "which raises Drd2 transcription and eventually receptor "
                  "number; this is the model's route to tolerance"),
        Gene("Drd1", ("D1_MSN_dorsal",), pka_gain=-0.35, decay=1.0 / 86400.0,
             sets_receptor="D1@dorsal_striatum",
             note="sustained D1 agonism lowers Drd1 transcription"),
        Gene("Htr2a", ("pyramidal_pfc",), pka_gain=-0.3, ca_gain=-0.5,
             decay=1.0 / 86400.0, sets_receptor="5HT2A@prefrontal_cortex",
             note="sustained 5-HT2A activation down-regulates the receptor, "
                  "which is the standard explanation for the tolerance that "
                  "develops to its behavioural effects"),
        Gene("Adora2a", ("D2_MSN_dorsal",), pka_gain=-0.3,
             decay=1.0 / 86400.0, sets_receptor="A2A@dorsal_striatum"),
        Gene("Grin2b", ctx + hip, ca_gain=-0.6, decay=1.0 / 86400.0),
        Gene("Gabra1", ctx, pka_gain=-0.4, decay=1.0 / 86400.0,
             sets_receptor="GABAA_BZ@prefrontal_cortex",
             note="down-regulation under sustained positive modulation; the "
                  "transcriptional side of benzodiazepine tolerance"),
        Gene("Th", ("DA_neuron_SNc", "DA_neuron_VTA"), pka_gain=0.9,
             decay=1.0 / 43200.0,
             note="tyrosine hydroxylase; sets dopamine synthesis capacity"),
        Gene("Slc6a3", ("DA_neuron_SNc",), pka_gain=-0.4,
             decay=1.0 / 86400.0, sets_receptor="DAT@dorsal_striatum",
             note="the dopamine transporter itself is transcriptionally "
                  "regulated, so prolonged blockade changes transporter number"),
        Gene("Slc6a4", ("serotonergic_raphe",), pka_gain=-0.35,
             decay=1.0 / 86400.0, sets_receptor="SERT@raphe"),
        Gene("Tph2", ("serotonergic_raphe",), pka_gain=0.7,
             decay=1.0 / 43200.0),
        Gene("Dbh", ("noradrenergic_lc",), pka_gain=0.7,
             decay=1.0 / 43200.0),
        Gene("Hdc", ("histaminergic_tmn",), pka_gain=0.6,
             decay=1.0 / 43200.0),
        Gene("Comt", ("pyramidal_pfc",), pka_gain=0.3, decay=1.0 / 86400.0),
        Gene("Maoa", ("serotonergic_raphe", "noradrenergic_lc"),
             pka_gain=0.3, decay=1.0 / 86400.0),
        Gene("Ppargc1a", ("skeletal_muscle_fiber", "cardiomyocyte"),
             pka_gain=1.2, decay=1.0 / 43200.0,
             note="the metabolic adaptation transcript; responds to sustained "
                  "beta-adrenergic signalling"),
    ]


class GenomeEngine(BaseEngine):
    name = "genome"
    order = 45
    tick_hz = 0.2

    def __init__(self, genes: list[Gene] | None = None, cellular=None,
                 receptor=None, genotype: dict[str, float] | None = None,
                 receptor_feedback: bool = True):
        self.genes = genes or default_genes()
        self.cellular = cellular
        self.receptor = receptor
        self.genotype = dict(genotype or {})
        self.receptor_feedback = receptor_feedback
        self.entries: list[tuple[str, str]] = [
            (g.name, p) for g in self.genes for p in g.populations
        ]
        self.labels = [f"{g}:{p}" for g, p in self.entries]
        self.params = ParamSet(
            "genome.v1",
            {
                "transcription_base": Param(
                    1.0, "normalised", Evidence.ASSUMED,
                    "basal transcript level, normalised per gene", cv=0.25,
                    lower=0.01, upper=10.0),
                "regulatory_slope": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "global scale on every gene's regulatory gain", cv=0.5,
                    lower=0.0, upper=5.0),
                "protein_lag": Param(
                    3.0 * 3600.0, "s", Evidence.NOMINAL,
                    "lag from transcript change to receptor protein change",
                    cv=0.5, lower=600.0, upper=7 * 86400.0),
                "density_feedback_max": Param(
                    0.45, "fraction", Evidence.ASSUMED,
                    "largest fractional change in receptor number achievable by "
                    "transcriptional adaptation", cv=0.4, lower=0.0, upper=2.0),
            },
        )

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("gene.transcript", self.labels, units="normalised", scale=1.0,
                   lower=0.0, upper=50.0)
        layout.add("gene.protein", self.labels, units="normalised", scale=1.0,
                   lower=0.0, upper=50.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_tx = layout.block("gene.transcript").slice
        self._sl_pr = layout.block("gene.protein").slice
        self._pop_idx = np.zeros(len(self.entries), dtype=int)
        self._pka_gain = np.zeros(len(self.entries))
        self._ca_gain = np.zeros(len(self.entries))
        self._decay = np.zeros(len(self.entries))
        gmap = {g.name: g for g in self.genes}
        for i, (gname, pop) in enumerate(self.entries):
            g = gmap[gname]
            mult = self.genotype.get(gname, 1.0)
            self._pop_idx[i] = (self.cellular.index[pop]
                                if self.cellular and pop in self.cellular.index else 0)
            self._pka_gain[i] = g.pka_gain * mult
            self._ca_gain[i] = g.ca_gain * mult
            self._decay[i] = g.decay
        # map each receptor-setting gene onto its receptor site
        self._rec_links: list[tuple[int, int]] = []
        if self.receptor is not None and self.receptor_feedback:
            for i, (gname, _) in enumerate(self.entries):
                site = gmap[gname].sets_receptor
                if site and site in self.receptor.index:
                    self._rec_links.append((i, self.receptor.index[site]))
        if self.cellular is not None:
            self._sl_camp = None  # resolved lazily through the cellular engine

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        th = self.theta(ctx)
        base = th["transcription_base"]
        state.set("gene.transcript", base)
        state.set("gene.protein", base)
        self._base = base
        self.explain(
            ctx,
            f"{len(self.genes)} genes modelled across "
            f"{len(set(p for _, p in self.entries))} populations, with "
            "transcriptional feedback onto receptor number",
            quantities={"genes": [g.name for g in self.genes],
                        "receptor_feedback_links": len(self._rec_links)},
            evidence=Evidence.ASSUMED,
            confidence=Confidence.LOW,
        )

    # ---- dynamics -------------------------------------------------------
    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        tx = y[self._sl_tx]
        pr = y[self._sl_pr]
        if self.cellular is None:
            return
        pka = self.cellular._pka(self.cellular.camp(y, ctx),
                                 self.cellular.theta(ctx))
        ca = y[self.cellular._sl_ca]
        pka_base = self.cellular._pka_base
        d_pka = pka[self._pop_idx] - np.asarray(pka_base)[self._pop_idx]
        d_ca = ca[self._pop_idx] - 1.0

        slope = th["regulatory_slope"]
        drive = self._base * np.exp(
            slope * (self._pka_gain * d_pka + self._ca_gain * d_ca))
        dy[self._sl_tx] += self._decay * (drive - tx)
        dy[self._sl_pr] += (tx - pr) / th["protein_lag"]



    def tick(self, t, dt, state, ctx) -> None:
        tx = state.y[self._sl_tx]
        ctx.emit("gene.transcript_vector", tx)
        if not self._rec_links or self.receptor is None:
            return
        # Protein level sets receptor *number*; the receptor engine keeps the
        # desensitised fraction separately, so the two never contend for one
        # variable.  This is the route by which sustained blockade raises
        # receptor number over days.
        cap = self.theta(ctx)["density_feedback_max"]
        pr = state.y[self._sl_pr]
        for gi, ri in self._rec_links:
            self.receptor.density_scale[ri] = 1.0 + float(
                np.clip(pr[gi] / self._base - 1.0, -cap, cap))

    def table(self, state: OrganismState) -> list[dict]:
        tx = state.y[self._sl_tx]
        pr = state.y[self._sl_pr]
        rows = []
        for i, (g, p) in enumerate(self.entries):
            rows.append({
                "gene": g, "population": p,
                "transcript_fold_baseline": round(float(tx[i] / self._base), 4),
                "protein_fold_baseline": round(float(pr[i] / self._base), 4),
            })
        rows.sort(key=lambda r: -abs(r["transcript_fold_baseline"] - 1.0))
        return rows
