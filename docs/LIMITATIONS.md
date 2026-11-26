# Limitations

Written as a register rather than a disclaimer: each entry says what is wrong,
what it breaks, and what would fix it. A reader deciding whether to act on an
output of this model should be able to find their question here.

## The weakest link, stated once

**Structure predicts binding far better than it predicts what binding does.**

The molecular engine's affinity model has a measurable error (compound-wise
cross-validation, reported by `rattus validate`). Its *efficacy* model has no
validation at all: it is a similarity-weighted vote over reference ligands with
annotated efficacy, and below a similarity floor it returns
`binding_only_unknown_efficacy` with a distribution wide enough to span
antagonist to partial agonist. For a genuinely novel chemotype at a novel
target, the sign of the predicted effect is not established by this model. One
functional assay — cAMP accumulation, BRET, beta-arrestin recruitment — removes
more uncertainty than any change to the biology downstream.

## Parameter provenance

`rattus describe` prints the audit. Roughly:

| class | meaning | what to do about it |
|---|---|---|
| `measured` | a direct experimental figure | nothing |
| `fitted` | regression against data in this repository | re-fit with your data |
| `derived` | computed from theory plus other parameters | check the theory holds |
| `allometric` | scaled from body size or another species | check the scaling |
| `nominal` | textbook order of magnitude | replace if the answer depends on it |
| `assumed` | chosen for closure | treat any answer that depends on it as a hypothesis |

The behavioural layer is almost entirely `assumed`. Its rate constants were set
so that an untreated animal lands in a plausible range for open-field activity.
**The direction of a drug effect on behaviour is a prediction of this model;
the magnitude is not.** `rattus ensemble` ranks which parameters the interval
on a given endpoint is actually made of, and that ranking is more informative
than the interval.

## Known quantitative failures

These were found by checking the model against values it was not fitted to, and
are left in rather than tuned away, because each one marks a mechanism that is
missing rather than a coefficient that is wrong.

- **Active efflux is recognised only as a structural liability, not as a
  transporter.** Brain exposure is predicted in two steps: a passive gradient
  from polar surface area and hydrogen-bond donors, divided by an apparent
  efflux ratio from a P-glycoprotein recognition score
  (`chem.pgp_efflux_score`, the published "rule of fours" thresholds, nothing
  in it fitted to the rat Kp,uu data). The single fitted number is the log
  efflux ratio at full liability, and cross-validation selects it over every
  passive-only model: Kp,uu leave-one-compound-out error falls from 0.265 to
  0.231 log units, and the register's old worst case, risperidone, moves from
  0.37 to 0.21 predicted against 0.18 observed, with its own measurement held
  out. What this is **not** is a transporter. There is no P-gp protein, no
  saturable kinetics, no competition between two substrates, no induction, no
  regional difference in transporter density, and no other efflux or uptake
  transporter (BCRP, OATP, OCT). Whether a given molecule is a substrate at
  all is a prediction from two descriptors, and a false positive takes several
  fold of brain exposure away from a compound that never had the liability.
  Loperamide, the clearest substrate in the set, is still over-predicted (0.32
  held out against 0.12 observed), and diazepam, which has no liability, came
  out worse than it did under the passive model. Supply `--kpuu` if you have
  it: a measurement replaces the whole step.
- **Transporter substrate status is a pharmacophore rule, not a translocation
  cycle.** Whether a molecule is carried *through* a monoamine transporter --
  and so reverses it and drives transmitter out of the terminal -- or merely
  occupies it is a distinction binding affinity cannot express, and it is worth
  roughly an order of magnitude in the predicted dopamine response. It used to
  be answered only from a per-compound annotation and its nearest chemical
  neighbours, which meant a molecule unlike anything annotated was silently
  declared a pure uptake blocker. It is now recognised from structure
  (`chem.monoamine_substrate_score`): a small, flexible beta-arylalkylamine
  with an unhindered primary or secondary amine on an acyclic carbon and no
  carboxylate. The criteria are the published substrate pharmacophore and none
  of them is fitted to this package's annotations, so those annotations are a
  test set: every annotated releaser scores above 0.7 and every annotated
  blocker below 0.04, and MDMA and phentermine -- substrates the annotations do
  not cover -- are recognised. What this is **not** is a transporter cycle.
  There is no inward translocation rate, no sodium or chloride coupling, no
  competition between the drug and the endogenous transmitter for the carrier,
  no trace-amine receptor contribution and no vesicular component, all of which
  are part of how a real releaser works. The score is used as releasing
  efficacy directly, which is conservative -- amphetamine scores 0.76 where its
  annotated efficacy is 1.0 -- and it fires only where the engine had no
  efficacy evidence at all, so it can add a mechanism the model was missing but
  cannot overrule one it has. Phenylephrine is recognised as a partial
  substrate, which is correct for the carrier and overstates how much of that
  drug's action is indirect.
- **The organism is pharmacologically inert to twenty of the corpus's
  eighty-two compounds, and now says so.** The affinity model refuses a target
  whose nearest annotated ligand falls below its similarity floor, reporting it
  as not assessable rather than predicting it. For twenty compounds *every*
  target is refused that way, so nothing binds, nothing downstream moves, and
  every pool, firing rate and behaviour stays exactly at baseline. The list is
  not marginal: MK-801 (23 corpus rows), DOI (21), MDMA (21), pentobarbital
  (10), THC (9), venlafaxine (8), modafinil (7), fenfluramine, tramadol,
  valproate, ibuprofen, paracetamol, indomethacin, gabapentin, pregabalin,
  WAY-100635, U-50488, dofetilide, harmaline, and lithium, which has no
  structure at all. Together they account for **138 of 1,159 corpus rows**.

  Declining to invent an affinity is the right behaviour and is not what is
  wrong here. What was wrong is that the resulting stillness was being
  *scored*, as though the model had predicted that MDMA does not raise
  accumbens dopamine and that MK-801 does nothing. A refusal upstream now
  travels downstream: a pharmacodynamic row for such a compound is out of
  scope with that reason. Pharmacokinetic rows still score, because a free
  fraction or a clearance follows from the structure whether or not it binds
  anything -- valproate's `pk.fu_plasma` remains a fair test, and a failing
  one.

  The work this names is adding targets, not loosening the gate: NMDA for
  MK-801 and ketamine's channel block, cannabinoid CB1 for THC, cyclooxygenase
  for the three anti-inflammatories, and measured affinities for the
  monoamine-releasing phenethylamines the gate currently cannot place.
- **The hand-entered Cmax rows cannot score the plasma model, and are no
  longer asked to.** `pk.cmax_plasma` rows are absolute concentrations in uM,
  and their binding basis -- total or unbound -- was never recorded. Taking each
  row's own dose and the compound's physiology-derived steady-state volume, the
  rows sit about sevenfold below the total concentration that implies and
  within a tenth of the unbound one, across fifteen chemically unrelated
  compounds. The free fraction in that arithmetic is fitted to the corpus's own
  measured `pk.fu_plasma` rows and cross-validated separately, so the
  comparison is not circular. They were being compared with total plasma
  concentration, which made the pk domain's magnitude error largely an artefact
  of the mismatch. Such a row is now refused with that reason rather than
  scored, which is a smaller claim and not a better one: see
  [VALIDATION.md](VALIDATION.md) for the before-and-after on identical
  simulations. Switching the reader to unbound instead would score better and
  would be fitting the meaning of the data to the model; the basis has to come
  from a source, which is what `rattus ingest` is for.
- **A releaser's regional scaling is now right, and its cortical magnitude is
  still threefold high.** Reverse transport is scaled by the terminal's resting
  turnover rather than by its carrier's maximal capacity, because the fold
  change the latter produces goes as `Km/basal` -- 20 in dorsal striatum and
  250 in cortex, so it predicted a cortical response twelve times the striatal
  one. The corpus measures them as comparable: at 2 mg/kg intraperitoneally,
  11.5-fold in dorsal striatum, 13.5-fold in accumbens, 8.8-fold in cortex and
  9.4-fold for cortical noradrenaline, across resting concentrations that
  differ twelvefold. Scaling by turnover reproduces that invariance
  analytically -- the fold change becomes `1 + gain x occupancy`, with no
  regional term at all -- and the gain is anchored on in vitro superfusion,
  where amphetamine evokes of order ten to forty times basal dopamine efflux
  from striatal preparations. No in vivo dialysis row was used to choose it.

  Peak fold change at 2 mg/kg, before and after, against the corpus:

  | pool | carrier-scaled | turnover-scaled | measured |
  |---|---|---|---|
  | dopamine, dorsal striatum | 8.1x | 12.9x | 11.5x |
  | dopamine, accumbens | 9.4x | 12.4x | 13.5x |
  | dopamine, cortex | 163.8x | 26.1x | 8.8x |
  | noradrenaline, cortex | 81.7x | 31.2x | 9.4x |

  The striatal and accumbens responses are now within a tenth. Cortex remains
  three times high and cortical noradrenaline three and a third, which is a
  real residual rather than a rounding: the model still gives the cortex a
  larger fold change than the striatum where the measurement gives it a
  smaller one, because amphetamine binds the noradrenaline transporter that
  clears cortical dopamine about threefold more tightly than it binds the
  dopamine transporter, and nothing offsets that. What is still missing is the
  cytosolic store itself -- reverse transport drawing on a finite pool that
  depletes, which would cap a sparse terminal field sooner than a dense one.
  The gain is not the thing to adjust.
- **Intrinsic clearance has no structural dependence, so the exposure scale
  does not discriminate between compounds.** Four exact rat clearance
  measurements plus five censored lower bounds cannot support a
  structure-clearance model. Every candidate carrying a structural term --
  lipophilicity, or lipophilicity and polar surface area -- generalised worse
  than an intercept alone, so model selection kept the intercept on the rule
  this package applies everywhere else: leave-one-compound-out error 1.02 log
  units against a prior of 1.31, with training error 0.91. The gap between
  training and held-out error is the whole story; the structural terms fit the
  four exact points better and predict a fifth compound worse. The consequence
  is that every compound gets
  the same intrinsic clearance, 165 mL/min for a 250 g rat, and comes out close
  to flow-limited; what then distinguishes two drugs' exposure is the free
  fraction, tissue partitioning and the renal route, not metabolism. Small
  bases cleared more slowly than that constant are over-cleared, which is why
  amphetamine reaches only 7% dopamine transporter occupancy at a dose that
  behaviourally is well past threshold, and why its striatal dopamine rise is
  smaller than cocaine's when it should be larger. This is the single largest
  lever on every exposure-dependent prediction in the package. It is a data
  limitation and not a coefficient to adjust: it needs measured rat
  clearances, which `--clint` accepts per compound.
- **pKa prediction is rule-based, and is corrected rather than uncorrected.**
  Base pKa used to be a class constant, so every aliphatic amine in a drug was
  predicted at the pKa of ethylamine: a **one-sided +1.9 log unit bias** over
  an 18-drug reference set, every single compound over-predicted. That pushes
  the neutral fraction at pH 7.4 the same way for all of them, and it
  propagates into logD, free fraction, every partition coefficient and the
  ionisation penalty on brain entry. Substituent increments with the classical
  distance falloff (`chem._INDUCTIVE_ALPHA`, anchored on simple amines whose
  pKa is textbook rather than on the drug set) bring that to a mean absolute
  error of 0.81 units and a bias of +0.22. What remains is that
  **cross-conjugated systems are still badly wrong**: caffeine's basic
  nitrogen is an imidazole conjugated to two amide carbonyls and comes out at
  4.8 against 0.6 observed, a 4.2 unit error, the worst in the set by a factor
  of two, and the xanthine class with it. Nothing downstream corrects it. The
  +0.22 residual bias is deliberately not subtracted off either, because an
  offset fitted to the evaluation set would make the reported error
  meaningless.
- **Hepatic intrinsic clearance is a lipophilicity prior with a three-fold
  spread.** It sets the whole exposure scale, so it is usually the single most
  valuable measurement. Supply `--clint`.
- **The clearance relationship rests on nine measurements, five of them only
  bounds.** Hepatic intrinsic clearance sets the whole exposure scale and is
  supported by less data than anything else in the model: nine measured rat
  clearances. Five of those (clozapine, cocaine, haloperidol, ketamine,
  morphine) are at or above hepatic blood flow, where the well-stirred
  inversion is singular and no finite intrinsic clearance can be read off.
  They are **censored, not dropped**: hepatic extraction is monotone in
  intrinsic clearance, so a clearance at the flow limit says the intrinsic
  clearance is at least the value producing that extraction, and the fit uses
  that as a one-sided bound. Dropping them, which this fit used to do, is a
  selection effect with a direction — the censored compounds are the
  fast-cleared ones, so what remained was a slow-chemistry sample. Scored
  leave-one-compound-out against all nine measured clearances, converted back
  through the well-stirred liver:

  | fitting rule | RMSE (log10 CL) | bias |
  |---|---|---|
  | drop the flow-limited rows | 0.63 | **−0.45**, a 2.8-fold systematic under-prediction |
  | censor them | **0.34** | −0.08 |

  What has *not* changed: there are still nine observations, model selection
  still rejects lipophilicity and polar surface area as predictors at that
  sample size, so **every compound without a measured CLint gets the same
  intrinsic clearance per mg of microsomal protein**. The relationship carries
  no structural dependence at all, and a 2-fold residual error on the
  exposure scale is the floor under every concentration in the model. On the
  four compounds the old rule selected for itself, the censored fit is
  slightly *worse* (0.28 against 0.23) — that comparison is the biased one,
  and it is quoted here so the trade is visible rather than hidden. A
  per-compound `--clint` overrides the whole thing and should be preferred
  whenever one exists.
- **Calibrated logP carries 0.77 log units of leave-one-out error** over 55
  experimental values, and the atom-typing is a reduced form of the published
  scheme rather than the scheme itself.
- **Affinity models have near-zero R² on most target panels.** With seven to
  twenty-one diverse ligands per target, the Gaussian process predicts little
  better than its inactivity prior away from known chemistry. That is what the
  data supports; the applicability-domain gate exists so that the model
  declines rather than extrapolates.

## Structural omissions

Things that are absent, and what that makes impossible:

- **No glutamate, GABA, endocannabinoid, opioid-peptide or orexin
  concentration pools.** Their receptors are modelled, so an exogenous ligand
  works, but the *endogenous* tone at those receptors is static. Withdrawal
  phenomena that depend on endogenous peptide depletion are not reachable.
- **No transporter proteins.** The efflux term above is a structural
  liability score, not a protein with a density, a Km and a Vmax. Nothing in
  the model can express transporter saturation at high dose, a drug-drug
  interaction at P-gp, a knockout or inhibitor experiment, or a regional
  difference in barrier transport.
- **No cytochrome P450 isoform model.** Metabolism is one lumped intrinsic
  clearance, so no drug-drug interaction through enzyme inhibition or
  induction, and no polymorphism.
- **One lumped metabolite compartment, assumed inactive** unless its activity
  is supplied. An active metabolite that drives the effect will be missed.
- **No spatial structure within a region.** Receptor populations are
  well-mixed per site, so no concentration gradients, no partial lesions, no
  spread of activity across a cortical surface.
- **No individual spiking neurons.** The circuit is a firing-rate network, so
  spike timing, bursts, oscillations, phase relationships and synchrony are not
  represented at all. Any question phrased in those terms is outside the model.
- **No immune cell trafficking, no blood-brain barrier breakdown, no fever
  behavioural thermoregulation.** The inflammatory module is a mediator model.
- **No development, no ageing, no disease models.** Age enters only as a
  parameter on body weight and clearance.
- **Sex is recorded but barely used.** There is no oestrous cycle, no
  sex-specific receptor density, and no sex difference in clearance. A
  prediction for a female rat is currently a prediction for a male rat with a
  different body weight.

## Reductions, and when they stop being valid

Each of these is exact under a stated condition. Outside it, the model is
wrong in a way that will not announce itself.

| reduction | valid when | invalid for |
|---|---|---|
| quasi-steady-state receptor occupancy (koff > 2/s) | ligand concentration changes slowly relative to its own dissociation | sub-second intracerebral infusion |
| quasi-static circuit and transmitter pools (default) | exposure changes slowly relative to ~100 ms circuit settling | firing transients, bursts, the first second after an intravenous bolus. Use `neural_mode="dynamic"` |
| algebraic receptor populations with static tone | the population has no drug interaction and a static endogenous agonist | nothing: the reduction is exact, and the partition is recomputed when a drug is introduced |
| reduced stride model | the limb is operating inside the calibrated amplitude range | gait questions. Use `rattus gait`, which integrates the limb |
| one lumped metabolite | metabolites are inactive | active metabolites |

## The reference data

Every affinity, efficacy and receptor density in `rattus/data/` is tagged
`Evidence.NOMINAL`: a literature-consensus order-of-magnitude figure with an
assumed 0.5 log unit spread, entered to give the engines a calibration prior
across a wide target space. **It is not a curated primary-source dataset.**
Replace it with `--affinity-csv`; user rows are retagged `Evidence.MEASURED`
and that propagates into the confidence the report assigns each step.

Target coverage is uneven and visible: `panel_coverage()` reports how many
ligands each of the 52 targets has, and a target with fewer than three gets no
model at all rather than a bad one.

## What has not been validated

No application of this model has been compared against a living-animal outcome
by this release. The replacement register in `rattus validate` has no row above
`partial_evidence`, and running the simulation cannot move one. In particular:

- no plasma or brain concentration time course has been compared to data,
- no firing rate, voltammetry trace or microdialysis series has been compared
  to data,
- no behavioural effect size has been compared to data,
- the internal benchmark scores *direction* against literature-consensus
  directions, which is a consistency check on the model's own wiring, not
  external validation.

A direction-accuracy score on that benchmark is evidence that the mechanism
chain is wired coherently. It is not evidence that the organism is right.

## Cost, and what that constrains

One integrated-resolution simulation allocates on the order of a gigabyte in
transient arrays, and CPython does not return freed arena memory to the
operating system. Every sweep — `rattus twin`, `rattus ensemble` — therefore
runs each simulation in its own process through `core.parallel.run_tasks`, so
resident memory is one run's worth per worker rather than the sum of every
run's worst fragmentation. Run in a single process, a long pass ratchets
upwards until the kernel kills it, and a killed sweep is indistinguishable, in
the output, from a model that cannot finish.

That runner is deliberately not a process pool. A pool can **deadlock** when a
child is killed abruptly — the out-of-memory killer, a crash inside a native
library — because the child can die holding the lock on the queue the parent
is reading; the parent then waits forever and so does its shutdown. This
happened here, and a per-simulation wall budget cannot catch it, because that
budget is enforced inside the worker that died. `run_tasks` gives every task
one of exactly three outcomes — a result, an error, or a deadline the *parent*
enforces — so a sweep always finishes and always says what happened. If you
add a new multi-run path, use it rather than a loop or a pool.

The untreated animal is run once per resolution-and-duration and handed to
each treated run, because a process per simulation cannot share an in-process
cache and recomputing an identical trajectory per dose would double the cost
of a sweep.

## How to use the output responsibly

1. Read the limiting-steps section of the report before the numbers.
2. Run `rattus ensemble` rather than a single simulation, and quote the
   interval and the direction consistency.
3. Check the applicability-domain report for the targets the model declined to
   assess; a missing interaction is not a predicted absence of one.
4. Take `rattus ensemble --endpoint <x>` and measure the top one or two
   parameters before trusting the magnitude of anything.
5. Treat a behavioural magnitude as a hypothesis and a behavioural direction as
   a prediction.
