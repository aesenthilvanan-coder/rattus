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

- **Active efflux is not structurally recognised.** Brain exposure is predicted
  from polar surface area, hydrogen-bond donors, lipophilicity and ionisation.
  Established P-glycoprotein substrates come out several-fold too high;
  risperidone's unbound brain-to-plasma ratio is predicted near 0.5 against an
  observed value nearer 0.1. Supply `--kpuu` if you have it.
- **pKa prediction is rule-based.** Conjugated and cross-conjugated systems are
  mis-assigned; clozapine's strongest base comes out about two log units high,
  which propagates into its distribution coefficient and from there into every
  partition coefficient. Nothing downstream corrects it.
- **Hepatic intrinsic clearance is a lipophilicity prior with a three-fold
  spread.** It sets the whole exposure scale, so it is usually the single most
  valuable measurement. Supply `--clint`.
- **The fitted clearance relationship rests on five compounds.** `rattus
  calibrate` improves all four disposition relationships out of sample, but the
  clearance fit is the thinnest of them: nine measured rat clearance values,
  four of which are flow-limited (cocaine, haloperidol, ketamine and morphine
  all have blood clearance at or above hepatic blood flow, which makes the
  well-stirred inversion singular) and are therefore dropped. Model selection
  collapses the remaining five to an intercept alone — lipophilicity and polar
  surface area do not earn their place at that sample size — and that intercept
  is about 1.1 log units above the textbook prior. So the fitted model shifts
  the global exposure scale by roughly an order of magnitude on the strength of
  five observations, and it carries no structural dependence at all: every
  compound gets the same intrinsic clearance per unit lipophilicity-free
  baseline. A per-compound `--clint` overrides it and should be preferred
  whenever one exists. The flow-limited exclusion is also a selection effect
  worth naming: the four dropped compounds are the fast-cleared ones, so the
  five that remain are not a random sample of chemistry.
- **Calibrated logP carries 0.81 log units of leave-one-out error** over 55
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
