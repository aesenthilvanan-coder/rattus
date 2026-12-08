# RATTUS

**A mechanistic, multiscale, intervention-responsive computational reconstruction of *Rattus norvegicus*.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Dependencies](https://img.shields.io/badge/dependencies-NumPy%20%2B%20SciPy-013243?style=flat-square)](https://numpy.org)
[![Tests](https://img.shields.io/badge/tests-159%20invariants%20%26%20scorecards-22C55E?style=flat-square)](tests/)
[![Parameters](https://img.shields.io/badge/parameters-207%20provenance--tagged%2C%203%20fitted-8B5CF6?style=flat-square)](docs/LIMITATIONS.md)
[![Corpus](https://img.shields.io/badge/in%20vivo%20corpus-1%2C201%20observations-F59E0B?style=flat-square)](rattus/data/literature/)
[![Status](https://img.shields.io/badge/status-not%20validated%20for%20replacement-9b2f16?style=flat-square)](docs/VALIDATION.md)
[![License](https://img.shields.io/badge/License-MIT-6EE7B7?style=flat-square)](LICENSE)

A compound enters this organism the way a real one would. It is parsed from a SMILES string, given a partition coefficient and ionisation centres by rule, distributed by mass-conserving physiological pharmacokinetics, bound to receptors in competition with the endogenous agonist, transduced into second messengers, propagated through a firing-rate circuit and its transmitter pools, and emitted as a change in an ethogram — because every one of those steps is a mechanism that was built and can be inspected, not a learned mapping from dose to outcome.

**The objective is a computationally functional replacement for live rat experimentation.** That is an evidentiary claim, not a software milestone, and this repository is explicit that it has not been earned: no application has been validated against living-animal outcomes, and no code path lets a simulation claim otherwise. What the project does is make the organism mechanistically honest enough to be worth submitting to that test.

---

## Contents

- [The one architectural commitment](#the-one-architectural-commitment)
- [Where the project stands](#where-the-project-stands)
- [Install and run](#install-and-run)
- [What is implemented](#what-is-implemented)
- [Scale, counted from the code](#scale-counted-from-the-code)
- [Measured performance](#measured-performance)
- [Four drug classes, four distinct signatures](#four-drug-classes-four-distinct-signatures)
- [How correctness is enforced](#how-correctness-is-enforced)
- [What this model is not good at](#what-this-model-is-not-good-at)
- [How the stiffness was handled](#how-the-stiffness-was-handled)
- [Scoring against measured literature](#scoring-against-measured-literature)
- [Fitting disposition, and what may never be fitted](#fitting-disposition-and-what-may-never-be-fitted)
- [Using your own data](#using-your-own-data)
- [Roadmap to replacement](#roadmap-to-replacement)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Citing](#citing)

---

## The one architectural commitment

A conventional model learns `drug → outcome`. This one computes:

```
structure → physicochemistry → target recognition → binding kinetics
          → receptor occupancy (in competition with endogenous agonist)
          → transduction (occupancy × efficacy → saturating response)
          → second messengers → phosphoproteins → intrinsic excitability
          → circuit firing rates → transmitter release and uptake
          → motor command → pattern generator → limb mechanics → speed
          → behavioural state process → movement in a world → sensory input
          → back into the circuit
```

**Nothing downstream of the molecular engine is given the compound's identity.** The behaviour engine cannot see which drug was administered; it sees striatal pathway balance, dopamine tone, cortical Gq drive, co-contraction, fatigue and energy. This is enforced structurally and by a test that parses the engine's abstract syntax tree (`test_behaviour_engine_cannot_see_the_compound`), because it is the only thing that makes a prediction for a never-tested molecule a consequence of simulated biology rather than a lookup.

Why a mechanism rather than a predictor: a model trained on the published rat literature learns the conditional distribution of reported outcomes given reported interventions, and interpolates within it extremely well. A genuinely novel compound is by construction off that manifold, and a learned model answers anyway, with a confident number and nothing in its internals to distinguish "this follows from what I know" from "this is an extrapolation I cannot support." A reconstruction must route the intervention through named physical steps, and each step either has a basis or declines. The prediction and its own competence assessment come from the same computation. [`docs/VISION.md`](docs/VISION.md) argues this in full.

---

## Where the project stands

The epistemics are kept in three tiers, and every parameter carries a provenance tag so the tiers are a property of the artefact rather than of the prose about it.

| Tier | What it covers | State |
|---|---|---|
| **1 — established** | Physical law, measured anatomy and physiology, measured molecular facts | **Imported with citations.** 48 measured parameters; the model's job is to be consistent with them |
| **2 — inferred, and therefore scoreable** | logP, pKa, fraction unbound, brain partitioning, clearance, affinity for an uncharacterised molecule | **Built and cross-validated.** Reported as leave-one-compound-out error, never as training fit |
| **3 — not yet reconstructed** | Receptor functional efficacy, transporter proteins, P450 isoforms, spiking dynamics, development, ageing, sex | **Named and shrinking.** The register of wholly unrepresented domains is empty for the first time |

### What is done

- **All fifteen engines are built and coupled**, fourteen of them assembled at integrated resolution, as one state vector integrated by one stiff solver — not a federation of simulators passing messages.
- **The causal chain is complete end to end.** A SMILES string with no prior behavioural observation produces an ethogram, and the result reads backwards to the molecular step that caused it.
- **Tier 3 is empty of whole domains.** Nociception was the last one, and it left that tier when a dorsal horn with wind-up, segmental opioid inhibition and descending modulation was built — not when the wording was softened.
- **The exposure chain is audited permanently**, after an elevenfold occupancy error was traced, blamed on tissue distribution, and then **refuted by its own first real measurement**: three `pk.cmax` rows were human values entered as rat ones, and the model had been right. That refutation is written up at length because the wrong conclusion had looked well evidenced.
- **1,201 in vivo observations** across eleven domains, each with dose, route, region, reporting basis, time window and citation, scored by readers that cannot see which compound was given.
- **Reproducibility is bit-exact between processes**, which it was not: the circular fingerprint was built with Python's per-process-salted `hash`, so every predicted affinity drifted from run to run. A test now spawns subprocesses under three hash seeds, because an in-process assertion passes against the broken code.

### What is not done

- **Receptor efficacy has no structural rule yet.** The message-address hypothesis was built, scored at 78.6% compound-wise against a 73.8% majority-class baseline, and recorded as **not working yet**. Eighteen distinct annotated agonists cannot support a classifier whatever features are chosen, so this is blocked on measurements rather than on work.
- **A mixing compartment for the first minute after an intravenous bolus.** Cocaine's 30-second arterial plasma concentration comes out 11× high because the dose has not yet left the central pool; four corpus rows are already in place to score whoever adds it.
- **Amphetamine's cortical-to-striatal dopamine ratio is 1.3 against a measured 0.77.** The error has come down from 2.0 but has not changed sign, and it is documented rather than corrected by moving the releaser gain, which would be tuning a parameter against the endpoint it is scored on.
- **No transporter proteins, no P450 isoforms, no spiking neurons, no oestrous cycle.** Each omission is listed in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) with the class of question it makes unanswerable.
- **No prospective external validation.** Every row of the replacement register sits at `not_established` or `partial_evidence`, which is the ceiling reachable from internal evidence.

### How close is it

Honest answer, in the project's own terms: **the reconstruction is substantially complete and the validation is not started.** The mechanism exists for every layer from structure to behaviour, the held-out errors on tier 2 are measured and falling, and the remaining gaps are named rather than latent. What stands between this and the stated objective is not more engines; it is prospective, blinded, externally replicated comparison against experiments whose results were not available when the prediction was locked, and a formal qualification route such as FDA ISTAND. The locked-prediction machinery with tamper detection exists so that such a claim can be made in a form that cannot be revised after the fact.

---

## Install and run

Requires Python 3.11+, NumPy and SciPy. No other dependencies, no network access, no chemistry toolkit.

```bash
pip install -e .

python -m rattus describe                       # architecture + parameter audit
python -m rattus compound "CC(N)Cc1ccccc1" --name amphetamine
python -m rattus run --name haloperidol --dose 0.5 --hours 2 \
    --smiles "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"
python -m rattus ensemble --name haloperidol --dose 0.5 -n 24 --smiles "..."
python -m rattus validate --locked runs/locked.json
python -m rattus coupling
python -m rattus corpus                         # what the in vivo corpus holds
python -m rattus twin --domains pk,dialysis -v  # score the organism against it
python -m rattus calibrate --dry-run            # fit disposition to measured PK
python -m rattus ingest --template runs/        # blank input templates
```

```bash
python scripts/run_suite.py                     # full suite, bounded memory
python -m pytest tests -q                       # same tests, one process
RATTUS_TEST_RSS=1 python -m pytest tests -q -s  # print resident size per test
```

As a library:

```python
from rattus import VirtualRat, CompoundSpec, DoseSpec, ExperimentConfig, VEHICLE, contrast
from rattus.report import render

rat = VirtualRat()
cfg = ExperimentConfig(duration_hours=2.0)
vehicle = rat.run(VEHICLE, cfg)
nx001 = rat.run(CompoundSpec("NX-001", "<SMILES>", [DoseSpec(1.0, "ip")]), cfg)
print(render(nx001, contrast_obj=contrast(nx001, vehicle)))
```

The suite used to be killed by the out-of-memory killer at a different test each time. The cause was not a leak: `solve_ivp` was called with neither `t_eval` nor `dense_output`, so SciPy returned every internal step, and at 728 states a stiff interval produced a transient of several gigabytes — when the only thing ever read from it was the final column. The heaviest test now peaks under 100 MB. `scripts/run_suite.py` remains as a defence rather than the fix: it runs the suite as several shorter processes, so a killed chunk is reported as killed instead of as a failing test.

---

## What is implemented

| Subsystem | Module | Substance |
|---|---|---|
| Chemistry | `chem.py` | SMILES parser (bracket atoms, charges, ring closures, aromaticity), implicit-H valence model, ring perception, Crippen-style logP, Ertl TPSA, basic/acidic pKa centres, Morgan fingerprints |
| R02 Molecular | `engines/molecular.py` | Gaussian-process affinity regression over **56 targets** on a Tanimoto + descriptor kernel with predictive variance; **inactivity prior mean**, so unfamiliar chemistry decays to "no interaction" rather than to the mean of known actives; applicability-domain gate; Black–Leff efficacy inferred from annotated neighbours and refused below a similarity floor. Channel ligands are separated into potentiators, pore blockers and silent-site antagonists, so a benzodiazepine and a channel blocker at the same receptor move excitability in opposite directions |
| R13 Pharmacokinetics | `engines/pharmacokinetics.py` | 9-tissue PBPK on measured rat anatomy, Poulin–Theil partitioning, well-stirred hepatic extraction, fu·GFR renal clearance with a mechanistic tubular reabsorption term, **permeability-limited brain with asymmetric unbound influx/efflux** so Kp,uu means something, metabolite compartment. Amounts rather than concentrations, so mass balance is an exact checkable invariant |
| R02/R03 Receptor | `engines/receptor.py` | Occupancy integrated from kon/koff against unbound local concentration in competition with the endogenous agonist; operational (Black–Leff) transduction with constitutive activity; desensitisation; quasi-steady-state reduction for ligands with sub-0.5 s residence |
| R03 Cellular | `engines/cellular.py` | **64 populations**, central and peripheral, each declared by the targets it expresses, with G-protein coupling *derived* from the target table rather than retyped. cAMP in closed form from Gs/Gi-modulated cyclase against PDE, cooperative PKA, DARPP-32 Thr34 with calcineurin opposition and PP1 feedback, slow Ca pool from Gq, ionotropic modulation with per-channel polarity |
| R01 Genome | `engines/genome.py` | **32 genes** on three timescales: immediate-early (minutes), neuropeptide and plasticity (hours), receptor and synthetic enzyme (a day). Seven genes feed back onto receptor *number*, which is the route to tolerance and sensitisation; receptor number and desensitised fraction are separate quantities, so two engines never contend for one variable |
| R07 Neural | `engines/neural.py` | **51-node, 128-projection** network spanning cortex, striatum, pallidum, subthalamus, output nuclei, thalamus, monoaminergic and cholinergic nuclei, brainstem autonomic and locomotor centres, hippocampus, amygdala, habenula, septum, hypothalamus and cerebellum, each projection with its published sign. Bias currents solved so measured resting rates are an exact fixed point. **11 transmitter pools** each with impulse-dependent release, Michaelis–Menten transport, enzymatic clearance, autoreceptor control and carrier-mediated efflux — so uptake inhibitors, releasers, MAO inhibitors, COMT inhibitors, cholinesterase inhibitors and autoreceptor antagonists all act by different routes. Adenosine has no synaptic source and accumulates with activity. Receptor-response-gated corticostriatal plasticity |
| R05/R06 Systemic | `engines/systemic.py` | Closed baroreflex loop, α1 vasomotor tone, core temperature from metabolic, inflammatory and receptor terms, respiration, rate-corrected QT from hERG occupancy |
| R05 Endocrine | `engines/endocrine.py` | Four axes with their loops closed: HPA with feedback at two levels; **prolactin under tonic pituitary D2 inhibition**, the most consistently measurable peripheral effect of a D2 antagonist in a rat; glucose–insulin–glucagon against locomotor demand and adrenergic tone; thyroid, whose day-long time constants mean the axis *cannot* move in an acute study |
| Immune | `engines/immune.py` | A second, non-pharmacological intervention class. Endotoxin challenge drives TNF, IL-1β, IL-6 and IL-10 with glucocorticoid and β2 suppression, prostaglandin-driven fever through the temperature *set point*, IDO-mediated serotonin depletion, microglial suppression of dopamine release |
| R13 Nociception | `engines/nociception.py` | Primary afferent drive into a dorsal horn with prostaglandin-dependent peripheral sensitisation, NMDA-dependent wind-up, segmental opioid, kappa, delta and cannabinoid inhibition, descending noradrenergic and serotonergic inhibition read from the spinal transmitter pools themselves, and α2δ-dependent reduction of evoked transmission. The **preparation** — naive, inflamed or nerve-injured — is part of the simulation, because the dissociations are the content of the domain: a COX inhibitor does nothing to a naive threshold and raises an inflamed one; a gabapentinoid does nothing to a naive tail flick and reverses nerve-injury allodynia. Separate spinal and supraspinally-weighted readouts, so a tail flick and a hot plate are different assays |
| R10 Biomechanics | `engines/biomechanics.py` | Two-link sagittal hindlimb with real inertia matrix, Coriolis and gravity terms, antagonist drive and co-contraction; **self-calibrating**, integrating the limb across a drive grid at startup and fitting the reduced stride model to its own mechanics |
| R11/R09 World and senses | `engines/environment.py` | Open-field arena with hard walls, objects that habituate, food and water; state-dependent visual, tactile, olfactory, interoceptive and nociceptive transduction |
| R08 Cognition and behaviour | `engines/behaviour.py` | Value map updated by dopamine-gated prediction error, novelty habituation, softmax action selection with dopamine-dependent temperature; **19-state** continuous-time ethogram whose every rate is a function of internal state. Several states exist to separate mechanisms: head twitches track cortical 5-HT2A, yawning tracks D3, tremor tracks cholinergic excess, freezing tracks amygdalar output, wet-dog shakes track 5-HT2A *and* opioid withdrawal, huddling tracks inflammatory signalling |
| R14 Uncertainty | `uncertainty.py` | Monte Carlo over three independently switchable sources (parameter priors, structural prediction posterior, inter-individual variability), percentile intervals, rank-correlation sensitivity, calibration diagnostics, active-learning ranking that prefers non-animal measurements |
| R15 Validation | `validation.py` | **Compound-wise** leave-one-out cross-validation reported against row-wise, so analogue leakage is visible; hash-locked blinded prediction protocol; replacement register that cannot reach "replaced" by simulation alone |
| R12/R16 Core | `core/`, `data/` | Addressable shared state vector, multirate orchestrator with operator splitting at exact event times, conservation invariants, causal trace, and a `Param` type that refuses a number without units and provenance |

---

## Scale, counted from the code

| | |
|---|---|
| molecular targets declared, all with fitted models | **56** |
| reference ligands / affinity measurements | **176 / 533** |
| functional efficacy annotations | **441** |
| receptor populations (target × anatomical site) | **553** across **38** sites |
| cell populations, with derived G-protein wiring | **64**, **615** receptor links |
| firing-rate circuit nodes / signed projections | **51 / 128** |
| dynamic extracellular transmitter pools | **11**, each with a measured tissue store |
| modelled genes / gene–population pairs | **32 / 86** |
| behavioural states in the ethogram | **19** |
| engines assembled at integrated resolution | **14** of **15** |
| state variables, integrated resolution | **728** |
| provenance-tagged parameters | **207** (48 measured, 43 nominal, 113 assumed, **3 fitted**) |
| in vivo corpus | **1,201** observations, 86 compounds, 88 endpoints, 426 dose–response series |
| test suite | **159** tests (55 model invariants, 104 calibration and scorecard) |

The three fitted parameters are named and kept to three on purpose: one releaser gain and two opioid gains. Each is calibrated against a domain that is then reported as calibration rather than validation. Everything else is measured, consensus, or assumed-and-labelled.

Resolution selects how much of that is assembled:

| resolution | engines | state variables | 3 min of simulation |
|---|---|---|---|
| `molecular` | 2 | 165 | 0.3 s |
| `cellular` | 4 | 465 | — |
| `organ` | 9 | 569 | 50 s |
| `integrated` | 14 | 728 | 22 s |

---

## Measured performance

Measured on this machine, not claimed.

**Molecular and physicochemical**

| quantity | result | basis |
|---|---|---|
| Ertl TPSA | 1.05 Å² mean absolute error | 10-compound published check |
| Calibrated logP | 0.77 log units LOO RMSE | 55 experimental values |
| Base pKa | 0.81 MAE, +0.22 bias | 18 drugs, none fitted; the previous per-class constant over-predicted all 18 by +1.9 |
| Ring perception | exact minimal cycle basis on **148/148** structures | the previous shortest-path heuristic failed 38, morphine's benzene among them |
| Affinity models | **compound-wise** RMSE ≈ 1.3 pKi, R² ≈ 0 on most panels | ~530 measurements; reported rather than tuned away |

**Disposition, fitted against 115 measured rat observations**

| relationship | leave-one-out error |
|---|---|
| plasma free fraction | **0.42** log-odds units |
| unbound brain:plasma (Kp,uu) | **0.23** log units |
| total brain partition | 0.50 log units |
| hepatic intrinsic clearance | 1.14 log units — and **degenerate**: nine observations cannot support a structure–clearance model, so an intercept wins out of sample and every compound is assigned the same CLint. The selection is correct and the result is uninformative, which is a statement about how little clearance data exists |

**Organism-level**

| check | result |
|---|---|
| receptor occupancy scorecard | 115/115 rows scored, median absolute error **0.176** occupancy fraction, median Spearman **1.00** within every dose series, 100% of series ρ ≥ 0.5 |
| drug mass balance | exact to < 1e-9 relative over 6 h |
| baseline stationarity | an untreated organism holds its resting state to **machine precision** — zero drift across 51 circuit nodes, 11 transmitter pools, 64 populations' cAMP and every endocrine axis over 30 simulated minutes. This test found four real bugs that each looked exactly like a drug effect |
| cost | 0.7–4.2 ms per derivative evaluation; 2.3 (molecular) to 30 (integrated) evaluations per simulated second |

The occupancy dose ordering is perfect in every series over ranges as wide as fortyfold, so the shape of the dose–occupancy curve is right and the residual error is in where it sits on the dose axis — a statement about exposure and affinity rather than about the receptor model.

---

## Four drug classes, four distinct signatures

Nothing below the molecular engine is told which compound was given. Extracellular transmitter pools after 15 simulated minutes, as fold change against a vehicle animal, at organ resolution:

| | DA striatum | DA accumbens | DA cortex | 5-HT raphe | NE cortex | ACh striatum |
|---|---|---|---|---|---|---|
| amphetamine 2 mg/kg (substrate releaser) | 6.8 | 6.7 | 8.8 | 1.2 | **9.6** | 0.9 |
| cocaine 10 mg/kg (broad uptake blocker) | **4.9** | **4.5** | 3.2 | **6.8** | 4.7 | 1.0 |
| fluoxetine 10 mg/kg (selective uptake blocker) | 1.1 | 1.0 | 1.8 | **22.1** | 2.0 | 1.0 |
| donepezil 3 mg/kg (cholinesterase inhibitor) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | **1.7** |

Four different routes produced these: reversal of the carrier, a rise in the apparent Michaelis constant of several carriers, the same at one carrier only, and removal of a clearance enzyme. Each signature is a consequence of the wiring rather than an entry in a table — donepezil moves acetylcholine and nothing else; fluoxetine moves serotonin twentyfold and dopamine not at all; cocaine moves all three monoamines together.

The numbers are reproducible to every digit printed, which they were not until the fingerprint stopped being hashed with a per-process salt.

**One figure in this table is still wrong, and the reason is known.** Amphetamine's cortical dopamine rise sits *above* its striatal one, where the corpus measures the opposite — a cortex-to-striatum ratio of 1.3 against a measured 0.77. Amphetamine releases roughly threefold more potently at the noradrenaline transporter, that carrier is what clears cortical dopamine, and making the cortical pool six times less carrier-dependent damps the consequence without reversing it. Something on the cortical side is still missing, and it is documented rather than corrected by moving the releaser gain.

---

## How correctness is enforced

Every rule below is held by a test, not by convention. Most of them exist because the thing they forbid had already happened once.

| rule | how it is enforced |
|---|---|
| the behaviour engine cannot see the compound | a test parses the engine's AST and fails if compound identity is reachable |
| no corpus reader can see the compound | a test parses every reader's AST |
| an unrepresentable endpoint is refused, not scored | `reader_for` raises `OutOfScope` with a mechanistic reason; the scorecard prints the reasons as scope gaps |
| a rank-only endpoint is never scored on magnitude | the scoring path for those endpoints has no magnitude term |
| a gain is never tuned against the endpoint it is scored on | a test enumerates the fittable parameter set, so no behavioural gain can reach a behavioural endpoint |
| a fit that generalises worse than its prior is discarded | asserted per relationship; total brain partitioning still uses its Poulin–Theil prior for exactly this reason |
| the same question gets the same answer | subprocesses under three hash seeds, because an in-process assertion passes against the broken code |
| a number cannot exist without units and provenance | the `Param` type refuses it |
| mass is conserved | `sum(compartments) + cleared == administered`, asserted after every macro step |
| a physical quantity is not stored twice | a test added after `fu` was found stored in two places with two values |
| a failed checkpoint cannot destroy the pass it protects | recorded and tested after it did |

The documentation holds its own failures on purpose. [`docs/VALIDATION.md`](docs/VALIDATION.md) runs to 22,000 words and is largely a record of claims that were made and then refuted — five readers reading the wrong instant, a correct mechanism that made the score worse, a root cause that survived three plausibility checks and was then destroyed by its first real measurement. A reconstruction's value depends on its error log being readable, so the error log is a primary artefact.

---

## What this model is not good at

Stated because the limitations determine what the output may be used for.

- **Functional efficacy is the weakest link.** Structure predicts binding far better than it predicts what binding does. For a chemotype unlike anything annotated, the engine returns `binding_only_unknown_efficacy` with a wide distribution rather than a guess, and the report names it as limiting.
- **Hepatic clearance sets the entire exposure scale** and is currently uninformative out of sample. One microsome assay usually buys more accuracy than any change to the biology.
- **Active efflux is a structural liability score, not a protein** with a density, Km and Vmax — so no transporter saturation, no P-gp drug–drug interaction, no knockout experiment.
- **pKa prediction is rule-based** and misses conjugated systems; clozapine's strongest base comes out ~2 log units high.
- **The behavioural layer is parameterised, not fitted.** Rates were chosen to put a vehicle animal in a plausible range. The direction of a drug effect on behaviour is a prediction of this model; the magnitude is not.
- **No individual spiking neurons.** The circuit is a firing-rate network, so spike timing, bursts, oscillations and synchrony are outside the model entirely.
- **Sex is recorded but barely used.** A prediction for a female rat is currently a prediction for a male rat with a different body weight.
- **The reference affinity tables are literature-consensus priors**, tagged `NOMINAL` with a 0.5 log unit spread, not a curated primary-source dataset. Replace them via `--affinity-csv` for any real use.
- **No validation against a living animal has been performed by this build.**

---

## How the stiffness was handled

Receptor binding equilibrates in milliseconds, cAMP in a second, firing rates in tens of milliseconds, transcription in an hour, elimination in hours. A naive formulation needed 4,400 derivative evaluations per simulated second and was dominated by variables that do nothing on the timescale of interest.

Three model reductions, each with a stated validity condition that is checked rather than assumed:

1. **Direct state coupling.** Engines read each other's variables out of the shared state vector inside the solver's right-hand side, so no value is latched at the last tick and no feedback loop is quietly broken by a lag nobody chose.
2. **Quasi-steady-state receptor occupancy** for ligands with sub-0.5 s residence. Occupancy relaxes at `kon·[D] + koff`, tens to hundreds per second at any relevant concentration, so kinetics carry information only when dissociation approaches the rate at which exposure itself changes. Slower ligands keep full kinetics.
3. **Quasi-static circuit and transmitter solution.** The network's fixed point by Newton iteration and transmitter levels from a closed-form Michaelis–Menten balance, against the slow state, at every derivative evaluation. `neural_mode="dynamic"` restores the full ODE, and a test asserts the two modes agree at steady state to within 5%.

Two further choices came from the diagnostics rather than from preference. **Rectifiers at the resting point are smoothed**, because `max(x, 0)` puts a corner in the derivative exactly where the solver spends all its time — halving the cost with no change in the answer. And **every run carries a wall-clock budget**, because a multiscale model can be driven into a regime where an adaptive solver makes almost no progress, and a simulator that answers that by running indefinitely gives neither a result nor an error.

Not restarting the integration at observer ticks mattered most: before it, a haloperidol simulation needed over 600 seconds of real time per 120 simulated seconds. After it, 1.8.

---

## Scoring against measured literature

`rattus validate` records the *direction* of well-replicated effects, which is a weak target: a model can get every direction right and be wrong about every magnitude. The `twin` layer scores against measured numbers instead.

```bash
python -m rattus corpus                      # size, domains, structure gaps
python -m rattus corpus --compound haloperidol
python -m rattus twin --json runs/card.json  # the full scorecard
```

The corpus holds **1,201 observations** — each with dose, route, region, reporting basis, time window and citation — across locomotion (191), dialysis (157), physiology (155), behaviour (120), pharmacokinetics (119), occupancy (115), cognition (91), motor (92), endocrine (84), nociception (67) and electrophysiology (10). Simulations are planned once and shared: 461 runs cover 1,187 of those observations, merged at the coarsest resolution that serves all of them and cached between scorecard runs.

The scorecard reports, per domain and endpoint, the error on the scale the observation is reported on, sign agreement, a Spearman correlation within each dose–response series, the out-of-scope rows with their mechanistic reasons, and the worst-scored observations by name — so the failures are the visible part.

This is still not external validation: the corpus was assembled by someone who had read it. It is, however, a check the model can fail quantitatively on numbers it was not fitted to, which a direction-only benchmark cannot be.

---

## Fitting disposition, and what may never be fitted

The exposure scale used to rest on a textbook CLint prior with a threefold spread, which set the concentration of everything downstream. `rattus calibrate` fits the four disposition relationships to measured PK rows:

```bash
python -m rattus calibrate --dry-run   # print the fit, write nothing
python -m rattus calibrate             # write rattus/data/disposition_fit.json
```

The fit is deliberately conservative:

- **Model choice is by leave-one-out error** over a nested candidate set, so a term enters only if it pays for itself out of sample.
- **Signs are fixed by physical chemistry before fitting** — free fraction falls with lipophilicity, brain penetration falls with polar surface area and hydrogen-bond donors — and a fit that violates one is rejected.
- **A fit that generalises worse than the prior it would replace is discarded**, and the prior is kept.
- **Only disposition coefficients are fittable at all.** A test enumerates the fittable set, so no behavioural gain can ever be tuned to a behavioural endpoint.

Whichever relationship is in force travels as provenance into the parameter audit and into every report, so a prediction can always be traced to it. The file is loaded at import, so the CLI, the scorecard and a notebook all predict disposition the same way.

---

## Using your own data

```bash
# name,smiles,target,pKi,source   (or Ki_nM instead of pKi)
python -m rattus run --affinity-csv my_binding_data.csv --name NX-001 \
    --smiles "..." --dose 1.0 --pki '{"D2": 8.4}' --fu 0.06 --clint 85
```

User rows override the built-in prior for the same (name, target) pair and are retagged `MEASURED`, which propagates into the confidence the report assigns to each step.

`rattus ingest` takes the raw form of both kinds of input and reports what it did with every row rather than silently keeping what parsed:

```bash
python -m rattus ingest --template runs/            # blank templates to fill
python -m rattus ingest --affinities dump.csv --target-map map.json
python -m rattus ingest --invivo my_observations.csv
python -m rattus twin --ingest my_observations.csv  # score against them
```

It refuses a file with no recognisable columns, excludes non-rat rows unless asked to keep them, converts IC50 to Ki rather than equating the two, takes the median of replicates and flags a wide spread, marks bounded pairs as bounded, and refuses an in vivo row with no stated basis.

---

## Roadmap to replacement

The replacement register, printed by `rattus validate`, has nine applications. Every row starts at `not_established` and can reach at most `partial_evidence` from internal evidence; there is no code path by which running a simulation marks a row replaced.

| application | what would be required |
|---|---|
| molecular interaction prediction | prospective affinity prediction on compounds absent from training, with calibrated intervals |
| functional efficacy prediction | prospective agonist / partial / antagonist / inverse classification for unseen chemotypes |
| cellular signalling response | cAMP and phosphoprotein time courses in the relevant neuron types |
| exposure prediction | observed plasma and brain concentration time courses for held-out compounds |
| neural activity prediction | in vivo electrophysiology or voltammetry for held-out interventions |
| acute motor-response direction | blinded prospective direction prediction across mechanistically distinct compounds, replicated externally |
| cardiovascular and QT liability | telemetry comparison; hERG model validated against patch clamp |
| chronic and longitudinal effects | multi-day exposure with measured receptor and transcript adaptation |
| whole-organism prediction | integrated prospective validation across every layer at once |

Immediate work, in the order it changes what the model can be trusted for:

1. **A mixing compartment for the first minute**, scored on the four intravenous cocaine rows already in the corpus.
2. **Receptor efficacy from structure**, which is blocked on annotated agonists rather than on method, and which the active-learning ranker already prefers to request.
3. **Transporter proteins with density, Km and Vmax**, which unlocks saturation, interaction and knockout questions in one move.
4. **The cortical dopamine clearance route**, where the releaser gain's residual spread and the regional ordering error are one defect rather than two.
5. **A prospective, blinded, externally replicated trial** of the locked-prediction protocol, which is the only thing that can move a register row.

---

## Repository layout

```
rattus/
  chem.py                 SMILES → graph → descriptors → fingerprints
  organism.py             assembly, intervention registration, results
  report.py               traceable prediction reports
  uncertainty.py          ensembles, sensitivity, active learning
  validation.py           cross-validation, blinded protocol, register
  twin.py                 readers, run planning, scoring, the scorecard
  calibrate.py            disposition fitting with LOO model selection
  ingest.py               primary literature → model-usable rows
  cli.py                  command line
  core/
    provenance.py         Param, Evidence, Confidence, CausalTrace
    state.py              addressable organism state vector
    engine.py             the subsystem contract
    orchestrator.py       multirate clock, invariants, coupling report
    parallel.py           one process per simulation; a dead worker is a
                          reported failure, never a hang
  engines/                the fifteen subsystems
  data/reference.py       targets, affinity prior, logP and base-pKa sets
  data/literature/        the in vivo rat corpus and compound structures
  data/disposition_fit.json   fitted disposition, loaded at import
tests/test_rattus.py      55 model invariants
tests/test_twin.py        104 calibration, scorecard and sweep tests
scripts/run_suite.py      the suite in chunked processes, bounded peak
docs/
```

---

## Documentation

| file | contents |
|---|---|
| [`docs/VISION.md`](docs/VISION.md) | what the project is for, why a reconstruction rather than a predictor, and the three knowledge tiers |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | how the cross-scale coupling is implemented |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | every held-out number, how it was obtained, and the full record of refuted claims |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | the current contents of tier 3, the structural omissions, and the conditions under which each reduction stops being valid |

---

## Citing

See [`CITATION.cff`](CITATION.cff). Please state clearly that the outputs are simulations rather than experimental measurements.

**Everything this program outputs is a simulation.** It is not experimental data, and no part of it is validated for regulatory use. What it does provide is a prediction that arrives with the mechanism that produced it, the provenance of every parameter it rests on, an interval that reflects what is not known, and a named statement of which single assumption the answer is most sensitive to.

## Licence

MIT. See [`LICENSE`](LICENSE).
