# RATTUS

A mechanistic, multiscale, intervention-responsive computational reconstruction
of *Rattus norvegicus*.

Everything this program outputs is a simulation. It is not experimental data,
and no part of it is validated for regulatory use. What it does provide is a
prediction that arrives with the mechanism that produced it, the provenance of
every parameter it rests on, an interval that reflects what is not known, and a
named statement of which single assumption the answer is most sensitive to.

[docs/VISION.md](docs/VISION.md) states what the project is for and why it is
built as a reconstruction rather than a predictor, including which of its
knowledge is established, which is inferred and scoreable, and which does not
exist yet.

## The one architectural commitment

A conventional model learns `drug -> outcome`. This one computes:

```
structure -> physicochemistry -> target recognition -> binding kinetics
          -> receptor occupancy (in competition with endogenous agonist)
          -> transduction (occupancy x efficacy -> saturating response)
          -> second messengers -> phosphoproteins -> intrinsic excitability
          -> circuit firing rates -> transmitter release and uptake
          -> motor command -> pattern generator -> limb mechanics -> speed
          -> behavioural state process -> movement in a world -> sensory input
          -> back into the circuit
```

Nothing downstream of the molecular engine is given the compound's identity.
The behaviour engine cannot see which drug was administered; it sees striatal
pathway balance, dopamine tone, cortical Gq drive, co-contraction, fatigue and
energy. That is enforced structurally and
[tested](tests/test_rattus.py) (`test_behaviour_engine_cannot_see_the_compound`),
because it is the only thing that makes a prediction for a never-tested
molecule a consequence of simulated biology rather than a lookup.

## Install and run

Requires Python 3.11+, NumPy and SciPy. No other dependencies, no network
access, no chemistry toolkit.

```bash
cd rattus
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
python tests/test_rattus.py
python -m pytest tests -q
python scripts/run_suite.py                     # same suite, bounded memory
```

The suite used to be killed by the out-of-memory killer, at a different test
each time. The cause was not a leak: `solve_ivp` was called with neither
`t_eval` nor `dense_output`, so SciPy returned every internal step it took, and
at 728 states a stiff interval produced a transient of several gigabytes --
when the only thing ever read from it was the final column. The heaviest test
now peaks at under 100 MB. `RATTUS_TEST_RSS=1 python -m pytest tests -q -s`
prints resident size after every test if you want to watch it.
`scripts/run_suite.py` remains as the defence rather than the fix: it runs the
suite as several shorter processes, so a machine that is short of memory for
another reason loses one chunk instead of the run, and a killed chunk is
reported as killed rather than as a failing test.

As a library:

```python
from rattus import VirtualRat, CompoundSpec, DoseSpec, ExperimentConfig, VEHICLE, contrast
from rattus.report import render

rat = VirtualRat()
cfg = ExperimentConfig(duration_hours=2.0)
vehicle = rat.run(VEHICLE, cfg)
nx001  = rat.run(CompoundSpec("NX-001", "<SMILES>", [DoseSpec(1.0, "ip")]), cfg)
print(render(nx001, contrast_obj=contrast(nx001, vehicle)))
```

## What is actually implemented

| Subsystem | Module | Substance |
|---|---|---|
| Chemistry | `chem.py` | SMILES parser (bracket atoms, charges, ring closures, aromaticity), implicit-H valence model, ring perception, Crippen-style logP, Ertl TPSA (1.05 Å² mean error against published values), basic/acidic pKa centres, Morgan fingerprints |
| R02 Molecular | `engines/molecular.py` | Gaussian-process affinity regression over **56 targets** on a Tanimoto + descriptor kernel, with predictive variance; **inactivity prior mean** so unfamiliar chemistry decays to "no interaction" rather than to the mean of known actives; applicability-domain gate; Black-Leff efficacy inferred from annotated neighbours, refused below a similarity floor. Channel ligands are separated into potentiators, pore blockers and silent site antagonists, so a benzodiazepine and a channel blocker at the same receptor move excitability in opposite directions |
| R13 Pharmacokinetics | `engines/pharmacokinetics.py` | 9-tissue PBPK on measured rat anatomy, Poulin-Theil partitioning, well-stirred hepatic extraction, fu·GFR renal clearance, **permeability-limited brain with asymmetric unbound influx/efflux** so Kp,uu means something, metabolite compartment. Amounts not concentrations, so mass balance is an exact checkable invariant |
| R02/R03 Receptor | `engines/receptor.py` | Occupancy integrated from kon/koff against unbound local concentration in competition with endogenous agonist; operational (Black-Leff) transduction with constitutive activity; desensitisation; quasi-steady-state reduction for ligands with sub-0.5 s residence |
| R03 Cellular | `engines/cellular.py` | **64 populations**, central and peripheral, each declared by the targets it expresses with G-protein coupling *derived* from the target table rather than retyped. cAMP solved in closed form from Gs/Gi-modulated cyclase against PDE, cooperative PKA, DARPP-32 Thr34 with calcineurin opposition and PP1 feedback, slow Ca pool from Gq, ionotropic modulation with per-channel excitatory/inhibitory polarity |
| R01 Genome | `engines/genome.py` | **32 genes** on three timescales: immediate-early (minutes), neuropeptide and plasticity (hours), receptor and synthetic enzyme (a day). Seven genes feed back onto receptor *number*, which is the route to tolerance and sensitisation; receptor number and the desensitised fraction are kept as separate quantities so two engines never contend for one variable |
| R07 Neural | `engines/neural.py` | **51-node, 128-projection** network spanning cortex, striatum, pallidum, subthalamus, output nuclei, thalamus, monoaminergic and cholinergic nuclei, brainstem autonomic and locomotor centres, hippocampus, amygdala, habenula, septum, hypothalamus and cerebellum, with each projection's published sign. Bias currents solved so measured resting rates are an exact fixed point. **11 transmitter pools** (five dopaminergic fields, serotonin, noradrenaline, two acetylcholine, histamine, adenosine) each with impulse-dependent release, Michaelis-Menten transport, enzymatic clearance, autoreceptor control and carrier-mediated efflux — so reuptake inhibitors, releasers, MAO inhibitors, COMT inhibitors, cholinesterase inhibitors and autoreceptor antagonists all act by different routes. Adenosine has no synaptic source and accumulates with neural activity. Receptor-response-gated corticostriatal plasticity |
| R05/R06 Systemic | `engines/systemic.py` | Closed baroreflex loop, alpha-1 vasomotor tone, core temperature from metabolic, inflammatory and receptor terms, respiration, rate-corrected QT from hERG occupancy |
| R05 Endocrine | `engines/endocrine.py` | Four axes with their loops closed: hypothalamic-pituitary-adrenal with feedback at two levels; **prolactin under tonic pituitary D2 inhibition**, the most consistently measurable peripheral effect of a D2 antagonist in a rat; glucose-insulin-glucagon against locomotor demand and adrenergic tone; thyroid, whose day-long time constants mean the axis *cannot* move in an acute study |
| Immune | `engines/immune.py` | A second, non-pharmacological intervention class. Endotoxin challenge drives TNF, IL-1β, IL-6 and IL-10 with glucocorticoid and beta-2 suppression, prostaglandin-driven fever through the temperature *set point*, IDO-mediated serotonin depletion, and microglial suppression of dopamine release |
| R13 Nociception | `engines/nociception.py` | Primary afferent drive into a dorsal horn with prostaglandin-dependent peripheral sensitisation, NMDA-dependent wind-up, segmental opioid, kappa, delta and cannabinoid inhibition, descending noradrenergic and serotonergic inhibition read from the spinal transmitter pools themselves, and alpha-2-delta-dependent reduction of evoked transmission. The **preparation** — naive, inflamed or nerve-injured — is part of the simulation, because the dissociations are the content of the domain: a cyclooxygenase inhibitor does nothing to a naive threshold and raises an inflamed one; a gabapentinoid does nothing to a naive tail flick and reverses nerve-injury allodynia. Separate spinal and supraspinally-weighted readouts, so a tail flick and a hot plate are different assays |
| R10 Biomechanics | `engines/biomechanics.py` | Two-link sagittal hindlimb with real inertia matrix, Coriolis and gravity terms, antagonist drive and co-contraction; **self-calibrating**: integrates the limb across a drive grid at startup and fits the reduced stride model to its own mechanics |
| R11/R09 World and senses | `engines/environment.py` | Open-field arena with hard walls, objects that habituate, food and water; state-dependent visual, tactile, olfactory, interoceptive and nociceptive transduction |
| R08 Cognition and behaviour | `engines/behaviour.py` | Value map updated by dopamine-gated prediction error, novelty habituation, softmax action selection with dopamine-dependent temperature; **19-state** continuous-time ethogram whose every rate is a function of internal state. Several states exist to separate mechanisms: head twitches track cortical 5-HT2A activation, yawning tracks D3, tremor tracks cholinergic excess, freezing tracks amygdalar output, wet-dog shakes track 5-HT2A *and* opioid withdrawal, huddling tracks inflammatory signalling |
| R14 Uncertainty | `uncertainty.py` | Monte Carlo over three independently switchable sources (parameter priors, structural prediction posterior, inter-individual variability), percentile intervals, rank-correlation sensitivity, calibration diagnostics, and active-learning ranking that prefers non-animal measurements |
| R15 Validation | `validation.py` | **Compound-wise** leave-one-out cross-validation reported against row-wise, so analogue leakage is visible; hash-locked blinded prediction protocol; replacement register that cannot reach "replaced" by simulation alone |
| R12/R16 Core | `core/`, `data/` | Addressable shared state vector, multirate orchestrator with operator splitting at exact event times, conservation invariants, causal trace, and a `Param` type that refuses a number without units and provenance |

## The scale of the model

Counted from the code, not claimed:

| | |
|---|---|
| molecular targets declared, all with fitted models | **56** |
| reference ligands / affinity measurements | **176 / 533** |
| functional efficacy annotations | **441** |
| receptor populations (target x anatomical site) | **553** across **38 sites** |
| cell populations, with derived G-protein wiring | **64**, **615** receptor links |
| firing-rate circuit nodes / signed projections | **51 / 128** |
| dynamic extracellular transmitter pools | **11**, each with a measured tissue store |
| modelled genes / gene-population pairs | **32 / 86** |
| behavioural states in the ethogram | **19** |
| engines assembled at integrated resolution | **14** |
| state variables, integrated resolution | **728** |
| provenance-tagged parameters | **205** (48 measured, 42 nominal, 112 assumed, **3 fitted**) |

The three fitted parameters are named and kept to three on purpose: one
releaser gain and the two opioid gains. Each is calibrated against a domain
that is then reported as calibration rather than validation, in
[docs/VALIDATION.md](docs/VALIDATION.md). Everything else is measured,
consensus, or assumed-and-labelled.

Resolution selects which of that is assembled:

| resolution | engines | state variables | 3 min of simulation |
|---|---|---|---|
| `molecular` | 2 | 165 | 0.3 s |
| `cellular` | 4 | 465 | — |
| `organ` | 9 | 569 | 50 s |
| `integrated` | 14 | 728 | 22 s |

## Numbers this build actually produces

Measured on this machine, not claimed:

- **Ertl TPSA**: 1.05 Å² mean absolute error against published values on a
  10-compound check.
- **Calibrated logP**: leave-one-out RMSE 0.77 log units over 55 experimental
  values.
- **Base pKa**: mean absolute error 0.81 log units and a bias of +0.22 over an
  18-drug reference set none of the rules were fitted to, and 0.17 over the
  simple amines they are anchored on. The rules were previously a class
  constant per amine type, which over-predicted all 18 by a mean of +1.9.
- **Hepatic clearance**: leave-one-compound-out RMSE 0.34 log units and a
  bias of −0.08 against all nine measured rat clearances, with the five
  flow-limited ones entered as lower bounds. Dropping those instead, as the
  fit used to, gives 0.63 and a −0.45 bias: a 2.8-fold systematic
  under-prediction, because the compounds it drops are the fast-cleared ones.
- **Unbound brain-to-plasma ratio**: leave-one-compound-out RMSE 0.231 log
  units over 17 measured rat values, down from 0.265 for the passive-only
  model that cross-validation rejected in favour of a structural
  P-glycoprotein efflux term.
- **Ring perception**: an exact minimal cycle basis for all 148 reference
  structures — ring count equal to the circuit rank, no duplicated ring, and
  no aromatic atom outside an aromatic ring. The previous shortest-path
  heuristic failed all three on 38 of them, morphine's benzene ring among
  them.
- **Affinity models**: **compound-wise** cross-validation RMSE ≈ 1.3 pKi over
  ~490 measurements, with R² near zero on most 7–21 ligand panels. That is
  what a small, chemically diverse QSAR is worth, and the system reports it
  rather than hiding it.
- **Drug mass balance**: exact to <1e-9 relative over a 6 h simulation.
- **Baseline stationarity**: an untreated organism holds its measured resting
  state to **machine precision** — zero drift across all 51 circuit nodes, all
  11 transmitter pools, all 64 populations' cAMP, and every endocrine axis,
  over 30 simulated minutes. This test found four real bugs that each looked
  exactly like a drug effect.
- **Cost**: 0.7–4.2 ms per derivative evaluation; 2.3 (molecular) to 30
  (integrated) evaluations per simulated second. One integrated run holds
  about a gigabyte at its peak, so every sweep runs one simulation per
  process: resident memory stays at one run's worth per worker, and a worker
  killed from outside is reported as a failed simulation instead of hanging
  the sweep — which a process pool does, since the dying child can hold the
  lock the parent is reading.

## Four drug classes, four distinct signatures

Nothing below the molecular engine is told which compound was given. These are
the extracellular transmitter pools after 15 simulated minutes, as fold change
against a vehicle animal, at organ resolution:

| | DA striatum | DA accumbens | DA cortex | 5-HT raphe | NE cortex | ACh striatum |
|---|---|---|---|---|---|---|
| amphetamine 2 mg/kg (substrate releaser) | 6.8 | 6.7 | 8.8 | 1.2 | **9.6** | 0.9 |
| cocaine 10 mg/kg (broad uptake blocker) | **4.9** | **4.5** | 3.2 | **6.8** | 4.7 | 1.0 |
| fluoxetine 10 mg/kg (selective uptake blocker) | 1.1 | 1.0 | 1.8 | **22.1** | 2.0 | 1.0 |
| donepezil 3 mg/kg (cholinesterase inhibitor) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | **1.7** |

Four different routes produced these: reversal of the carrier, a rise in the
apparent Michaelis constant of several carriers, the same at one carrier only,
and removal of a clearance enzyme. The four signatures are distinct, and each
one is a consequence of the wiring rather than an entry in a table — donepezil
moves acetylcholine and nothing else; fluoxetine moves serotonin twenty-fold
and dopamine not at all; cocaine moves all three monoamines together.

**The numbers are peak fold change over the measurement window, and they are
reproducible to every digit printed** — which they were not until the
fingerprint stopped being hashed with a per-process salt, and
[docs/VALIDATION.md](docs/VALIDATION.md) has that story because it is the one
most worth reading.

**One thing in this table is still wrong, and the reason is known.**
Amphetamine's cortical dopamine rise, 8.8-fold, sits *above* its striatal one,
6.8-fold, where the corpus measures 8.8 against 11.5 — a cortex-to-striatum
ratio of 1.3 against a measured 0.77. The error has come down from 2.0 by
driving reverse transport from measured release potencies rather than binding
occupancy and by splitting each pool's clearance between its carrier and its
enzymes, but it has not changed sign: amphetamine releases about threefold more
potently at the noradrenaline transporter, that carrier is what clears cortical
dopamine, and making the cortical pool six times less carrier-dependent damps
the consequence without reversing it. Something on the cortical side is still
missing. The two dense terminal fields are also about twice too low, which is
the residual spread in a single releasing gain that four pools imply four
different values for. Both are
[documented](docs/LIMITATIONS.md) rather than corrected by moving the releaser
gain, which would be tuning a parameter against the endpoint it is scored on.

## How the stiffness was handled

Receptor binding equilibrates in milliseconds, cAMP in a second, firing rates
in tens of milliseconds, transcription in an hour, drug elimination in hours.
A naive formulation needed 4,400 derivative evaluations per simulated second
and was dominated by variables that do nothing on the timescale of interest.

Three changes, all of them model reductions with stated conditions rather than
numerical tricks:

1. **Direct state coupling.** Engines read each other's variables out of the
   shared state vector inside the solver's right-hand side, so there is no
   operator-splitting lag across a scale boundary.
2. **Quasi-steady-state receptor occupancy** for ligands whose residence time
   is under ~0.5 s, solved from competitive equilibrium. A ligand that leaves
   its receptor in 2 ms cannot carry information on a behavioural timescale;
   slower ligands keep full kinetics, and their residence time matters.
3. **Quasi-static circuit and transmitter solution.** The network's fixed point
   is solved by Newton iteration and extracellular transmitter levels from a
   closed-form Michaelis-Menten balance, against the slow state, at every
   derivative evaluation. `neural_mode="dynamic"` restores the full ODE when
   sub-second transients are the question, and a test asserts the two modes
   agree at steady state to within 5%.

Three further reductions, each exact under a stated condition: **cAMP is
algebraic** (it equilibrates in under a second while its drivers move over
minutes, and clearing the Michaelis-Menten denominator gives it in closed
form); **receptor occupancy is at equilibrium unless the residence time is
long** (occupancy relaxes at `kon*[D] + koff`, which at any pharmacologically
relevant concentration is tens to hundreds per second, so kinetics only carry
information when dissociation approaches the rate at which exposure itself
changes); and **observer ticks do not restart the integration**, since every
tick is an integration boundary and a restart costs the solver its step size
and order.

The last one mattered most: before it, a haloperidol simulation needed over
600 seconds of real time per 120 simulated seconds. After it, 1.8.

Two numerical choices were made because the diagnostics demanded them rather
than by preference. **Rectifiers that sit at the resting point are smoothed**:
writing a one-sided coupling as `max(x, 0)` puts a corner in the derivative
exactly where the solver spends all its time, and replacing those with a smooth
rectifier halved the cost with no change in the answer. And **every run has a
wall-clock budget** (`wall_budget_s`, default 900 s): a multiscale model can be
driven into a regime where an adaptive solver makes almost no progress, and a
simulator that answers that by running indefinitely gives neither a result nor
an error. On exhausting the budget a run stops, keeps its partial trajectory,
and says in the report how far it got and at what rate.

## What this model is not good at

Stated because the limitations determine what the output may be used for:

- **Functional efficacy is the weakest link.** Structure predicts binding far
  better than it predicts what binding does. For a chemotype unlike anything
  annotated, the engine returns `binding_only_unknown_efficacy` with a wide
  distribution rather than a guess, and the report names it as limiting.
- **Hepatic clearance sets the entire exposure scale** and is predicted from
  lipophilicity with a three-fold spread unless measured. One microsome assay
  usually buys more accuracy than any change to the biology.
- **Active efflux is not structurally recognised**, so established P-gp
  substrates get over-predicted brain exposure (risperidone's Kp,uu comes out
  ~5× too high).
- **pKa prediction is rule-based** and misses conjugated systems; clozapine's
  strongest base comes out ~2 log units high.
- **The behavioural layer is parameterised, not fitted.** Rates were chosen to
  put a vehicle animal in a plausible range; the direction of drug effects is a
  prediction, their magnitude is not.
- **Amphetamine's effect is under-predicted** because the brain-penetration
  model gives it Kp,uu ≈ 0.2 against an observed value near 1, so its
  transporter occupancy and therefore its dopamine rise come out several-fold
  low. The mechanism is right and the parameter is wrong, which is the failure
  mode to expect from this model.
- **The reference tables are literature-consensus priors**, tagged
  `Evidence.NOMINAL` with a 0.5 log unit spread, not a curated primary-source
  dataset. Replace them via `--affinity-csv` for any real use.
- **No validation against a living animal has been performed by this build.**
  The replacement register has no row above `partial_evidence`, and running the
  simulation cannot move one.

## Scoring against measured literature, not against remembered directions

The reference cases in `rattus validate` record the *direction* of a
well-replicated effect. That is a weak target: a model can get every direction
right and still be wrong about every magnitude. The `twin` layer scores against
measured numbers instead.

`rattus/data/literature/` holds an in vivo rat corpus of individual
observations — each with a dose, route, region, basis (`percent_of_baseline`,
`fold_change`, `ng_per_ml`, …), a time window and a citation — spanning
locomotion, microdialysis, pharmacokinetics, receptor occupancy, physiology,
endocrine, behaviour, motor, cognition and nociception.

```bash
python -m rattus corpus                      # size, domains, structure gaps
python -m rattus corpus --compound haloperidol
python -m rattus twin --json runs/card.json  # the full scorecard
```

Three rules make the resulting number mean something, and each is enforced by a
test rather than by convention:

- **The same question gets the same answer.** Predictions are bit-identical
  between processes, which they were not: the circular fingerprint was built
  with Python's per-process-salted `hash`, so molecular similarity — and
  therefore every predicted affinity and the applicability gate itself —
  changed from run to run. A test spawns subprocesses under three different
  hash seeds, because an in-process assertion passes against the broken code.
- **The readers cannot see the compound.** A reader turns a simulated treated /
  vehicle pair into the units the observation is reported in. None of them is
  given the compound name; a test parses their ASTs to confirm it.
- **An endpoint the model cannot represent is refused, not scored.** `reader_for`
  raises `OutOfScope` with a mechanistic reason, and the scorecard prints those
  reasons as scope gaps instead of quietly dropping the rows.
- **Rank-only endpoints are never scored on magnitude.** Where the literature
  supports an ordering but not an effect size, only the ordering is scored.

Simulations are planned once and shared: `plan` merges every observation that
needs the same compound, dose, route and duration into one run at the coarsest
resolution that covers all of them, and the results are cached across scorecard
runs.

## Fitting disposition to measured pharmacokinetics

The exposure scale used to rest on textbook priors — a 3x-spread hepatic CLint
prior set the concentration of everything downstream. `rattus calibrate` fits
the four disposition relationships (plasma free fraction, Kp,uu, total brain
partition, hepatic CLint) to the measured PK rows in the corpus:

```bash
python -m rattus calibrate --dry-run   # print the fit, write nothing
python -m rattus calibrate             # write rattus/data/disposition_fit.json
```

The fit is deliberately conservative:

- **Model choice is by leave-one-out error**, over a nested candidate set, so a
  term only enters if it pays for itself out of sample.
- **Signs are fixed by physical chemistry** before fitting (free fraction falls
  with lipophilicity, brain penetration falls with polar surface area and
  hydrogen-bond donors), and a fit that violates one is rejected.
- **A fit that generalises worse than the prior it replaces is discarded** and
  the prior is kept. A test asserts this for every relationship.
- Only disposition coefficients are fittable. A test enumerates the fittable
  parameter set so no behavioural gain can ever be tuned to a behavioural
  endpoint.

Whichever relationship is in force — fitted or prior — travels as provenance
into the parameter audit and into every report, so a prediction can always be
traced to it. The file is loaded at import, so the CLI, the scorecard and a
notebook all predict disposition the same way.

## Replacing the priors with your own data

```bash
# name,smiles,target,pKi,source   (or Ki_nM instead of pKi)
python -m rattus run --affinity-csv my_binding_data.csv --name NX-001 \
    --smiles "..." --dose 1.0 --pki '{"D2": 8.4}' --fu 0.06 --clint 85
```

User rows override the built-in prior for the same (name, target) pair and are
retagged `Evidence.MEASURED`, which propagates into the confidence the report
assigns to each step.

`rattus ingest` takes the raw form of both kinds of input — a binding dump and
a table of in vivo observations — and reports what it did with every row rather
than silently keeping what parsed:

```bash
python -m rattus ingest --template runs/            # blank templates to fill
python -m rattus ingest --affinities dump.csv --target-map map.json
python -m rattus ingest --invivo my_observations.csv
python -m rattus twin --ingest my_observations.csv  # score against them
```

It refuses a file with no recognisable columns, excludes non-rat rows unless
asked to keep them, converts IC50 to Ki rather than equating the two, takes the
median of replicate measurements and flags a wide spread, marks a pair that has
only bounds as bounded, and refuses an in vivo row with no stated basis. An
ingested measurement displaces the consensus row for the same key.

## Layout

```
rattus/
  chem.py                 SMILES -> graph -> descriptors -> fingerprints
  organism.py             assembly, intervention registration, results
  report.py               traceable prediction reports
  uncertainty.py          ensembles, sensitivity, active learning
  validation.py           cross-validation, blinded protocol, register
  twin.py                 readers, run planning, scoring, the scorecard
  calibrate.py            disposition fitting with LOO model selection
  ingest.py               primary literature -> model-usable rows
  cli.py                  command line
  core/
    provenance.py         Param, Evidence, Confidence, CausalTrace
    state.py              addressable organism state vector
    engine.py             the subsystem contract
    orchestrator.py       multirate clock, invariants, coupling report
    parallel.py           one process per simulation; a dead worker is a
                          reported failure, never a hang
  engines/                the fourteen subsystems
  data/reference.py       targets, affinity prior, logP and base-pKa
                          reference sets, efficacy
  data/literature/        the in vivo rat corpus and compound structures
  data/disposition_fit.json   fitted disposition, loaded at import
tests/test_rattus.py        model invariants
tests/test_twin.py          calibration, scorecard, sweep machinery
tests/conftest.py           per-test memory reporting (RATTUS_TEST_RSS=1)
scripts/run_suite.py        the suite in chunked processes, bounded peak
docs/
```

## Licence

MIT. See `LICENSE`.
