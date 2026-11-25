# Validation

Two kinds of test, kept apart because they answer different questions.

## Internal: do the molecular models generalise?

`rattus validate` reports leave-one-out cross-validation of every affinity
model in two forms.

**Row-wise** removes one measurement. **Compound-wise** removes *every*
measurement belonging to one molecule and refits the kernel before predicting
it cold. The difference between them is the model's analogue leakage: when one
row of a congeneric series is held out, its siblings tell the kernel the
answer, and the row-wise figure measures interpolation inside a series rather
than prediction of a new molecule.

Only the compound-wise figure describes the situation this platform exists
for — a compound nobody has tested. The report prints both and the gap between
them, per target.

Measured on the built-in reference set:

- compound-wise RMSE ≈ 1.3 pKi over ~490 measurements across 52 targets,
- row-wise RMSE 0.87–1.55 pKi depending on target,
- R² near zero on most seven-to-twenty-one-ligand panels.

That last number is the important one and is deliberately not tuned away. With
a small, chemically diverse training set, a Gaussian process predicts little
better than its prior away from known chemistry. The design response is not to
make the number look better; it is the **inactivity prior** plus the
**applicability-domain gate**:

- the process's prior mean is an *inactive* pKi, so a query far from the
  training chemistry decays to "no measurable interaction" rather than to the
  mean of known actives,
- a target whose nearest annotated ligand is below a similarity floor is
  reported `not_assessable` rather than predicted.

Both matter. Before the inactivity prior was introduced, amphetamine — a small
molecule unlike any ligand in the aminergic training set — was assigned pKi 8.3
at 5-HT1A with apparent confidence, purely from kernel decay towards the mean
of the actives. It now returns its two real transporter interactions and
reports nine targets as not assessable.

## External: blinded prospective protocol

`ValidationEngine.predict` reads only the compound, dose, route and endpoint
*name* from each case. The expected direction and magnitude are never touched,
so the prediction is blind rather than merely unscored.

Predictions are then written with `LockedPredictions.write`, which stores a
SHA-256 of the canonicalised payload. `score` recomputes and verifies that
hash, so a prediction file edited after locking cannot be scored:

```bash
python -m rattus validate --locked runs/batch1.json      # predicts and locks
python -m rattus validate --locked runs/batch1.json      # re-scores the locked set
```

The development path cannot reach the evaluation outcome, because the
evaluation outcome is not in the process that produced the prediction.

## What the built-in benchmark is and is not

The reference cases record the **direction** of well-replicated rat
behavioural and physiological effects, with a coarse magnitude class. They are
tagged as consensus directions, not measured effect sizes. Scoring therefore
reports:

- direction accuracy on the scored cases,
- a one-sided binomial tail against a coin flip on the directional cases,
- a rank correlation between expected magnitude class and predicted relative
  change, which is explicitly described in the output as weak evidence.

Two of the cases exist specifically to be hard:

- **clozapine, catalepsy, expected `no_change`.** Clozapine is the reference
  non-cataleptogenic antipsychotic. Any model that maps D2 occupancy to
  catalepsy will fail this case while passing the haloperidol one, so it
  discriminates between a mechanism chain and a lookup.
- **prazosin, heart rate, expected `increase`.** Alpha-1 blockade lowers
  pressure; the heart rate rise is the baroreflex answering. It passes only if
  the reflex loop is actually closed, not if blood pressure is a reported
  number.

Passing this benchmark is evidence that the mechanism chain is wired
coherently. **It is not external validation.** The directions came from the
literature; the model was built by someone who knew them.

## The in vivo corpus scorecard, which is a stronger check

`rattus twin` scores the organism against individual measured observations
rather than against remembered directions. The corpus in
`rattus/data/literature/` records, for each observation, the compound, dose,
route, region, the basis the number is reported on, the time window it was
measured over, and the citation.

What the scorecard reports, per domain and per endpoint:

- the error on the scale the observation is reported on,
- the fraction of observations whose sign the model gets right,
- a Spearman correlation within each dose-response series, which is the part of
  the corpus that carries magnitude information the model could not have been
  built from,
- the observations that are **out of scope**, each with a mechanistic reason,
- the worst-scored observations by name, so the failures are the visible part.

Three structural guarantees, each enforced by a test rather than by convention:

| guarantee | how it is enforced |
|---|---|
| no reader can see which compound was given | the test parses every reader's AST |
| an unrepresentable endpoint is refused, not scored | `reader_for` raises `OutOfScope` with a reason; every corpus endpoint must have a reader or a stated refusal |
| a rank-only endpoint is never scored on magnitude | the scoring path for those endpoints has no magnitude term |

This is still not external validation: the corpus was assembled by someone who
had read it. It is, however, a check the model can fail quantitatively on
numbers it was not fitted to, which the direction-only benchmark cannot be.

## Calibration, and what may be calibrated

`rattus calibrate` fits four disposition relationships — plasma free fraction,
Kp,uu, total brain partition and hepatic CLint — to the measured
pharmacokinetic rows of the corpus. Nothing else in the model is fittable, and
that restriction is itself a test: the fittable parameter set is enumerated, so
no behavioural gain can be tuned against a behavioural endpoint. Fitting a gain
to the endpoint it is then scored on would turn the scorecard into a
restatement of its own training data.

Inside that boundary the fit is held to four rules:

- candidate models are nested and chosen by **leave-one-out** error, not by
  training fit, so a term enters only if it pays for itself out of sample;
- the sign of every coefficient is **fixed in advance by physical chemistry**,
  and a fit that violates one is rejected;
- a fit that **generalises worse than the prior it would replace** is discarded
  and the prior kept;
- flow-limited compounds are excluded from the clearance fit, and well-stirred
  clearance cannot exceed hepatic blood flow.

The provenance of whichever relationship is in force travels into the parameter
audit and into every report. `rattus describe` states whether disposition came
from the textbook priors or from a fit, against how many observations, and at
what cross-validated error.

## The replacement register

Printed by `rattus validate`. Every row starts at `not_established` and can
reach at most `partial_evidence` from internal evidence. There is no code path
by which running a simulation marks a row replaced, because running a
simulation is not evidence about an animal.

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

## Invariants, which are a different kind of check

Cross-validation tests the statistical models. Invariants test the organism,
and are checked after every macro step rather than at the end:

- **drug mass balance.** Because the pharmacokinetic engine carries amounts
  rather than concentrations, `sum(compartments) + cleared == administered` is
  exact. It holds to better than 1e-9 relative over six simulated hours, and
  an error in any flux shows up immediately rather than as a
  plausible-looking concentration.
- **baseline stationarity.** An untreated organism must not move. Firing rates
  across all 51 nodes, all 11 transmitter pools and every endocrine axis hold
  their measured resting values to machine precision over 30 simulated
  minutes. This one found four real bugs: cAMP initialised off its
  per-population steady state, desensitisation initialised at full
  availability while the baseline response assumed it, resting tone taken from
  a different table than the pool the simulation reads, and stress-axis
  feedback not normalised to its own resting point. Each produced a slow drift
  that would have been indistinguishable from a drug effect.
- **mode agreement.** The quasi-static circuit reduction and the full dynamic
  ODE must agree at steady state to within 5%, which is what makes the
  reduction a reduction.

## Running it

```bash
python -m rattus validate                       # CV + blinded scoring + register
python -m rattus validate --skip-molecular      # behavioural cases only
python -m rattus validate --cases my_cases.csv  # your own reference directions
python -m rattus corpus                         # the in vivo corpus and its gaps
python -m rattus twin -v --json runs/card.json  # score against measured numbers
python -m rattus twin --domains pk --compounds haloperidol
python -m rattus calibrate --dry-run            # fit disposition, write nothing
python tests/test_rattus.py                     # invariants and mechanism tests
python -m pytest tests -q                       # the above plus corpus/twin tests
```

A reference case CSV needs: `compound,smiles,dose_mg_per_kg,route,
endpoint_group,endpoint,expected,magnitude,source,note`.
