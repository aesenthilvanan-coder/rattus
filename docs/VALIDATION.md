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

### Where similarity cannot carry the answer, a rule can be scored instead

The applicability gate is the honest response to a query outside the training
chemistry, but at a transporter it used to leave a gap that was not honest.
Declining to infer efficacy there returned a releasing efficacy of zero, which
is not an absence of a claim: it is the claim that the molecule is a pure
uptake blocker, and that is the difference between a modest rise in
extracellular transmitter and a tenfold one. Substrate status is now decided
by `chem.monoamine_substrate_score`, a recognition rule built from the
published substrate pharmacophore and consulted only in that no-evidence case.

Because none of its criteria is fitted to this package's releaser annotations,
those annotations score it rather than train it:

| | score |
|---|---|
| annotated releasers (amphetamine, methamphetamine) | 0.74-0.76 |
| annotated pure blockers (11 compounds: cocaine, methylphenidate, the SSRIs, the tricyclics, bupropion, GBR-12909) | 0.00-0.04 |
| substrates the annotations do not cover (MDMA, phentermine) | 0.53, 0.74 |
| vetoed on mechanism (L-DOPA zwitterion, ketamine ring-bound amine) | 0.00 |

The separation is complete, and the two vetoes are the informative part: both
molecules satisfy every positive criterion and neither is translocated, one
because a sodium-coupled carrier does not recognise a zwitterion and the other
because an amine on a ring carbon cannot reach the extended conformation. A
rule that needed them patched in by name would be a lookup table; both are
stated as properties of the carrier and tested on the molecule that motivated
them. The same discipline as the P-glycoprotein score: the recognition rule is
unfitted, and only its consequence is allowed to be calibrated.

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
- an observation that cannot be inverted is **censored rather than discarded**:
  a flow-limited clearance enters the fit as a lower bound on intrinsic
  clearance, scored one-sidedly, because discarding it would select the sample
  on the outcome. Well-stirred clearance still cannot exceed hepatic blood
  flow.

Where the four relationships stand on this corpus, in log units, as of the
current calibration. "prior" is the shipped textbook relationship's error on
the same data; "LOO" is the fitted relationship's error on compounds it never
saw, and is the only column that says anything about a new molecule:

| relationship | n | prior | fitted | LOO | installed |
|---|---|---|---|---|---|
| plasma free fraction | 14 | 0.666 | 0.529 | **0.596** | fit |
| Kp,uu brain | 17 | 0.364 | 0.181 | **0.231** | fit, including the efflux term |
| Kp,brain,total | 9 | **0.383** | 0.383 | 0.496 | prior retained |
| hepatic CLint | 9 (4 exact + 5 bounds) | 1.313 | 0.911 | **1.025** | fit |

Two things in that table are worth reading carefully rather than quickly.

**Kp,brain,total keeps its prior.** The fitted scale generalised worse than
the Poulin-Theil theory it would have replaced (0.496 against 0.383), so the
rule discarded it. Before the pKa correction the same fit *was* installed,
with a scale factor of 2.9; correcting the ionisation made the theory good
enough that a free scale factor stopped earning its place. For this row the
honest error of the installed relationship is the prior's 0.383, and it has no
free parameters for the data to flatter, while the LOO column reports the
rejected fit.

**The CLint row's error is large because the row is now honest.** Five of the
nine measured clearances are at or above hepatic blood flow, so the
well-stirred inversion is singular for them. They enter as one-sided lower
bounds on intrinsic clearance rather than being dropped, and the error above
is scored across all nine with bounds counted one-sidedly. The previous
version of this fit excluded them and reported 0.328 over four compounds,
which looked five times better and was measured on a sample selected by the
outcome: the excluded compounds were precisely the fast-cleared ones. Scored
where it can be scored without censoring — predicted against measured
*clearance*, leave-one-compound-out, all nine compounds — censoring cuts RMSE
from 0.63 to 0.34 log units and the bias from −0.45 (a 2.8-fold systematic
under-prediction) to −0.08.

What censoring does not buy is a *structural* clearance model. Every candidate
carrying lipophilicity, or lipophilicity and polar surface area, generalised
worse than an intercept alone, so selection kept the intercept and every
compound is assigned the same intrinsic clearance. The selection is correct
and the resulting model does not discriminate between molecules, which is the
one case in this package where winning on held-out error is not enough to call
a fit useful; it is reported as degenerate rather than quoted as a success. See
the clearance entry in [LIMITATIONS.md](LIMITATIONS.md).

The provenance of whichever relationship is in force travels into the parameter
audit and into every report. `rattus describe` states whether disposition came
from the textbook priors or from a fit, against how many observations, and at
what cross-validated error.

## The direction metric counted "no effect" as an increase

`sign_agrees` was `(pred_fold >= 1.0) == (obs_fold >= 1.0)`, which puts *no
effect* on the same side of the comparison as *an increase*. A model that
predicted a pool would not move at all therefore scored a directional success
against a measured doubling.

It was not a corner case. On the corpus pass that found it, 40 of 217 scored
rows were collecting agreement that way, and the headline figure read **91.5%**
where the dead-banded figure was **70.5%**. The compounds doing it are real
misses with no mechanism behind them at all: MDMA on accumbens dopamine,
venlafaxine on cortical noradrenaline, modafinil, thioperamide on cortical
histamine, THC. Surfacing exactly that is what a direction metric is for.

A value within three per cent of baseline is now read as no effect on either
side of the comparison, and a flat prediction agrees only with a flat
observation. Three per cent is set by the corpus's own null results rather than
chosen: a paper reporting no significant effect is entered here as the number
it printed, so reboxetine's locomotion appears as 0.98 of vehicle and
amphetamine's grip strength as 1.02, and a band below those would read a null
*observation* as a direction -- the same error pointing the other way. The next
effects up are 4%.

Corrected, the two mechanism changes in this session improved direction as well
as magnitude, where the broken metric had shown direction getting worse:

| | drainage split | + windowed reader + turnover-scaled releaser |
|---|---|---|
| median fold error | 2.09x | 1.88x |
| within 2x | 49% | 52% |
| sign, as previously reported | 91.5% | 85.0% |
| sign, three per cent dead band | 70.5% | 75.1% |
| rows predicting no effect at all | 40 | 31 |
| dose-ordering, rho >= 0.5 | 95% | 100% |

The honest direction figure is three quarters, not nine tenths, and the
thirty-one rows the model has nothing to say about are a work list rather than
a rounding error.

## A windowed observation was being read at the end of the run

Every dialysis row states a measurement window, almost always `(0, 120)`
minutes, and `read_dialysis` ignored it: it took the transmitter concentration
at the end of the simulation and compared that with the row. The two are not
the same quantity. For amphetamine in dorsal striatum this model's trajectory
peaks at 12.9-fold twenty-two minutes after dosing -- which is when
microdialysis sees amphetamine peak -- and has fallen to 2.1-fold by two
hours, against a measured 11.5-fold. The reading was wrong by sixfold before
the model had been judged at all.

It was wrong in the direction that made the model look worse, which is why it
survived: an error that flatters nothing attracts no audit. The reader now
takes a statistic over the stated window, rows carry a `window_statistic`
field, and where a row does not state one the peak is used, because a
drug-challenge value reported as percent of baseline is conventionally the
peak effect. The convention is the justification; the score is not. The
alternative in place before was not a window statistic at all.

A suppression is read as a trough rather than as a late rebound, which a plain
maximum would have scored as no effect, and a window the simulation does not
reach is refused rather than answered from whatever the run happened to end
on. All three are asserted in the suite.

## One result in this session was not reproducible, and is discarded

A probe run of cocaine at 10 mg/kg reported peak dopamine fold changes of
5.31x in dorsal striatum, 1.47x in accumbens and 1.00x in cortex. Four later
runs -- two code versions, with and without a preceding amphetamine
simulation in the same process, on fresh and reused organisms -- all agree on
5.39x, 4.86x and 3.54x, to within one per cent. The code path for cocaine is
provably identical across those versions, because cocaine's releasing efficacy
is annotated at zero and the term that changed is multiplied by it.

Three hypotheses were tested and all are false: the runs are bit-deterministic
across repeats; no state leaks between two simulations on one organism, which
was checked directly; and the pool specifications are frozen dataclasses built
fresh per engine, so there is no shared mutable to carry an excursion forward.
The outlier is therefore recorded as unexplained and discarded rather than
rationalised. Nothing here rests on it: the amphetamine comparison that
motivated the change ran first in both probes and reproduced to within two per
cent.

## The run cache had to be able to see a change the audit cannot

`rattus twin` caches its simulations so that a change to the *scoring* can be
measured against identical runs, which is how the comparison in the next
section was made. The cache is keyed on a fingerprint, and that fingerprint
used to hash the parameter audit alone.

That is not sufficient, and the gap is not hypothetical. The depot absorption
routes are written as module-level constants and a changed derivative, none of
it a registered `Param`, so rewriting them altered every intraperitoneal
simulation in the package while leaving the audit byte-identical. The cache was
reused and the scorecard reported the previous model's numbers as the current
model's. Caught here by a result that did not move when a change had visibly
moved the underlying simulation, which is luck rather than process.

A stale cache is the one failure mode of a validation tool that matters,
because it manufactures improvements that never happened, and it does so in
the direction nobody checks. The fingerprint now hashes the source of every
module in the package as well, so any edit invalidates every cached run. A
cache miss costs wall time; a false hit costs a wrong conclusion. A test edits
a module and asserts the fingerprint moves.

## A correct mechanism that made the score worse

Intraperitoneal dosing reused the oral absorption rate constant, which is the
wrong barrier: the peritoneum is a single mesothelial layer over vascularised
serosa, with no mucus, no enterocyte tight junctions and no transit. For
amphetamine the oral constant is 0.28 per hour, so under seven per cent of an
intraperitoneal dose was absorbed by fifteen simulated minutes, and a releasing
dose moved striatal dopamine less than a blocking dose of cocaine. Replacing it
with a serosal rate, capped by perfusion of the depot, puts intraperitoneal
absorption half-lives at 1.5 to 7 minutes.

Scored against the corpus, on 150 simulations each side with nothing else
changed, that correction makes every summary slightly worse:

| | oral constant | serosal constant |
|---|---|---|
| median fold error | 2.20x | 2.26x |
| within 2x | 45% | 44% |
| within 3x | 68% | 66% |
| sign agreement | 92% | 90% |
| dialysis median fold | 2.12x | 2.22x |
| pk median fold | 2.53x | 2.60x |

The change is kept, and the reasoning matters more than the table. A
two-and-a-half-hour absorption half-life for an injected dose is not a
calibration choice that a summary statistic can ratify; it is a wrong barrier,
and the project's rule about rejecting a fit that generalises worse than its
prior is about *fitted relationships*, not about keeping an indefensible
mechanism because something downstream has adapted to it.

What the result does say is where the next defect is. The movement is small --
0.06x on a 2.2x median, one to two points on the fractions -- and it is uniform
in sign, which is what compensation looks like: raising exposure to its correct
level makes a downstream error that was partly hidden by low exposure show
through. The dialysis rows are fold changes and so immune to the plasma
basis problem described below, and they moved too, which places the
compensating error in the transmitter response rather than in the reference
data. It is the releaser magnitude: amphetamine's measured striatal dopamine
rise is about thirteen-fold and the model gives 1.1-fold, while its cortical
rise is 37-fold against a measured single-digit one. One gain cannot be wrong
in both directions, so the next thing to build is a translocation cycle in
which reverse transport saturates, not a re-tuned coefficient.

## An absolute concentration needs to say whether it is total or unbound

This corpus refuses a row that does not state its basis, its window, its
strain and its route, because a number without them cannot be compared with a
simulation. It was missing a fifth: for an absolute plasma concentration,
whether the number is total or unbound. The two differ by the free fraction,
which for the compounds here is five- to twenty-fold.

The `pk.cmax_plasma` rows turn out to be on the wrong side of that. Taking each
row's own dose and the compound's physiology-derived steady-state volume, and
comparing the row with the concentration each interpretation implies, over all
fifteen rows:

| interpretation | median row / implied |
|---|---|
| total plasma | 0.14 |
| unbound plasma | 0.92 |

The reader compares them with total plasma concentration. Under that reading
the rows sit sevenfold low across chemically unrelated compounds; read as
unbound they line up to within eight per cent. The free fraction used in that
arithmetic is fitted against the corpus's own measured `pk.fu_plasma` rows and
cross-validated separately, so the comparison is not circular.

The resolution is *not* to switch the reader to unbound. Choosing whichever
interpretation scores better is the same error as tuning a gain against the
endpoint it is scored on, one level up: it would fit the meaning of the data to
the model. These are hand-entered consensus values tagged `NOMINAL`, their
binding basis was never recorded, and it cannot be recovered from the numbers.
So an absolute concentration row whose binding basis is unstated is reported
out of scope with that reason, exactly as an endpoint with no mechanism is, and
`rattus ingest` is the way to supply rows that state it.

The consequence is measured against the *same 150 simulations*, reused from
cache, so the model is byte-identical on both sides and only the scoring
differs:

| | rows scored as total | rows refused |
|---|---|---|
| pk median fold error | 2.60x | 1.69x |
| pk within 2x | 44% | 53% |
| pk scored / out of scope | 79 / 8 | 64 / 23 |
| dialysis median fold | 2.22x | 2.22x |
| headline median fold | 2.26x | 2.17x |

**None of that is an improvement in the model.** Fifteen uninterpretable
comparisons stopped being counted, the dialysis domain did not move because it
has no absolute-concentration rows, and the organism computes exactly what it
computed before. It is recorded this way round so the number can never be
quoted as progress: a score that rises because a measurement was withdrawn is
a smaller claim than the one it replaced, not a larger one.

## What is not simulated, and is still reported

An endpoint the organism has no mechanism for is reported as out of scope with
the reason, and no simulation is run for it. Nociception is the clearest case:
there are no primary afferents, no dorsal horn and no descending modulation,
so no analgesia endpoint can be derived however long the animal is simulated.
The corpus keeps its 67 nociception rows, `rattus twin` lists them as scope
gaps, and the planner schedules nothing for the groups that contain only
those. Skipping the work must not mean skipping the admission, so both halves
are asserted in the suite.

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
python scripts/run_suite.py                     # same, in bounded-memory chunks
```

A reference case CSV needs: `compound,smiles,dose_mg_per_kg,route,
endpoint_group,endpoint,expected,magnitude,source,note`.
