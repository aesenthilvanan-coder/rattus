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

- compound-wise RMSE ≈ 1.3 pKi over ~530 measurements across 56 targets,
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

### The same defect was still sitting in the occupancy reader

Finding it in one reader was not finding it. `read_occupancy` took the
occupancy table out of the organism's *final state* for another fortnight
after the dialysis reader was fixed, and every occupancy row in this corpus is
measured over a stated window of thirty to ninety minutes after dosing, while
the simulation that serves those rows deliberately runs twenty minutes past
the window so that the exposure rows sharing the same run get their
elimination phase. So the table was read at a time no measurement was ever
made at, on the far side of the drug's decline.

How far: unbound brain concentration averaged over the stated window, against
the value at the end of the run, is 2.70x for haloperidol 0.5 mg/kg sc, 1.84x
for cocaine 10 mg/kg ip, 2.22x for morphine 5 mg/kg sc and 3.69x for
amphetamine 2 mg/kg ip. Occupancy is a saturating function of concentration,
so the bias is downwards on every row that is not already saturated -- again
in the direction that makes the model look worse than it is, which is again
why it survived.

The occupancy of each site the compound reaches is now recorded over the run
and the reader takes a statistic over the row's window. The statistic is the
*mean*, not the peak: an occupancy figure is not a peak effect but what a
receptor's occupancy was when the tissue was taken or the scan acquired, and
the sixty-minute window on these rows is the interval across which the
literature samples rather than a profile any one study measured. The peak
would be the most favourable sampling time, which no study reports.

Over haloperidol's and cocaine's fourteen rows -- a forty-fold dose range at
D2, D1, 5HT2A and DAT -- mean absolute error in occupancy fraction:

| reading | MAE |
|---|---|
| over the window, mean (now) | **0.078** |
| at the end of the run (before) | 0.137 |
| over the window, peak | 0.157 |

Nothing was fitted to produce that. The series is reconstructed from the
recorded state vectors by the receptor engine's own competitive equilibrium,
and the last point of the trajectory is asserted to agree with the final-state
table, so the two routes to the same quantity cannot drift apart.

The generalisable lesson is the one that cost the most time here: **when a
reader is found reading the wrong instant, audit every other reader for it
before doing anything else.** There were two, written months apart by the same
hand, and the second was not looked at when the first was fixed.

### A third and a fourth, and then one shared place for the next one

`read_physiology` and `read_endocrine` were taking the systemic and endocrine
tables out of the final state too. The error there is smaller, and the reason
is itself informative: the cardiorespiratory, thermal and endocrine variables
are slow integrators with time constants of tens of minutes, so their
responses plateau instead of tracking the plasma curve. For haloperidol 0.5
mg/kg sc at a (30, 90) minute window the prolactin rise is 13.99-fold at the
end of the run against 13.55-fold as the window mean, and the temperature
change is -0.385 C against -0.399 C -- a few per cent, not a factor.

For a short-acting compound it is not a few per cent. Amphetamine 2 mg/kg ip
against this corpus's (0, 120) minute window:

| | end of run | window mean | window extremum |
|---|---|---|---|
| heart rate, bpm | -3.3 | -5.8 | -8.8 |
| mean arterial pressure, mmHg | +1.7 | +3.1 | +4.6 |
| core temperature, C | +0.36 | +0.43 | +0.52 |

The physiological readers now take the extremum on the effect's own side of
the vehicle, because the maximal change is what this literature reports, and
the endocrine reader takes the mean, because a hormone row is a concentration
in a sample taken somewhere inside the stated interval. Both defer to a row
that states its own `window_statistic`.

The part that matters more than the three fixes is that the fourth is now
harder to write than the correct version: `core.engine.table_over_history`
evaluates any engine's reported table at every recorded state, so a reader
that needs a window gets one from a shared place rather than from a fourth
hand-rolled trajectory. A run that carries no trajectory -- a cache entry
written before they existed -- still scores off the final state, and the
suite asserts that it does, so a stale cache degrades to the old number
rather than vanishing from the scorecard.

### A fifth, which was not a statistic at all but an interval

`read_locomotion` took each animal's whole-run distance total. An open-field
row states the interval it was scored over -- `(0, 60)` minutes for 184 of the
191 locomotion rows -- and the run goes twenty minutes past it, so the
comparison was an eighty-minute distance against a sixty-minute measurement.

That one does not cancel in the ratio, which is the trap: both animals walk
for the extra twenty minutes, so it looks like a common factor. It is not,
because those twenty minutes are the part of the run where a stimulant's
effect has decayed while the vehicle animal is still walking. A drug that
trebles distance in the scored hour and does nothing in the twenty minutes
after it scores as twofold. Every transient effect was pulled towards unity,
and locomotion is this corpus's largest domain.

`body.distance` is cumulative, so the distance inside an interval is the
difference of the curve at its ends. That is exact rather than a statistic
over a window, and it is the one reader of the four that needed no convention
chosen for it.

### The ethogram, from the bout sequence rather than from a trajectory

The ethogram readers were the last and the worst affected. A behaviour row's
window is the narrowest in the corpus -- `(20, 25)` and `(30, 35)` minutes
appear 29 times between them -- so a run serving one is often ten times the
interval being scored, and head twitch, wet-dog shake, yawn and rearing are
*counts*, which dilute linearly in run length.

Their quantities are accumulated in the discrete state, so there was no
trajectory to difference, which is why they were left until last. The
behavioural process already keeps its own transition sequence, though, and
that answers an interval exactly rather than as a statistic: the time in a
state between two instants is the overlap of the interval with that state's
bouts, and the entries are the transitions into it that fall inside it. An
integrated run carries about 370 transitions over 24 minutes, which is 91 KB
of compressed run -- less than one occupancy table.

Five readers now honour the window, one is exact rather than windowed, and
what is left is listed in LIMITATIONS: the arena, gait, cognition and
catalepsy readers, whose engines produce a summary once rather than a series.

## The first occupancy scorecard, and how much of its error is the model's

With the reader fixed, the occupancy domain could be scored at all. All 115
rows score, none is out of scope, and the run is cheap because occupancy needs
only the molecular resolution: 97 simulations in three wall minutes.

| | |
|---|---|
| observations scored | 115 / 115 |
| median absolute error, occupancy fraction | **0.176** |
| mean absolute error | 0.194 |
| within 0.10 | 30% |
| median Spearman within a dose series | **1.00** |
| series with rho >= 0.5 | 100% |

The one figure this domain used to report was a sign agreement of 76%, and it
was not a sign of anything: it recorded whether the prediction and the
measurement both put more than half the receptors under the drug, and it was
pooled into a headline line called "direction agreement". It has been
removed. An absolute occupancy has no direction of effect, and the error
above is the quantity that was missing.

The dose ordering is perfect in every series, over ranges as wide as forty
fold. The shape of the dose-occupancy curve is therefore right and the error
is in where it sits on the dose axis, which is a statement about exposure and
affinity rather than about the receptor model.

### How much of that 0.176 could any model remove?

`scripts/occupancy_floor.py` answers this without fitting anything into the
model. Rows that share a compound, a dose and a route differ only in the
target, so on the competitive model they all read one free concentration.
Estimating that concentration per group and throwing it away leaves the error
that no exposure model can remove -- affinity error, or disagreement between
the studies the rows came from.

Over the 31 rows that have a partner at their own dose, the best achievable
mean absolute error is **0.112**, and only 45% of them can be brought inside
0.10 even then. The twin's mean error on those same 31 rows is **0.189**, so
the comparison is like for like: about four tenths of the error is reachable
by the exposure chain and the rest is not reachable at all without better
affinity measurements or less heterogeneous rows. (Across all 115 rows the
twin's mean is 0.194, so the rows with partners are not an unusually hard
subset.)

The residuals at that best-fit concentration are not random, either:

| target | rows | mean signed residual |
|---|---|---|
| NET | 2 | +0.183 |
| H1 | 4 | +0.170 |
| M1 | 2 | +0.163 |
| DAT | 2 | -0.169 |
| D2 | 10 | -0.114 |
| 5HT2A | 7 | +0.045 |
| D1 | 4 | -0.033 |

Every D2 residual has the same sign across four antipsychotics, and so does
every H1 and M1 one, in the opposite direction. A single free concentration
cannot reproduce clozapine's measured D2, H1 and M1 occupancies at one dose
whatever it is: the three rows imply concentrations of 37.7, 2.0 and -- from
the 10 mg/kg M1 row -- 15.4 nM, a nineteenfold spread within one animal.
Endogenous competition is not the explanation and was checked rather than
assumed: at every one of these sites the model's endogenous occupancy is below
0.013 and available-receptor fraction above 0.97, so the competitive
denominator is doing nothing.

That leaves the relative affinities and the rows themselves, and these rows
are hand-entered consensus across heterogeneous assays, which is exactly the
class of row the corpus marks `NOMINAL` for. **The honest conclusion is that
the occupancy domain is now accurate to about twice its own data's internal
consistency, and that closing the remaining half needs measurements, not
mechanism.** Ingesting primary occupancy data is on the work list for that
reason.

### Where the exposure chain is right, and where it is not

The same machinery gives a per-compound audit of the exposure chain that does
not depend on any behavioural endpoint. Given a measured affinity and a
measured occupancy, the row implies the free concentration the animal had;
the model predicts one. The ratio, over the row's own window:

| compound | target | model / implied |
|---|---|---|
| haloperidol | D2 (6 doses, 40-fold) | **1.0** |
| haloperidol | D1 | 0.9 - 1.2 |
| GBR-12909 | DAT | 0.8 - 1.2 |
| aripiprazole | D2 | 0.8 - 1.5 |
| amisulpride | D2 | 1.5 - 3.4 |
| cocaine | DAT | 1.6 - 1.9 |
| clozapine | D2 | 2.0 - 3.8 |
| methylphenidate | DAT | 3.3 - 6.2 |
| 8-OH-DPAT | 5HT1A | 2.9 - 3.9 |
| chlorpromazine | D2 | 5.2 - 7.6 |
| SCH-23390 | D1 | 6.2 - 7.3 |
| atomoxetine | NET | 8.8 - 11 |
| clozapine | M1 | 14 - 20 |
| fluoxetine | SERT | 28 - 35 |
| clozapine | H1 | 49 - 55 |
| morphine | MOR | 81 |
| citalopram | SERT | 94 - 185 |
| amphetamine | DAT | 0.3 |
| modafinil | DAT | 0.3 |
| eticlopride | D2 | 0.2 - 0.3 |
| fentanyl | MOR | 0.4 - 0.5 |

Haloperidol's ratio is 1.0 at every one of six doses spanning forty fold,
which is the strongest single piece of evidence in this document that the
exposure chain is not systematically broken: dose to plasma to unbound brain
to occupancy, with nothing fitted to occupancy, lands on the measurement.

The compounds where it fails are informative rather than uniform, and the
failures split:

* **Within one compound, across targets.** Clozapine's ratio runs 2 at D2 and
  50 at H1. One animal has one free concentration, so that spread is not
  exposure at all; it is the relative-affinity inconsistency above.
* **The SSRIs, by a factor of 30 to 180.** Citalopram's implied free brain
  concentration at 1 mg/kg is 0.64 nM and the model says 60; fluoxetine's is
  1.08 nM against the model's 29.9. Part of that is checkable against the
  corpus's own disposition rows rather than against a judgement: fluoxetine's
  measured unbound plasma fraction is 0.015 and the model predicts 0.05, and
  its measured Kp,uu is 0.55 against a predicted 0.89. Those two alone are a
  factor of five of the thirty, and they are *predictions of quantities the
  corpus has measured* -- the structure-to-disposition regressions, whose
  leave-one-out errors are 0.60 and 0.23 log units, being wrong in the same
  direction at once.

  What the remaining sixfold is cannot be settled from inside the model.
  Citalopram has no measured clearance or fu row here at all, so its plasma
  arm is unverified; active efflux at the barrier is documented for this
  class and would sit in Kp,uu; and the corpus's own Kp,uu row for fluoxetine
  (0.55) is itself in tension with its occupancy rows, which imply something
  nearer 0.02. `scripts/exposure_audit.py` is written to settle the first part
  of that -- it supplies the corpus's measured disposition values in place of
  the predictions and reports what the occupancy error does -- and the tension
  in the second part is a data question, not a modelling one.
* **Morphine at MOR, by 81 fold.** This one is not a defect. The nociception
  engine already carries a `functional_affinity_shift` of 100, fitted on tail
  flick, on the argument that a displacement assay reports affinity for the
  high-affinity G-protein-coupled state while a Gi agonist's functional
  potency sits one to two orders above its Ki. The occupancy corpus recovers
  the same factor from a completely different measurement, which is the first
  independent support that assumption has had. It is also what would be
  expected to be absent for an antagonist, and haloperidol's D2 ratio of 1.0
  is exactly that control.

None of these ratios has been used to change a parameter. They are recorded
here as the measurement that the exposure work has to answer to.

## Which lipophilicity scale plasma protein binding runs on

The unbound plasma fraction is the largest of the four disposition errors and
it multiplies into every exposure the organism computes, so the occupancy
audit above put it first on the list. Two things were wrong with it.

The first was an inconsistency rather than an error of judgement. The acid
slope has always been *fitted* against logP -- for the stated reason that
albumin binds the anion of an acidic drug, so for an acid with a pKa of four
the distribution coefficient at pH 7.4 sits three log units below the
partition coefficient and carries almost no information about how hard it
binds -- and the engine *applied* it to logD(7.4). The corpus holds one acid,
so the acid class keeps its prior and the fitted coefficient was never
installed, which is why the mismatch survived: it could not express itself.

The second is the same argument with the sign reversed, and it had not been
made. Alpha-1-acid glycoprotein binds the *cation* of a basic drug. If that
matters, a base's binding should track its partition coefficient rather than
its distribution coefficient too, and that is a testable claim rather than a
preference. Both scales are now separate coefficients offered to the model
selector, of which at most one per class is installed, and the
leave-one-compound-out error decides:

| model for the 13 basic compounds | LOO, log-odds units |
|---|---|
| intercept only | 0.815 |
| intercept + logD(7.4) (installed before) | 0.596 |
| intercept + **logP** (installed now) | **0.536** |
| intercept + logD + ionised fraction | 0.525 |
| intercept + logD + TPSA | 0.644 |
| intercept + logD + molecular weight | 0.580 |
| intercept + logD + aromatic rings | 0.637 |

The ionised-fraction model is marginally better still and was not taken: a
base's ionised fraction and the gap between its two lipophilicity scales are
the same quantity written twice, so that model is the logP one with a
redundant degree of freedom, and on thirteen compounds the parsimonious form
is the one to install. Held-out predictions move where the audit said they
should: fluoxetine, whose measured unbound fraction is 0.015 and whose
exposure error the occupancy audit traced to exactly this, goes from a
held-out 0.156 to 0.044.

**And it does almost nothing to the occupancy score: mean absolute error
0.1939 to 0.1916 over the same 115 rows.** That is worth stating plainly
rather than leaving to be inferred, because it is the useful part of the
result. The compounds whose occupancy is most wrong are wrong by thirty to a
hundred and eighty fold in free concentration, and they sit on the saturated
arm of the binding curve, where dividing the concentration by two or three
moves the occupancy by a few hundredths. The unbound fraction was the largest
*disposition* error and it is not where the occupancy error lives. Kp,uu for
the efflux substrates is the next candidate, and the audit says what it would
have to be worth.

## The inert-compound refusal was not reaching any real scorecard

The applicability-domain refusal described above -- a pharmacodynamic row is
out of scope when the affinity model declined every target for the structure,
because stillness from a compound the organism never saw is not a prediction
of no effect -- was implemented by reading the run's interaction list.

The interaction list was not one of the fields the run compressor keeps, and
**every run that reaches a reader in a real scorecard has been through the
compressor**: a worker returns a compressed run, and so does the cache. So
`getattr(treated, "interactions", None)` returned `None`, the refusal returned
early, and the rows were scored against the stillness again -- the exact
failure the refusal was written to stop. It fired only in an uncompressed
in-process run, which is what the unit test for it used, so the test passed
while the mechanism did nothing.

It was found by a different test failing: the one that asserts the scorecard
reports its scope gaps with reasons could not find the reason text any more.
A test of the *reported consequence* caught what the test of the mechanism
could not.

The list now travels, carrying only the fields a reader uses, and the new
test exercises the refusal through `_compress_part` rather than through a
hand-built stand-in. The lesson for this codebase specifically: a reader is
never handed a `SimulationResult`, it is handed a compressed dict, so
anything a reader reads has to be asserted *through the compressor*.

## A structural rule for receptor efficacy was tested and does not work yet

The roadmap's largest open item is that functional efficacy is still inferred
from the annotated activity of chemical neighbours, which is interpolation on
the training manifold and fails exactly where a novel molecule matters. The
transporter case was lifted out of that by a pharmacophore rule, so the
question is whether the same can be done for the aminergic receptors, which
carry 235 of the model's 441 efficacy annotations.

The hypothesis is the classical message-address one: an agonist has to carry
the endogenous ligand's pharmacophore, and an antagonist typically adds bulk
that occupies the site without activating it. On this corpus the group
difference is real and sizeable. Over 103 annotations at aminergic receptors
whose endogenous ligand this model represents:

| | similarity to endogenous ligand | molecular weight | excess over endogenous | aromatic rings |
|---|---|---|---|---|
| agonists (τ > 0.5) | 0.342 | 249 | +88 | 1.44 |
| antagonists (\|τ\| ≤ 0.1) | 0.071 | 340 | +188 | 1.95 |
| Cohen's *d* | **+1.04** | −1.19 | **−1.32** | −0.86 |

**The rule that follows from it does not survive being held out.** A
two-threshold classifier on similarity-to-endogenous and excess molecular
weight scores 87.4 per cent in sample. Compound-wise -- every annotation for a
compound held out together, which is the only honest split when the feature is
itself a similarity -- it scores **78.6 per cent against a majority-class
baseline of 73.8**. Nine points of the in-sample figure were the two
thresholds fitting 51 compounds.

The confusion matrix says what the five points are worth, and it is not what
the accuracy suggests: 72 of 76 antagonist annotations correct against 9 of 27
agonist ones. The rule is 95 per cent specific and 33 per cent sensitive -- it
recognises that something is *not* an agonist and cannot recognise that
something is. That makes it close to worthless here, because the fallback it
would replace already behaves that way: where neighbours are too far the
engine returns a transducer ratio of zero with the efficacy explicitly marked
as not inferred, and a one-sided rule confirming antagonism adds a claim
without adding information.

It is not implemented, for that reason. The binding constraint is the agonist
class: 18 distinct agonist compounds against 39 antagonists, which cannot
support a classifier whatever features are chosen. This is a data problem and
not an effort problem, which is worth knowing before anyone spends a week on
it, and the three features above are worth keeping because they are the right
features -- they simply need an order of magnitude more annotated agonists
behind them.

## The regional ordering error and the gain spread are one defect, not two

Worth settling, because they were being tracked as separate problems. With one
global releasing gain the model puts cortical dopamine above striatal, 8.75-fold
against 6.85, where the corpus has 8.8 against 11.5. Replacing that one gain
with the value each pool separately implies reproduces all four measurements by
construction -- so there is no independent ordering defect to find. The whole
of it is that the four pools imply four different gains, 4.87 and 5.92 in the
two dense terminal fields against 2.72 and 2.43 in the two sparse ones.

That reduces the open question to something sharp: is there a physical quantity
the implied gains track? If so it is a mechanism. If not, a per-region gain is
a fitted coefficient per pool, which is four fitted numbers where there is now
one, and would buy accuracy at the cost of the only thing that makes the
accuracy mean anything.

Each candidate normalised to dorsal striatum, against the normalised gain
actually needed, with `spread` the max-over-min of candidate ÷ needed -- 1.00
would explain the regional difference exactly:

| candidate | striatum | accumbens | cortex | cortical NA | spread |
|---|---|---|---|---|---|
| **needed** | 1.000 | 1.216 | 0.559 | 0.499 | -- |
| one global gain (current) | 1.000 | 1.000 | 1.000 | 1.000 | **2.44** |
| tissue content | 1.000 | 0.499 | 0.015 | 0.027 | 37.2 |
| carrier Vmax | 1.000 | 0.700 | 0.030 | 0.075 | 18.6 |
| resting turnover | 1.000 | 0.566 | 0.003 | 0.016 | 205.9 |
| tissue content / basal | 1.000 | 0.624 | 0.188 | 0.136 | 3.68 |
| √(content / basal) | 1.000 | 0.790 | 0.433 | 0.368 | 1.54 |

Three of the five candidates are worse than having no regional term at all.
The one that improves on it is a *square root* of a ratio whose first power
over-predicts the spread by a factor of two, which is the signature of an
exponent fitted to four points rather than of a mechanism, and it is not
implemented for that reason.

The mechanism that would do this honestly is a translocation cycle in which
reverse transport saturates against the cytosolic concentration, since a
saturating term is larger in a field that is closer to saturation. It is not
implemented either, and the reason is that the arithmetic does not support it:
cytosolic concentration is tissue content per unit terminal volume, and a
sparse field has proportionally less of both, so the quotient is roughly
regionally invariant and the term it would contribute is flat. Dopamine content
per gram differs 65-fold between dorsal striatum and cortex, and so does
terminal density.

So the residual is recorded with its size, 2.44-fold, and with what has been
ruled out, rather than removed. What would settle it is a releaser dose-response
in a single region at several doses, which separates a gain from a saturation,
and the corpus has one dose per region.

## The model was not reproducible between processes

A probe run of cocaine at 10 mg/kg reported peak dopamine fold changes of
5.31x in dorsal striatum, 1.47x in accumbens and 1.00x in cortex, where four
later runs all agreed on about 4.9x, 4.5x and 3.2x. The previous version of
this section recorded that as unexplained and discarded it, having tested
three hypotheses and found all three false: the runs were bit-deterministic
across repeats, no state leaked between two simulations on one organism, and
the pool specifications were frozen dataclasses rebuilt per engine.

All three tests were sound and all three were run **inside one process**. The
divergence lives between processes, and it reproduced on demand once looked
for there: two identical cocaine runs, same code, same seed, separate
processes, gave peak accumbens dopamine of 4.48-fold and 1.33-fold.

`morgan_fingerprint` built its circular fingerprint with Python's built-in
`hash`, applied to tuples containing atom symbols. Python salts string hashing
with a seed drawn per process. So the fingerprint bits differed between runs,
and everything downstream of molecular similarity differed with them: every
Tanimoto coefficient, every Gaussian-process kernel entry, every predicted
affinity, and the applicability gate that decides whether a target is
assessable at all. Cocaine's predicted serotonin-transporter pKi moved between
6.796 and 6.822 depending on which process asked.

Four hundredths of a log unit is a four per cent change in a dissociation
constant, which is far inside this model's stated affinity error of 0.78 to
1.36 pKi units and ought to be irrelevant. It was not, because a transmitter
pool near a sensitive operating point amplifies it: the same four per cent
produced a threefold difference in the answer. That is worth stating on its
own, independently of the bug — a quantity this model reports can be far more
sensitive to an input than that input's own uncertainty suggests, and the
ensemble machinery is the only thing that will show it.

Bisecting it is the part worth keeping. Descriptors were identical across hash
seeds -- pKa, polar surface area, calibrated logP, all bit-for-bit -- while
predicted affinities were not, which put the fault after the descriptors and
before the prediction. Training-row order and fitted hyperparameters were
identical while the log marginal likelihood was not, which put it in the
kernel's inputs rather than its fitting. That leaves the fingerprints, and
they differed.

The fix is a `stable_hash32` built on `blake2b`, which is stable across Python
versions as well as across processes, and the same fix applies to the compound
identifier, which had the same defect and appeared in run reports and cache
keys. Fingerprints and predicted affinities are now bit-identical across hash
seeds, and three full simulations agree to every digit.

The test for it has to cross a process boundary with a different salt, because
that is the only place the bug was ever visible: an in-process assertion
passes against the broken code, which is exactly why this survived a session
that went looking for it.

**What this costs the earlier numbers.** Every scorecard figure recorded before
this fix was computed with one arbitrary sample from a distribution of
fingerprints, so those numbers are not wrong so much as not well defined.
Anything in this document from before it should be read as approximate until
rescored.

## A mechanism that was going to be built, and was refuted by its own budget

The cortical dopamine response has been threefold high since reverse transport
was rescaled, and the explanation on the work list was a finite cytosolic
store: reverse transport drawing on a pool that depletes, which would cap a
sparse cortical terminal field sooner than a dense striatal one. It is a real
mechanism, it is missing from this model, and it is not the explanation. The
flux budget says so before any code is written.

A store is described by three measured numbers per terminal field: its tissue
content, its turnover, and the export the releaser demands of it. Content is
regional HPLC — about 65 nmol/g of dopamine in the dorsal striatum, 33 in the
accumbens, and about 1 in the prefrontal cortex, which is the sixty-five-fold
difference the hypothesis was leaning on. Turnover is the α-methyl-p-tyrosine
disappearance rate, 16 to 23 nmol/g per hour in the striatum, about 0.3 of the
content per hour. The export demand is this model's own efflux at the peak of
a 2 mg/kg intraperitoneal run, converted to tissue units through an
extracellular volume fraction of 0.2.

The store level those three imply, at the peak, for one loss fraction applied
to every pool — one mechanism means one number:

| non-recaptured fraction | striatum | accumbens | cortex | cortical NA |
|---|---|---|---|---|
| 0.002 | 0.97 | 0.96 | 0.99 | 0.97 |
| 0.01 | 0.86 | 0.84 | 0.95 | 0.85 |
| 0.05 | 0.54 | 0.52 | 0.79 | 0.53 |
| 0.12 | 0.33 | 0.31 | 0.60 | 0.32 |

The cortical column is the *least* depleted at every loss fraction, not the
most. The content ratio runs 65-fold the striatum's way, but the efflux demand
ratio runs 369-fold the same way, because a sparse terminal field has
proportionally even less carrier capacity than it has transmitter. Demand per
unit store is therefore *lower* in the cortex, and a finite store damps the
striatum harder than the cortex — the opposite of the ordering it was invoked
to explain.

There is also a measurement that closes the door independently. At 2 mg/kg and
below, amphetamine does not deplete striatal tissue dopamine; the content
rises slightly, because inhibition of tyrosine hydroxylase by its own product
is relieved. Only above about 2.5 mg/kg does tissue content fall. So the
striatal column has to sit near 1.0, which forces the loss fraction to the top
row of that table, where no pool is damped at all.

The store was built anyway, and it does a different job well. What bounds a
releaser is not which terminal field runs out first but that any of them can:
with reverse transport driven from its measured concentration-response rather
than from binding occupancy, the drive saturates, and without a store the only
thing left setting the magnitude is a gain. The store's own balance -- measured
content, measured turnover, synthesis rising as the store falls -- is what
makes the response peak and then decay, and it puts that peak at nineteen to
twenty minutes after an intraperitoneal dose against a measured twenty to
thirty, which nothing was fitted to. At 2 mg/kg it draws the striatal store
down by thirteen per cent and the accumbens store by thirteen, which is
consistent with the measurement that tissue content is not significantly
depleted at that dose and is the check that the mechanism is not simply
absorbing the error it was added to bound.

What the budget *did* decide is every pool's non-carrier share, and it
overruled the published figure to do it. COMT is reported to carry about 60
per cent of dopamine turnover in the frontal cortex against about 15 per cent
in the striatum, and about half of basal prefrontal dopamine clearance. A
first-order route is the only clearance term that keeps scaling once the
carrier saturates, so those shares have to be affordable at an elevated
concentration, and they are not: at a fivefold rise with no more than a fifth
of the store drawn down, the largest share each pool can pay for is 0.020 in
dorsal striatum, 0.018 in accumbens, 0.113 for cortical dopamine and 0.017 for
cortical noradrenaline. Each is set at that bound. The regional asymmetry the
COMT measurement establishes survives -- the cortex's share is still six times
the striatum's, and that is what the cortical response being *smaller* than the
striatal one rests on -- but the absolute figures come from a mass balance over
two measured quantities rather than from a secondary citation, which is the
stronger of the two sources.

## The one place a gain is now fitted, and what still tests it

`releaser_turnover_gain` is fitted, to four microdialysis fold changes, and
that has to be said first because this model's own rule is not to tune a gain
against the endpoint it is then scored on. The dialysis *magnitude* domain is
calibration for this parameter and not a test of it. Locomotion, stereotypy,
receptor occupancy and every pharmacokinetic row remain held out, as does the
dialysis selectivity between transmitters and the dose-ordering within a
series.

What justifies fitting it is that one scalar can fit those four at all, which
it could not before. Driving reverse transport from each compound's measured
release EC50 instead of from its binding occupancy, the gain that each pool
separately implies at 2 mg/kg of amphetamine is:

| pool | implied gain, release-driven | implied gain, occupancy-driven |
|---|---|---|
| dopamine, dorsal striatum | 4.87 | 13.4 |
| dopamine, accumbens | 5.92 | 16.3 |
| dopamine, cortex | 2.72 | 4.2 |
| noradrenaline, cortex | 2.43 | 3.7 |

A 2.4-fold spread against a 4.4-fold one, across pools whose resting
concentrations differ 25-fold and whose clearance capacities differ 33-fold.
The right-hand column is also ordered the wrong way round: it demands a
*larger* gain in the striatum than in the cortex, which is the same statement
as the model predicting a larger cortical fold change than a striatal one,
which is what it did. No single number fits that column, and the previous value
of 20 did not: it sat between the two halves and reproduced neither.

The collapse from the right column to the left came entirely from release
assays in rat synaptosomes -- 24.8 nM for dopamine, 7.2 nM for noradrenaline,
1765 nM for serotonin -- and no dialysis row was used to obtain it. The gain is
the geometric mean of the left column, 3.7. What the residual spread buys is
a known error rather than a hidden one: at this value the two dense terminal
fields come out about twice too low and the two sparse ones land within two per
cent.

| pool | before | now | measured |
|---|---|---|---|
| dopamine, dorsal striatum | 12.9x | 6.74x | 11.5x |
| dopamine, accumbens | 12.4x | 6.51x | 13.5x |
| dopamine, cortex | 26.1x | 8.68x | 8.8x |
| noradrenaline, cortex | 31.2x | 9.63x | 9.4x |

The geometric-mean fold error over the four falls from 1.86x to 1.37x and
the time to peak moves from twenty-two minutes to twenty-one -- against a
measured twenty to thirty, with nothing fitted to it.

The regional ordering is **not** fixed, and an earlier draft of this section
said it was. Cortical dopamine still comes out above striatal, 8.68-fold
against 6.81, where the corpus has 8.8 against 11.5. What changed is the size
of that error: the cortex-to-striatum ratio was 2.02 and is now 1.27, against
a measured 0.77. The direction of the residual is understood and is not a free
parameter -- amphetamine releases about three times more potently at the
noradrenaline transporter than at the dopamine transporter, that carrier is
what clears cortical dopamine, and making the cortical pool six times less
carrier-dependent damps the consequence without reversing it. Something else
is still missing on the cortical side.

The value also sits below the in vitro superfusion range of ten to forty times
basal efflux that the old value of 20 was taken from, and that tension is
recorded rather than resolved. A superfusion chamber has neither an intact
clearance capacity nor an autoreceptor brake, so its fold efflux and this gain
are not the same quantity. Reading them as interchangeable is what let 20
stand for as long as it did.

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

> **These figures predate both the releaser rework and the
> reproducibility fix below, and are kept for the comparison they were
> made for rather than as a current statement. Every one of them was
> computed from one arbitrary sample of a fingerprint distribution, so
> they are not well defined to the precision printed. No scorecard has
> been taken since.**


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
the reason, and no simulation is run for it. The register of such domains is
now empty, and it was emptied the only way that counts: nociception was the
one entry, and the pathway was built rather than the entry reworded.

What that took was not an analgesia gain. An analgesia assay is not one assay,
and three dissociations are the content of the literature:

| | naive thermal | inflamed | nerve injury |
|---|---|---|---|
| morphine | works | works | works |
| ibuprofen | **nothing** | works | little |
| gabapentin | **nothing** | little | **works** |

A single gain reproduces none of that, so the preparation is part of the
simulation: the organism is naive, inflamed or nerve-injured, each vehicle
animal is run in the same preparation as its treated counterpart, and the
preparation is part of the run cache key. Scoring a nerve-injured animal
against a naive control would read the injury as a drug effect, in the
direction that makes every analgesic look stronger than it is.

The dissociations then fall out of mechanism rather than being asserted.
Prostaglandin enters as a *rise* above resting, so with no sensitisation there
is nothing for a cyclooxygenase inhibitor to remove and it cannot move a naive
threshold: ibuprofen comes out at 1.00 naive and 1.69 inflamed. The
alpha-2-delta term is gated on sensitisation, because the subunit it binds is
upregulated in an injured ganglion and barely present otherwise: gabapentin
comes out at 1.00 naive and 2.22 after nerve injury. Descending monoaminergic
inhibition is read from the spinal noradrenaline and serotonin the transmitter
engine already integrates, so a reuptake inhibitor becomes an analgesic in the
neuropathic preparation with nothing entered for it.

### The occupancy that could not have a dose-response

Getting there needed one thing that was not obvious, and it is worth recording
because the symptom pointed somewhere else entirely. The first working version
predicted morphine at the assay ceiling at every dose in the corpus, and no
gain fixed it, because the problem was the shape and not the scale.

On this model's own exposure and affinity -- an unbound brain concentration
near 170 nM after 1 mg/kg against a mu binding constant of 2.6 nM -- receptor
occupancy is 98 per cent at the *lowest* dose the corpus uses and 99 at the
highest. Nothing computed from that occupancy can be graded, while the
measured tail-flick effect runs from 1.25-fold to 3.4 over the same range.
Neither the exposure nor the affinity is wrong; both are close to
measurement. What was wrong was treating a binding constant as a functional
one. A displacement assay reports affinity for the high-affinity,
G-protein-coupled state, and a functional EC50 for a Gi-coupled agonist sits
one to two orders above the Ki for the same ligand at the same receptor. A
circuit effect follows the functional constant.

With one global shift of a hundredfold, applied to every modulator this engine
reads and to none of the occupancy predictions elsewhere:

| morphine, mg/kg ip | tail flick, model | measured | hot plate, model | measured |
|---|---|---|---|---|
| 1 | 1.24 | 1.25 | 1.18 | -- |
| 2.5 | 1.56 | 1.8 | 1.39 | 1.5 |
| 5 | 2.02 | 2.6 | 1.64 | 2.2 |
| 10 | 2.75 | 3.4 | 1.96 | -- |

Two of the gains here are fitted, to the tail-flick series, so the analgesia
magnitude domain is calibration for them and not a test of them -- the same
discipline the releaser gain is held to. What stays a test is everything those
two numbers cannot absorb: the shape across four doses, the ordering of tail
flick against hot plate, an antagonist doing nothing, and the three
dissociations above. The functional shift is the weakest assumption in the
engine and is flagged as such; what would overturn it is a measured occupancy
and a measured effect at the same dose for any one of these ligands.

Three other things the pathway has to get right, and does. A reflex is never
abolished, so a residual fraction of the afferent barrage always transmits:
without it the model predicts an infinite withdrawal latency, which is not a
large number but a different kind of statement. The assay's cut-off belongs to
the apparatus and lives in the reader, not the animal -- a tail-flick lamp
stops at ten seconds, so every value in the corpus is censored, and comparing
an uncensored prediction against a censored observation would score the
ceiling as model error. And the dorsal-horn drives are state rather than
algebraic, because each row states a measurement window and a window statistic
needs a trajectory; reading the end of the run instead is the error that made
the dialysis reader wrong by sixfold.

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

## The occupancy error splits into a systematic exposure bias and a 44x affinity spread

`scripts/occupancy_decompose.py` had never run: it was killed by the solver
leak every time. With the leak fixed it fits

    log10(model Cu / occupancy-implied Cu) = a[compound] + b[target]

over 112 usable rows, 30 compounds and 10 targets, with the target effects
constrained to average zero -- a convention, so only the *spread* of `b` is a
finding, not its level. Residual RMSE is **0.113 log10 units against 0.695
unexplained**, so two effects account for most of the structure: the error
really does decompose into something belonging to compounds and something
belonging to targets.

**Exposure: the model thinks the animal had more free drug than the occupancy
allows, for 27 of 30 compounds.** Not scatter -- a near-universal bias, median
about 5x:

| | model Cu / implied Cu |
|---|---|
| morphine | 64.7x |
| chlorpromazine, sulpiride, SCH-23390, clozapine | 13-21x |
| citalopram, methylphenidate, amisulpride | 12-13x |
| haloperidol, olanzapine, atomoxetine | 4.0-4.4x |
| fluoxetine, risperidone | 2.9-3.1x |
| amphetamine, ritanserin, fentanyl | 0.3-0.8x (the only three below 1) |

**Affinity: a 44x spread in apparent in vivo potency**, SERT at 10.2x against
D2 at 0.23x, with DAT 0.33x and D1 0.36x. A target reading above 1 has a KD
too strong for what the occupancies imply.

### D2 is right by cancellation, which is why it looked healthy

The two effects multiply, and for the compound the corpus treats as its
reference they very nearly cancel:

    haloperidol at D2:  4.22x exposure  x  0.23x affinity  =  0.97x

So haloperidol's D2 series -- six doses, the series the corpus calls "the
cleanest possible test of the disposition model" -- is reproduced by a fourfold
exposure over-estimate meeting a fourfold affinity under-estimate. The
agreement is real and the mechanism behind it is not. This is exactly the
failure the occupancy corpus was introduced to catch ("a model can match a
behavioural curve with the wrong occupancy and a compensating gain"), and it
was invisible for as long as the decomposition could not run.

For the SSRIs the same two errors compound instead of cancelling --
fluoxetine 3.09x x SERT 10.21x = 31x -- which is why the four worst scored
observations in the whole corpus are SSRI SERT occupancies.

**Nothing here has been fitted into the model.** Both numbers are needed
before either can be acted on: correcting exposure alone would break the D2
series that currently looks right.

## Where the exposure bias is, and is not

Predicted against the corpus's own measured rows, with no simulation
(`scripts/kpuu_check` in the session scratchpad; the disposition model only):

| quantity | n | geometric mean predicted/measured | spread (log10) | within 2x |
|---|---|---|---|---|
| Kp,uu brain | 17 | **1.00x** | 0.181 | 88% |
| fu plasma | 14 | 1.45x | 0.536 | 57% |
| systemic clearance | 9 | 0.79x | 0.314 | 44% |

**Brain penetration is not the problem.** Kp,uu is unbiased and 88% of it
lands within twofold, which is as good as the measurement. The worst single
miss is haloperidol at 0.33x.

**The free fraction is predicted poorly** -- a 3.4x spread, and valproate is
48x out (predicted 0.969 against a measured 0.02, an acid the model treats as
essentially unbound) -- but it is *overridden* by `FU_PLASMA_REFERENCE` for the
fifteen compounds that have an entry, so it cannot explain the bias for those.

**Clearance is under-predicted**, which raises exposure directly: 0.47x for
haloperidol, 0.39x for clozapine, 0.31x for cocaine, 0.43x for ketamine, with
only 44% within twofold. This is a genuine contributor.

It is not the whole story. Haloperidol's clearance miss (2.1x too little
clearance, so about 2.1x too much plasma exposure) meeting its Kp,uu miss (3x
too little brain penetration, pushing brain exposure the other way) nets to
below 1x, against the 4.22x the decomposition attributes to it. So a further
contributor to the exposure term remains unidentified -- candidates are the
absorption model at the subcutaneous route, the window statistic over which Cu
is averaged, and the difference between the panel KD and the shifted
functional affinity the decomposition reads. That is the next thing to chase,
and it is now chaseable.

## The corpus mostly predicts its own occupancy rows, and where it does not is informative

`scripts/corpus_selfcheck.py` (new) uses no model at all:

    Cu,brain = Cmax_plasma * (dose / dose_at_Cmax) * fu_plasma * Kp,uu
    occupancy = Cu,brain / (Cu,brain + KD)

Occupancy, Cmax, fu and Kp,uu are four separately entered measurement
families, so where they agree across a dose range the corpus is triangulated.
Mean signed error in occupancy units over 59 testable rows:

| compound | mean error | rows | |
|---|---|---|---|
| cocaine | +0.00 | 4 | |
| haloperidol | -0.04 | 10 | |
| fluoxetine | +0.07 | 4 | |
| clozapine | +0.10 | 14 | |
| risperidone | -0.23 | 7 | the corpus contradicts itself |
| sulpiride | +0.30 | 4 | the corpus contradicts itself |
| olanzapine | -0.33 | 8 | the corpus contradicts itself |
| morphine | +0.44 | 3 | the corpus contradicts itself |

Cocaine reproduces to two decimal places across four doses and haloperidol
across six, so the arithmetic is sound where the rows are right. Four
compounds over-determine themselves and one of their own rows must be wrong --
which matters more than a model error, because every model is scored against
them. Risperidone's under-prediction has an obvious candidate in its
equipotent metabolite, which the chain ignores by construction; the other
three do not.

**This is the strongest evidence available on the disputed fluoxetine fu.**
With the corpus's own fu of 0.015, its Cmax and Kp,uu rows reproduce its SERT
occupancy curve across a twentyfold dose range (0.35/0.42, 0.68/0.78,
0.82/0.88, 0.90/0.94). With the 0.05 the simulation actually uses, they do
not. Three measurement families independent of the occupancy rows cohere only
at the lower value.

It is still not sufficient, and the reason is worth stating: the chain
constrains the **product** `fu * Kp,uu * Cmax`, not `fu` alone. The model's
product is high by about 5x (fu 3.3x, Kp,uu 1.6x), and the product is what the
occupancy curve validates. So the finding is that the model's free-drug
product for fluoxetine is wrong by about fivefold -- not yet that `fu` is the
factor at fault. Settling that needs one factor measured independently, and
human protein binding (about 94% bound, fu about 0.06) points the other way,
which is why no number has been changed.

### The decomposition's inversion was checked, because the result rests on it

`occupancy_decompose.py` recovers the implied free concentration by inverting a
simple Langmuir, `implied = KD * occ / (1 - occ)`. The model does not use that
equation: it solves competitive equilibrium against endogenous tone with finite
receptor availability, `od = av * b / (1 + a + b)`. If tone or availability
were material, the per-target term would absorb them and could not be read as
affinity at all -- so the whole "44x affinity spread" would be an artefact.

Inverting the model's own equation instead gives a correction of
`(1 + a)(1 - od)/(av - od)`. Measured on real runs over 38 striatal and
cortical sites with occupancy between 0.01 and 0.99, that correction has a
median of **1.007x** and a maximum of 1.375x, and at the two targets that
drive the result it is 1.082x (D2, dorsal striatum) and 1.059x (SERT). Eight
per cent against a forty-fourfold spread: the inversion is not the
explanation, and the per-target term survives as a statement about affinity.

Endogenous tone is not negligible everywhere in the model -- 46 of 146 sites
exceed 0.05 in an untreated animal, and A1R sits at 0.42 -- it is only
negligible at the aminergic targets the occupancy corpus measures. Striatal D2
carries just 0.0101 of endogenous occupancy, which is lower than in vivo
estimates for dopamine at D2; that is a separate question, and the correction
above shows it changes the occupancy arithmetic by under a tenth either way.

## The exposure bias is tissue distribution, and it is the largest defect found

> **SUPERSEDED.** The conclusion in this section was refuted on 2026-12-01 by
> the first measured rat `Vss` rows, which put the model within 1.08x on
> haloperidol and 0.57x on cocaine. Read it with the section "the
> tissue-distribution root cause is REFUTED by its first real measurement" at
> the end of this document, and do not act on its recommendation to fit
> `kp_scale` against `pk.cmax_plasma`.

Chasing the unexplained part of the exposure term above reached a single root
cause. Each step is measured against the corpus's own rows.

**Plasma Cmax is over-predicted by 11.6x.** Simulated against the fifteen
`pk.cmax_plasma` rows, at the dose and route each row states:

| | predicted / measured |
|---|---|
| diazepam | 74x |
| olanzapine | 66x |
| haloperidol, clozapine | 25x |
| risperidone | 19x |
| cocaine, ketamine, morphine, fluoxetine, methylphenidate, amphetamine | 9-14x |
| valproate | 5.5x |
| **sulpiride** | **0.86x** |
| **caffeine** | **0.76x** |

Geometric mean 11.56x, spread 0.535 log10, and **13% within twofold**. The two
compounds that are right are the two most hydrophilic, which also rules out a
unit error: that would bias all fifteen equally.

**Because distribution volume is far too small.** Dividing dose by measured
Cmax gives implied volumes of 1.07 L/kg for caffeine and 9.8 for sulpiride
against 63 for haloperidol and 69 for olanzapine. The model's own whole-body
volume, summing `V_tissue * Kp` over the perfused compartments:

| compound | model | literature rat Vss |
|---|---|---|
| caffeine | 0.53 L/kg | ~0.7-1 |
| sulpiride | 0.48 L/kg | ~2-3 |
| diazepam | 0.54 L/kg | ~1-2 |
| olanzapine | 0.63 L/kg | ~10-15 |
| clozapine | 1.84 L/kg | ~10-20 |
| fluoxetine | 8.14 L/kg | ~20-45 |
| haloperidol | 10.58 L/kg | ~20-60 |

The lipophilic bases are ten- to twentyfold low and the hydrophilic compounds
are right. The signature is in muscle, the largest perfused compartment in the
rat at about a third of body mass: the model gives `Kp(muscle)` of 0.1 for
diazepam, 0.2 for olanzapine and 0.4 for clozapine. A lipophilic base with a
`Kp(muscle)` below one is not distributing into tissue at all.

**Confirmed independently against measured tissue partitioning.** Predicted
against the nine `pk.kp_brain_total` rows: geometric mean **0.32x**, spread
0.354 log10, **33% within twofold** -- a threefold under-prediction of brain
partitioning on its own, in the same direction as the volume error.

The quantity compared here matters, and getting it wrong understates the miss.
Total brain-to-plasma is the neutral partitioning **times `Kp,uu`**, which is
how `calibrate.fit_kp` forms it; comparing `disp.kp["brain"]` alone gives a
flattering 0.75x because `Kp,uu` is below one for almost every compound.
Clozapine is 0.08x, sulpiride 0.13x, haloperidol 0.20x, fluoxetine 0.27x,
while ketamine (1.07x) and morphine (0.90x) are right.

And the calibration saw this bias and declined to remove it: fitting a global
scale moved held-out error the wrong way (LOO 0.537 against the retained
prior), so a threefold systematic under-prediction was left in place because
nine observations could not justify correcting it.

### Why this was invisible

Three things hid it, and each is worth keeping in mind.

`Kp,uu` is **unaffected and correct** (1.00x, 88% within twofold). It is a
ratio of *unbound* brain to *unbound* plasma concentration, governed by
permeability and efflux, and it does not constrain distribution volume at all.
A disposition model can get brain penetration exactly right while being
tenfold wrong about how much drug is in the animal.

The occupancy error it causes is **masked at D2** by the compensating affinity
error described above: 4.22x too much exposure meeting 0.23x affinity gives
0.97x, so the corpus's reference series looked healthy.

And nothing had ever compared a simulated Cmax against the corpus's Cmax
rows. The rows existed; the comparison did not.

### The mechanism, measured -- and it is not the one it looked like

The shipped partitioning is Poulin-Theil with an acidic-phospholipid term for
bases:

    kp_t = PT_ratio * fu_plasma * kp_scale * (1 + ap * fi * 10 ** (e * logp))
    fu_tissue = fu_plasma / kp_t

That `fu_plasma` factor makes predicted tissue partitioning *proportional* to
the plasma unbound fraction, so a more highly protein-bound drug is predicted
to distribute less into tissue -- which for a lipophilic base looks backwards,
since high plasma binding and high tissue binding are both consequences of the
same lipophilicity. It was the obvious suspect.

**It is not the problem.** Letting the exponent float, `fu ** alpha`, and
refitting the global scale at each value, scored against the volume implied by
the fifteen measured Cmax rows and the nine measured brain rows:

| alpha | refitted scale | volume RMSE | brain RMSE |
|---|---|---|---|
| 1.00 (ships) | 10.40 | 0.433 | 0.634 |
| 0.75 | 6.62 | 0.414 | 0.600 |
| 0.50 | 4.75 | **0.401** | 0.630 |
| 0.25 | 3.39 | 0.423 | 0.680 |
| 0.00 | 2.49 | 0.471 | 0.716 |

The optimum is near `alpha = 0.5`, and it buys almost nothing: 0.433 to 0.401
log10 units. Removing the factor entirely is *worse*. The structural argument
was reasonable and the data do not support it.

**What dominates is the global scale, and the two targets disagree about it
only mildly.** At the shipped `kp_scale` of 1.0, brain partitioning is 0.32x
(so brain wants a scale near 3.1) and distribution volume is about elevenfold
low (so volume wants a scale near 10.4). Both want it *larger*; they differ by
a factor of about three, not by orders of magnitude. And the residual spread
at the best scale is 0.40 log10 units -- about 2.5x -- so the functional form
is carrying the compound-to-compound variation roughly correctly. The
magnitude is simply five- to tenfold too small.

A scale of about 5 would leave brain partitioning 1.6x high and volume 2x low,
against 0.32x and 11x today. That is a one-coefficient change worth more than
anything else identified in this session, and it is why the scale was never
corrected: `fit_kp` only ever saw the brain rows, where a scale of 1.0 is only
threefold wrong, and fitting even that did not survive leave-one-out on nine
points.

So Rodgers and Rowland remains the principled form -- it treats each tissue's
ionisation and acidic phospholipid content separately, so brain and muscle need
not move together, which is exactly the residual tension above -- but it is no
longer the first thing to try. **Refitting `kp_scale` against the Cmax rows and
the brain rows jointly is.**

One discipline note: fitting `kp_scale` to `pk.cmax_plasma` makes Cmax a
*training* target. Its agreement must then be reported as leave-one-compound-out
error, never as a scorecard fit, exactly as `fu`, `Kp,uu` and clearance already
are. The PD endpoints stay untouched either way.

### How an elevenfold error survived calibration

`data/disposition_fit.json` records what each piece of the disposition model
was actually fitted and cross-validated against:

| fit | n | train RMSE | **LOO RMSE** | as a fold error | outcome |
|---|---|---|---|---|---|
| `kpuu` | 17 | 0.181 | **0.231** | 1.7x | fitted, four terms |
| `fu` | 14 | 0.472 | **0.536** | 3.4x | fitted, two terms |
| `kp` (brain) | 9 | 0.383 | **0.496** | 3.1x | **prior retained** |
| `clint` | 9 | 0.911 | **1.025** | **10.6x** | intercept only |

Three things follow, and together they explain how the Cmax error went
unnoticed for as long as the project has existed.

**Nothing in the calibration sees a plasma concentration.** The targets are
`Kp,uu`, `fu`, brain `Kp` and intrinsic clearance. Distribution volume is not
among them, there is no `Vss` observation in the corpus, and the fifteen
`pk.cmax_plasma` rows -- the only rows that constrain how much drug is in the
animal -- are used by nothing. An elevenfold error in the quantity every
exposure-driven prediction depends on was invisible to every fit.

**Tissue partitioning rests on nine brain measurements**, and the fit declined
to move: no subset generalised better than the shipped relationship, so the
prior was kept, at a held-out error of a factor of three. A relationship that
nine brain observations cannot improve is being asked to set partitioning in
muscle, fat and the rest of the body, which is where distribution volume
actually comes from, with no observation of any of them.

**Intrinsic clearance has a tenfold held-out error** -- `loo_rmse` 1.025 log10
units, from an intercept-only model, because adding `logp` improved the
training fit (0.575) while making generalisation worse (1.103). Five of its
nine observations are flow-limited lower bounds rather than exact values.
Clearance sets exposure as directly as volume does, so the exposure chain has
two unconstrained legs, not one.

The honest summary is that the disposition model is well calibrated on the one
quantity with enough data (`Kp,uu`, 1.7x held out) and essentially
uncalibrated on the two that set plasma exposure. **Adding `pk.cmax_plasma` as
a calibration target is the single highest-value change available**, because it
is the only observation in the corpus that constrains distribution volume, and
a Rodgers-Rowland partitioning model fitted without it would be no better
tested than the present one.

A check to run when the whole-corpus pass lands: if `pk.cmax_plasma` is scored
as a magnitude endpoint, its fold error should come out near the 11.6x measured
here. If it comes out small, the scorecard is not reading what this comparison
read, and that discrepancy matters more than either number.

## 2026-12-01, later: the tissue-distribution root cause is REFUTED by its first real measurement

Everything in the two sections above rests on one substitution: with no `Vss`
row in the corpus, dose divided by a measured peak concentration was used as
the distribution volume. The text said plainly that this quantity "is not a
true Vss -- after an extravascular dose it is V/F at Tmax -- so treat it as an
order of magnitude", and then treated it as a measurement anyway, concluding
that whole-body volume was five- to tenfold too small for a lipophilic base
and that refitting `kp_scale` jointly against the Cmax rows was the single
highest-value change available.

**The corpus now has measured rat steady-state volumes, and the model is right
on both of them.** Two primary intravenous studies, entered as `pk.vss` with
their citations:

| compound | measured Vss | model | ratio | source |
|---|---|---|---|---|
| haloperidol | 9.6 L/kg (blood basis) | 10.36 | **1.08x** | Cheng & Paalzow 1992, Biopharm Drug Dispos 13:69-76, PMID 1554878 |
| cocaine | 3.2 L/kg (2.8-3.3 over 0.5-3.0 mg/kg) | 1.82 | **0.57x** | Booze et al. 1997, Neurotoxicol Teratol 19:7-15 |

Haloperidol is the compound the section above called "ten- to twentyfold low"
and whose `Kp(muscle)` was offered as the signature of a base that "is not
distributing into tissue at all". Its volume is right to eight per cent. A
`kp_scale` of 5 -- the value the joint fit against the Cmax rows wanted, and
the change this document recommended -- would have multiplied every tissue
partition in the model by five to correct an error that is not there, and
would have put haloperidol's volume at 50 L/kg against a measured 9.6.

**The recommendation is withdrawn.** Do not fit `kp_scale` to
`pk.cmax_plasma`. The `pk.vss` rows are the right target for that coefficient,
and with two of them there is nothing to fit: the prior is already inside the
measurement.

### Three things made the wrong conclusion look well evidenced

**The "literature rat Vss" column was not sourced.** It gave olanzapine
~10-15 L/kg and clozapine ~10-20. Olanzapine's *human* volume of distribution
is about 1000 L, which is 14 L/kg for a 70 kg person; the column is human
pharmacology read as rat. The two numbers in it that were right -- caffeine
and sulpiride -- are the two compounds whose volume is near body water in
every species, where the species distinction does not bite.

**The audit scored rows the twin itself refuses.** `twin.UNSTATED_BINDING_BASIS`
already rejects every one of these fifteen rows, and its own text says they
"sit about sevenfold below what their own doses and physiology-derived volumes
imply", read as total. `scripts/distribution_audit.py` compares a simulated
Cmax against them directly, bypassing the reader, so it re-derived the
model's own documented refusal and reported it as a newly found model defect.
**An audit must not score a row the scorecard refuses.** If it does, the
refusal comes back as a defect, with a fold error attached and no sign of
where it came from.

**The rows are not merely basis-unstated; some are wrong.** The binding-basis
reading cannot rescue them. Amphetamine at 1 mg/kg ip is entered as 0.085 uM,
which is 11.6 ng/mL, while a published rat study reports peak plasma
concentrations of 35-100 ng/mL at 0.1-0.3 mg/kg -- three to ten times less
drug producing three to ten times more concentration. Amphetamine's unbound
fraction is 0.80, so total and unbound differ by a quarter and the "read it as
unbound" explanation buys nothing here. The caffeine row, by contrast, checks
out: 48 uM entered against 8.343 ug/mL (43 uM) measured after 10 mg/kg ip.

### Where the exposure error actually is

**Clearance, and for one compound structurally.** Booze et al. measured total
cocaine clearance at 195-204 mL/min/kg with arterial sampling. Hepatic blood
flow in this model is 45 mL/min/kg, so the measured value is four times the
largest clearance any hepatic term can produce -- cocaine is hydrolysed by
plasma and tissue esterases, and the model has no extrahepatic elimination
route at all. The corpus previously carried a consensus 95 mL/min/kg for
cocaine, which is half the measured value and, being merely twice hepatic
blood flow, looked like an ordinary under-prediction rather than a missing
mechanism. The measured rows are now in, with their citation, so the gap is
visible.

Entering it also taught something about how to enter it. The study reports
three doses -- 204, 201 and 195 mL/min/kg at 0.5, 1.0 and 3.0 mg/kg -- and
dose-independence is its finding, so those are one observation, not three.
Entered as three rows they tripled cocaine's weight in the clearance fit while
adding no information, and because leave-one-out there is per row rather than
per compound, holding one out still left two copies of it in the training set.
The censored-fit test caught it immediately: the held-out bias of the clearance
fit went to -0.205 log10, past the 0.2 bar that test holds. As one row, the
bias is back inside the bar and the fit's held-out error improves slightly on
what shipped (clint LOO 1.025 -> **0.986** log10), with cocaine now entering as
a flow-limited lower bound alongside clozapine, haloperidol, ketamine and
morphine. **A dose-response series is several observations; the same number at
three doses is one.**

**But clearance alone does not explain the Cmax ratios.** Re-running each row
with the intrinsic clearance its own measured clearance implies (the same
well-stirred inversion `calibrate.fit_clint` uses) moves clozapine 24.7x ->
11.3x and cocaine 14.4x -> 8.3x, and moves haloperidol not at all
(25.2x -> 25.1x). Roughly a factor of two of the eleven, not the eleven.

**The intraperitoneal absorption cap binds for nearly every compound, and
turns an ip dose into an iv bolus.** `DEPOT_PERFUSION_LIMIT_PER_S["ip"]` is a
ninety-second half-life, and the permeability-scaled rate reaches it for seven
of ten compounds checked: cocaine, haloperidol, clozapine, diazepam, caffeine,
methylphenidate and ketamine all absorb with a 1.5 min half-life, against
published rat ip times-to-peak of fifteen to thirty minutes. The consequence
is not a small timing error. A dose delivered in minutes peaks while the drug
is still in plasma and the rapidly perfused organs, before muscle and fat have
taken their share, so the peak reflects the central volume rather than the
steady-state one -- haloperidol's simulated Cmax is five times its own
`dose/Vss`. That raises the peak for exactly the compounds with large tissue
partitioning and leaves a compound distributed in body water alone, which is
the pattern the Cmax comparison shows (caffeine 0.76x and sulpiride 0.86x
right, every lipophilic base 9-74x high).

That makes `tmax` the observable to get into the corpus next: it is measured,
it is independent of every endpoint the model is scored on, and it constrains
the absorption cap directly. Fitting the cap to Cmax instead would be fitting
one unmeasured constant to rows this document has just shown cannot be
trusted.

### The Cmax rows were the defect: three replaced, and the model was right

Primary rat intraperitoneal studies were found for three of the fifteen rows,
at the doses the rows state. Each replaces a "consensus of rat pharmacokinetic
literature" entry, each states its binding basis -- which makes it scoreable
for the first time -- and each carries its citation:

| row | was | now measured | source |
|---|---|---|---|
| amphetamine 1 mg/kg ip | 0.085 uM | **0.906 uM** (122.5 ng/mL, Tmax 15 min) | Slezak et al. 2018, Behav Pharmacol 29:551 |
| morphine 5 mg/kg ip | 0.31 uM | **2.09 uM** (597.6 ng/mL, Tmax 20 min) | Hoekman & Ho 2011, Anesth Analg 113:641 |
| clozapine 10 mg/kg ip | 1.45 uM | **0.857 uM** (28 ng/mL serum per mg/kg) | Baldessarini et al. 1993, Neuropsychopharmacology 9:117 |

Two were five- to elevenfold too low and one was too high. Against the
corrected rows, at the shipped parameters:

| compound | predicted / measured | row |
|---|---|---|
| amphetamine | **1.10x** | measured, cited |
| morphine | **1.97x** | measured, cited |
| caffeine | **0.76x** | consensus |
| sulpiride | **0.86x** | consensus |
| clozapine | 41.8x | measured, cited, serum and dose-normalised |

Four of the five rows now within twofold, against 13 per cent of fifteen
before. The amphetamine row is the sharpest case: the model predicts 1.0 uM,
the corpus said 0.085, the literature says 0.906. **The elevenfold exposure
over-prediction was an elevenfold error in the row.**

Over all fifteen rows the geometric mean falls from 11.56x to **9.01x** and
the fraction within twofold doubles from 13 to **27 per cent**, with the
remaining mass of the error sitting entirely on uncited rows. That is the
shape of a data problem, not a mechanism problem: correcting three rows out of
fifteen moved the summary statistic by a quarter without one line of model
code changing.

The audit script also had a body-weight error of its own, found while
checking its volumes against the twin reader's: it divided an engine's
compartment volumes, laid out for a 0.25 kg rat, by 0.3 kg, so every volume it
printed was 1.2x low. The reader works in volume fractions and needs no body
weight, which is why the two disagreed and why the reader was right. Both now
give haloperidol 1.08x and cocaine 0.57x.

Clozapine is now the outlier and is a real question rather than a rounding
one: its row is serum, dose-normalised from a 1-60 mg/kg range, and its own
implied volume is 36 L/kg, so either the normalisation does not hold at 10
mg/kg or the model's clozapine volume (2.2 L/kg) is far too small. That is one
compound with a named defect, which is a different situation from fifteen rows
disagreeing by an order of magnitude.

### Slowing intraperitoneal absorption was tried and makes the fit worse

> **SUPERSEDED, and in both directions.** This sweep was run against the
> uncorrected Cmax rows and the old calibration, and against those it did look
> like a knob that shifts the mean without narrowing the spread. Re-run against
> the rows that have a primary citation, it narrows the spread and fixes the
> time to peak -- and was still reverted, for reasons neither sweep could see.
> Read "The intraperitoneal absorption cap: calibrated, then put back" at the
> end of this document instead of this section.

The absorption cap is the one knob that would raise every lipophilic base's
peak while sparing a compound distributed in body water, so it was swept
directly: the ip perfusion limit was set to absorption half-lives of 1.5 (as
shipped), 5, 10, 20 and 30 minutes, and all fifteen rows re-simulated at each.

| absorption t1/2 | geometric mean | spread (log10) | within 2x |
|---|---|---|---|
| **1.5 min (shipped)** | 11.57x | 0.535 | **13%** |
| 5 min | 8.00x | 0.538 | 7% |
| 10 min | 6.04x | 0.520 | 7% |
| 20 min | 4.20x | 0.500 | 7% |
| 30 min | 3.32x | 0.490 | 7% |

The geometric mean falls, the **spread does not move**, and the fraction
within twofold gets worse -- because caffeine goes 0.76x -> 0.16x and
sulpiride stays at 0.86x throughout. A knob that moves the whole distribution
without narrowing it is not the defect; it would buy a better average by
breaking the two compounds that were right. The cap stays at ninety seconds,
and the two measured `pk.tmax_plasma` rows (amphetamine 15 min, morphine 20
min) are now in the corpus so that the absorption step is scored against a
time instead of inferred from a concentration.

## An elimination route with no flow ceiling, and the mass leak it exposed

Cocaine's measured total clearance in the rat is 201 mL/min/kg (Booze et al.
1997, arterial sampling; 155-158 mL/min/kg in an independent study, PMID
10503947). Hepatic blood flow in this model is 45 mL/min/kg. No intrinsic
clearance, however large, can reach four times the blood flow that delivers
the drug: at the flow limit the liver cannot clear what is not brought to it.
So either the measurement is wrong or the model is missing a route, and in this
case the mechanism is known -- rat plasma and rat tissues carry
carboxylesterase activity that human plasma essentially lacks, and cocaine is
an ester.

`rattus/engines/pharmacokinetics.py` now has one: a first-order hydrolysis
loss in BLOOD, draining to `cleared_other`. Being proportional to amount
rather than to flow it has no ceiling, so a rapidly hydrolysed ester can be
cleared faster than any liver could clear it -- clevidipine's measured
half-life in rat blood is 0.6 min, which on its own is a clearance of 36
mL/min/kg from a compartment holding three per cent of body volume.

**The first version of this route applied the rate everywhere the drug was,
and the measurements corrected it.** "An esterase is not an organ" sounded
like the more mechanistic choice. But every rate that exists to put in it is a
BLOOD or PLASMA rate, and the drug in blood is a few per cent of the drug in
the body, so applying a plasma-measured constant body-wide multiplies its
clearance by Vss/V_blood -- fiftyfold for cocaine. The route is now applied to
the central pool and the brain's vascular space, and tissue hydrolysis is a
named absence rather than a plasma number used where it was not measured.
A test holds the distinction, because the error is invisible in the output:
both versions produce a plausible-looking clearance.

### And the measurement refutes the mechanism for cocaine itself

Having built the route for cocaine, the measured rate says it is not
cocaine's answer:

| | measured |
|---|---|
| cocaine in rat whole blood, 37 C | **blood degradation clearance 0.056 +/- 0.003 mL/min/kg**, first-order, concentration-independent (Sukbuntherng et al. 1996, J Pharm Sci 85:567) |
| cocaine in rat plasma | half-life **over 5 hours**; adding horse-serum cholinesterase cuts it to under 5 min (Carmona et al. 1998) |
| cocaine's measured systemic clearance | 195-204 mL/min/kg (Booze et al. 1997) |

The blood route accounts for **0.03 per cent** of it, and the authors of the
blood study say so themselves: "a value considerably smaller than estimates of
systemic clearance". The species difference is real but points the other way
from the guess: rat plasma carboxylesterase is about **eighty times** the
human level, and rat plasma butyrylcholinesterase -- the enzyme that cleaves
cocaine's benzoyl ester -- is about **thirty times LOWER** than human
(Rudakova et al. 2011). Cocaine is a poor substrate for the esterase rat blood
has a lot of, and the enzyme it needs is the one rat blood lacks. Its rapid
clearance is hepatic and tissue esterase, and no retrieved source measures
that tissue rate in the rat.

So cocaine's blood rate is entered (792 min half-life) and its clearance stays
at 27 mL/min/kg against a measured 201. That is the honest state: the route
exists, it is measured where it was measured, and the remaining fourfold gap
above hepatic blood flow is now attributed to a specific unrepresented
mechanism -- tissue hydrolysis -- instead of being absorbed by a plausible
one. Measured rat blood half-lives span four orders of magnitude for esters
that look alike (clevidipine 0.6 min, aspirin 13, spironolactone 12 in plasma,
cocaine over 300), which is why no structure-to-rate relationship is offered.

**Methylphenidate is the same story with the gap still open.** Its measured rat
clearance is 111.5 mL/min/kg (Kotaki et al. 1988), two and a half times
hepatic blood flow, and 35-40 per cent of a dose comes back as ritalinic acid,
the de-esterified metabolite (Egger et al. 1981). Its blood hydrolysis rate
has not been measured, so its route reports itself absent, and that row now
sits in the corpus as a standing demand for the measurement.

**The rate is measured or the route is off, and that is not caution for its own
sake.** On a route with no flow ceiling a guessed rate could remove a dose as
fast as the arithmetic allowed, and the four-order spread above is what a
guess would have to span. So there is no structure-to-rate relationship here. What the structure decides is whether the
route is EXPECTED: `chem.carboxylic_ester_groups` counts hydrolysable esters
from the molecular graph, and a compound that has one without a measured rate
is reported as a known missing route --

    ABSENT: 2 hydrolysable ester groups but no measured hydrolysis rate, so
    this compound's extrahepatic clearance is not represented and its exposure
    is over-predicted by however much of its clearance is hydrolytic

-- rather than silently as a compound with no such route. The count has to be
chemistry rather than pattern-matching, and running it over the corpus found
its own bug: it counted the carbamate cholinesterase inhibitors as esters. A
carbamate's nitrogen lone pair conjugates into the carbonyl, which is exactly
why those drugs are long-acting, so counting one as labile would have handed a
compound a clearance route its pharmacology depends on it not having. Acids,
amides and carbamates are now excluded by graph, with the three near-misses as
test cases.

### The route exposed a silent mass leak that predates it

The mass-balance invariant -- the only exact check in this package, and the
one that has caught every flux error -- was being broken by the integrator.
With the hydrolysis route on, a two-hour cocaine run lost 2.9e-7 of the dose;
without it, a twelve-hour run lost 2.3e-5 and broke the invariant 4203 times.
**The leak is older than the route; a fast route merely made the body empty
far enough to show it.**

Instrumenting the bounds clamp named the compartment outright: every deleted
nanomole came from `brain_vascular`, and the total matched the mass-balance
error to three figures. That space is three per cent of the brain, has the
whole cerebral blood flow passing through it, and in a terminal phase holds of
order 1e-17 nmol. The cause was the amount block's characteristic scale, which
sets its absolute solver tolerance: it was 1e3, the amount of a whole-body
compartment after a 1 mg/kg dose, giving a tolerance of 1e-3 nmol. At that
tolerance the integrator returns small negative amounts for a compartment
holding far less than one, the clamp deletes them -- silently, because a clamp
has no accounting -- and the deletions accumulate in one direction.

| block scale | absolute tolerance | mass drift | invariant breaks | runtime |
|---|---|---|---|---|
| 1e3 (shipped) | 1e-3 nmol | 2.3e-5 | 4203 | 1.7 s |
| 1e0 | 1e-6 | 4.8e-9 | 16376 | 1.6 s |
| **1e-2** | **1e-8** | **4.7e-11** | **0** | **1.7 s** |
| 1e-3 | 1e-9 | 4.7e-12 | 0 | 1.7 s |

1e-2 ships: ten attomoles is far below anything physical, it leaves fifty
times the margin under the invariant's own threshold, and it costs nothing
measurable. **An absolute tolerance has to be set by the smallest compartment
that matters, not by the dose** -- and a clamp that silently deletes mass will
hide the consequence until something empties the body far enough to accumulate
it.

## Three more rows were human values written down as rat

The unbound fraction is the quantity this corpus gets wrong most often, and
the pattern is always the same: a human measurement entered as a rat one.
Binding is not a property of a drug alone -- it is a property of the drug and
that species' albumin and alpha-1-acid glycoprotein -- and for one of these
compounds the two differ ninefold.

| row | was | measured in the rat | source |
|---|---|---|---|
| valproate `fu` | 0.02 | **0.366** | Loscher 1978, JPET 204:255 (equilibrium dialysis, rat serum) |
| olanzapine `fu` | 0.07 | **0.598** | Huang et al. 2023, Sci Rep 13:4688 (ultrafiltration) |
| ketamine `fu` | 0.45 | 0.435 (confirmed) | Wang et al. 2025, Front Pharmacol 16:1699304 |

Valproate's row was eighteenfold low and close to the human value: the same
study that measured 63.4% bound in rat serum measured 94.8% in human. Three
independent rat studies agree with each other and not with the row (0.366,
0.335, 0.28). Olanzapine's row was the human >93%-bound figure; the study
that measured both species names olanzapine as one of the two whose binding
differs most between them. Ketamine's consensus entry was right, which is
worth recording precisely because the other rows checked this way were not.

**This matters twice over, because tissue partitioning is proportional to the
unbound fraction.** Correcting these rows moves distribution volume by the
same factor:

| compound | Vss before | Vss after |
|---|---|---|
| olanzapine | 0.63 L/kg | **6.50** |
| diazepam | 0.54 | **3.21** |
| ketamine | 5.09 | 13.81 |
| valproate | 2.41 | 0.93 |

Olanzapine at 0.63 L/kg was the single most extreme "volume far too small"
case in the refuted section above -- and nine tenths of it was a free fraction
copied from the wrong species. Its simulated Cmax falls from 66x to **13.4x**
and diazepam's from 74x to **20.1x** without one line of model code changing.
Across all fifteen rows the geometric mean falls from 9.01x to **7.66x** and
the spread from 0.630 to 0.540 log10.

Ketamine is now probably too LARGE in volume at 13.8 L/kg, and that is the
honest consequence of a measured input: with its free fraction no longer
underestimated, what is left over is the partitioning relationship, which is
where the error now has to live. That is a better place to be than having two
errors cancel.

**And the valproate claim in this document was itself an artefact of the bad
row.** The acid branch of the `fu` fit was described as 48-fold wrong because
it predicts 0.969 against a "measured" 0.02. Against the real measured rat
value of 0.366 it is threefold high. Still the worst unbound fraction in the
corpus, still a real defect, and a different size of one.

## A better fu model for bases was tested and NOT installed

The unbound-fraction fit for bases is intercept plus logP, held out at 0.544
log-odds units over thirteen compounds. Offering it the terms it does not
currently get -- ionised fraction, polar surface area, molecular weight,
aromatic rings, in every one- and two-term combination -- finds better
leave-one-out error, and the best is not a lipophilicity model at all:

| model | LOO | leave-two-out |
|---|---|---|
| intercept + logP (installed) | 0.544 | 0.548 |
| intercept + logP + TPSA + MW | 0.498 | 0.518 |
| **intercept + TPSA + MW** | **0.457** | **0.468** |

The gain survives every ridge from 1e-3 to 0.3 and survives leave-two-out, so
it is not a tuning artefact. It was still declined, for three reasons that
matter more than 0.09 log-odds units on thirteen points.

**logP's coefficient collapses to zero when TPSA and MW are present**, and
adding it back makes the fit worse. A plasma-binding model in which
lipophilicity carries no weight and molecular weight carries the signal is
exploiting a correlation in thirteen compounds -- logP and TPSA correlate at
+0.61 here -- and the thing this model exists to do is predict a molecule it
has never seen.

**It regresses the compound the exposure audit cares about most.** Fluoxetine,
measured 0.015, goes from a held-out 0.048 to 0.091. The logP term is in the
fit precisely because it moved fluoxetine from 0.156 to 0.044, and the SSRI
occupancy rows are the four worst in the corpus already.

**The real fu defect is elsewhere and is not a functional-form problem.** The
acid branch has ONE measured compound, so it keeps a prior that predicts
valproate's unbound fraction as 0.969 against a measured 0.02 -- a 48-fold
error on a branch that cannot be fitted until there are at least four acidic
rows. Twelve acidic structures are in the corpus and none of the others has a
measured `fu`. Collecting those is worth more than any re-selection of terms
for the bases, and it will change which terms win anyway.

## The intraperitoneal absorption cap: calibrated, then put back

Two sections above record that slowing the ip absorption cap "makes the fit
worse". That conclusion was drawn against the wrong rows and the old
calibration, and it does not survive either correction -- so the cap was
calibrated against the corpus's two measured times to peak, and then the
change was reverted. The attempt is the result, so it is written up rather
than deleted.

**What the calibration found.** The model's plasma peak is early: 7.0 min
against a measured 15 for amphetamine, 6.0 against 20 for morphine.

| ip absorption t1/2 | tmax vs measured | cited Cmax | spread (log10) | caffeine |
|---|---|---|---|---|
| **1.5 min (shipped)** | 0.37x | 6.44x | 0.611 | 1.09x |
| 8 min | 0.48x | 3.58x | 0.449 | 0.45x |
| 15 min | 0.87x | ~2.4x | ~0.44 | ~0.31x |
| 20 min | 1.09x | 2.12x | 0.441 | 0.27x |

Three measured quantities moving together -- the mean, the spread, and the
time to peak -- is usually the signature of a parameter that was simply wrong,
and on that evidence the cap was set to 15 minutes.

**Then two checks it was not aimed at said no.**

**It made the peritoneum slower than subcutis.** The subcutaneous cap is 8
minutes. A single mesothelial layer over richly vascularised serosa cannot
absorb more slowly than a diffusion-limited depot in one of the body's poorest
perfused tissues, an invariant test asserts that ordering, and it failed.

**And absorption is not what the time to peak is short by.** Solving
`tmax = ln(ka/ke)/(ka-ke)` for the absorption rate that would put the peak at
the measured time, using the model's OWN elimination rate and volume, gives an
absorption half-life of **3.3 min for amphetamine and 4.8 for morphine** --
faster than the 7.4 min those compounds already have, not slower. A
one-compartment animal with this model's clearance and volume would peak at
the measured time with the absorption the model already uses. The simulation
peaks early anyway, because its plasma peak is shaped by how fast drug leaves
the central pool. Fifteen minutes of absorption bought a correct `tmax` by
cancelling a distribution error against an absorption one.

So the cap stays at ninety seconds, the two `pk.tmax_plasma` rows stay a TEST
rather than becoming training data for it, and the model's early peak is
recorded as a distribution defect: what to revisit is the first minutes, not
the depot. The Cmax improvements this session are real and came from elsewhere
-- corrected unbound fractions and the refit -- not from this.

> **The direction of that last sentence was wrong, and an intravenous
> measurement settled it.** This section concluded that drug leaves the
> central compartment too FAST. See "The first minute, measured at last" at
> the end of this document: at thirty seconds after an intravenous bolus the
> model's plasma concentration is elevenfold too HIGH, so the drug is leaving
> too SLOWLY. The conclusion that the early peak is a distribution problem
> survives; the sign of it did not.

One more thing the attempt established, because it was checked: at a 15-minute
cap amphetamine's striatal dopamine peak moves from 22.7 to 30.3 min against a
measured window of 20-30, and its peak fold rises from 3.26x to 3.94x. So the
dopamine time course is a real constraint on any future change to this
constant, and it is nearly saturated already.


## Tubular reabsorption: a threshold replaced by a mechanism, and what it fixed

Renal clearance was the unbound fraction times glomerular filtration,
multiplied by 0.35 **if logP exceeded 3** and left alone otherwise. Two
objections, and this project had already made the second one about a different
parameter:

A step at logP 3 makes two compounds a hundredth of a log unit apart differ
threefold in renal clearance. And it is the wrong variable: caffeine's logP is
0.71, it crosses every membrane freely, and almost no species excretes it
unchanged -- yet the step gave it no reabsorption at all, so a quarter of its
predicted clearance went out in the urine.

Back-diffusion out of the tubule is passive permeation, so it is now driven by
the same permeability surrogate the oral absorption rate uses, with no cut-off
anywhere:

    unreabsorbed = 1 / (1 + c * P),   P = 10^(0.40 logD - 0.015 TPSA - 0.35 HBD + 0.9)

It tends to 1 for a molecule that cannot cross back and towards 0 for a freely
permeable one.

**The corpus now measures the quantity that constrains it.** Six
`pk.fe_urine` rows -- the fraction of a dose excreted unchanged -- spanning
three orders of magnitude, each with its citation:

| compound | logP | measured fe | source |
|---|---|---|---|
| gabapentin | 0.08 | **0.998** | Vollmer et al. 1986 |
| atenolol | 0.16 | **0.66** | Bamfo et al. 2021, Pharm Res 38:1139 |
| amphetamine | 1.46 | **0.13** | Dring et al. 1970, Biochem J 116:425 |
| methylphenidate | 2.14 | **<0.01** | Egger et al. 1981 |
| naproxen | 2.62 | **0.0015** | Sugawara et al. 1978 |
| ibuprofen | 2.53 | **~0** | Bamfo et al. 2021 |

Before the change the model's predictions spanned 0.026 to 0.300 against a
measured 0.001 to 0.998: it compressed a thousandfold range into elevenfold,
and was wrong in both directions at once. After:

| compound | before | after |
|---|---|---|
| amphetamine | 1.4x | **1.0x** |
| methylphenidate | 16.4x | **3.6x** |
| ibuprofen | 26.1x | 13.4x |
| naproxen | 122.1x | 77.0x |
| gabapentin | 0.3x | 0.3x |
| atenolol | 0.4x | 0.3x |
| **geometric mean** | **4.55x** | **2.62x** |

**The coefficient is fitted on two observations and that is stated rather than
dressed up.** fe is renal clearance divided by TOTAL clearance, so it mixes
reabsorption with metabolism; only amphetamine and methylphenidate have both a
measured fe and a measured total clearance, which is what isolates the renal
leg (5.2 and 0.56 mL/min/kg). They ask for coefficients of 1.10 and 2.75, and
1.7 sits between them leaving both within 1.5x. What would determine this
properly is a measured renal clearance, and the literature pass found none for
any compound in this corpus.

**The residual is diagnosable, which is the point of scoring it.** Gabapentin
and atenolol do not move, because their fe is low for a different reason: the
model gives them metabolic clearance they do not have -- gabapentin is
"nearly exclusively eliminated via the kidneys" with "only minor"
biotransformation, and the model's intrinsic-clearance prior does not know
that. Naproxen's 77x is the acid branch of the `fu` fit, which still holds a
textbook prior because only two measured acids exist; it over-estimates
naproxen's free fraction, which inflates its filtered load. Both residuals
point at defects already named elsewhere in this document rather than at the
reabsorption term.

### What it did to clearance overall

Across all eleven measured `pk.clearance` rows: geometric mean 0.74x, spread
0.331 log10, **64 per cent within twofold** against 44 per cent before this
session. Caffeine's renal share falls from 23 per cent of its clearance to 6,
and its total clearance from 33.3 to 29.0 mL/min/kg against a measured 16 --
the rest of that miss is hepatic and still open. The two largest
under-predictions left are cocaine (0.14x) and methylphenidate (0.38x), which
are the two esters whose tissue hydrolysis this model names as absent.

## The disposition corpus doubled, and the honest error went up

Lombardo et al. 2013's supplementary rat table was retrieved -- the one the
earlier pass could not get -- and with it a set of measured rat rows this
corpus had no way to obtain otherwise. The additions, each with the primary
study the compilation names:

| | new measured rows |
|---|---|
| `pk.fu_plasma` | caffeine **0.96** (was 0.70), diclofenac **0.0056**, gabapentin **0.98** |
| `pk.vss` | gabapentin 1.23, atenolol 5.40, caffeine 0.92, valproate 0.66, diclofenac 1.39 |
| `pk.clearance` | gabapentin 9.5, atenolol 69.0, valproate 4.2, diclofenac 16.8, aspirin 87.0 |
| `pk.fe_urine` | six rows, described in the section above |

Caffeine's unbound fraction is the **fourth** row in this corpus found to be a
human value entered as a rat one: the corpus said 0.70, the human figure in
the adjacent column of the same table is 0.64, and two independent rat entries
give 0.96 and 0.9837.

**Two fits improved outright.** `fu` is now fitted for ACIDS as well as bases,
because diclofenac and gabapentin are the third and fourth measured acids and
four is the threshold the fit requires -- the branch had been carrying a
textbook prior whose error on these rows is 1.408 log-odds units. Held out:
`fu` 0.544 -> 0.486 -> **0.417** across the session. The acids turn out to
bind on logP, not logD, which is what the fit's docstring argued from albumin
chemistry before any acid was there to test it.

**And the clearance fit got honestly worse, which is the result.** Three
things happened at once:

The measured `fe` rows let the non-renal part of a measured clearance be
computed from a MEASUREMENT instead of by subtracting the model's own
predicted renal clearance. Gabapentin's non-renal clearance is then
9.5 x 0.002 = 0.019 mL/min/kg -- a near-zero intrinsic clearance, and the only
one in the corpus. Subtracting the predicted renal clearance had thrown that
row away entirely, because the prediction is slightly larger than the whole
measured clearance and the remainder came out negative.

A row like that is a CEILING, not a value: at an fe of 0.998 the non-renal
remainder is two tenths of one per cent of a number known to two significant
figures. The censoring machinery, which already entered flow-limited
clearances as lower bounds, now takes signed bounds so it can enter this one
as an upper bound -- the same hinge pointing the other way.

With those rows in, the fitted sample spans **six log units** of intrinsic
clearance, from gabapentin at -1.93 to haloperidol at >=3.94, and a single
intercept-plus-logP line cannot cross that. Held-out error goes 0.671 ->
**1.139**. The previous number was computed on a sample that had DROPPED every
barely-metabolised compound, which is the same selection effect this file's own
docstring warns about for the flow-limited ones, pointing the other way.

| clearance predictions | n | geometric mean | within 2x |
|---|---|---|---|
| the original 11 rows, old fit | 11 | 0.74x | 64% |
| the original 11 rows, this fit | 11 | 0.62x | 55% |
| the five rows added today | 5 | 0.99x | 20% |
| all sixteen | 16 | 0.71x | 44% |
| all sixteen minus the two esters | 14 | 0.86x | 50% |

So the model predicts the compounds it was built around about as well as
before and the newly added polar and labile ones much worse, and the summary
number falls because the corpus became more representative rather than because
anything regressed. **A model that looks good on a corpus of lipophilic amines
is not a model of a rat.**

An acid class offset was offered to the clearance fit, by exact analogy with
the unbound-fraction branches, and **leave-one-out rejected it**: training
error improves from 1.018 to 0.918 and held-out error worsens from 1.204 to
1.282. The acids here are not a class with respect to metabolism -- gabapentin
is barely metabolised, diclofenac extensively, two thousandfold apart -- so the
offset fits the acids present and predicts nothing about the next one. What
determines hepatic turnover is whether a molecule has a metabolisable site,
which no term available here knows. The candidate stays in the list so the
rejection is re-run every calibration instead of remembered.

One data-entry error of my own, caught by a prediction that disagreed in a
suspicious direction: aspirin's clearance row was first entered at 3.8
mL/min/kg, which is SALICYLIC ACID's -- its hydrolysis product, a different
molecule. The model looked sevenfold fast on a row that was measuring
something else. Aspirin's own measured rat clearance is 87 mL/min/kg, and the
23-fold gap between the two is the clearest illustration in this corpus of why
the blood hydrolysis route has to exist.

## The indirect pathway had the wrong sign, and better exposure is what showed it

Correcting the disposition data raised haloperidol's predicted clearance from
28 to 48.5 mL/min/kg against a measured 60, which lowered its exposure to
roughly the right level -- and a circuit test that had passed for the whole
life of the project then failed. The two errors had been cancelling.

At haloperidol 2 mg/kg iv the model gave, against the textbook signature of a
D2 antagonist:

| node | shipped | measured direction |
|---|---|---|
| indirect-pathway striatal neurons | 1.409x | increase -- correct |
| **globus pallidus (GPe)** | **1.002x** | **decrease -- WRONG SIGN** |
| **subthalamic nucleus** | **0.997x** | **increase -- WRONG SIGN** |

The cause was a receptor in the wrong place. `pallidal_prototypic` carried a
cyclase-to-excitability coupling of 0.60, the value a striatal projection
neuron carries. D2 is Gi, so blocking it on the pallidal cell itself raises
PKA and raises excitability, and that direct action cancelled -- then slightly
outweighed -- the striatopallidal inhibition that is the mechanism of the drug.

**The arithmetic shows how little it took.** GPe sits at 50 Hz with a
striatopallidal weight of 2.60, and the indirect-pathway node moves from 1.2
to about 1.7 Hz. The most that edge can deliver is

    dx = -2.60 x 0.53 Hz = -1.37,  f'(x) at rest = 0.938  ->  -2.6%

on a 50 Hz nucleus. A direct effect of a few per cent is therefore enough to
reverse the sign of the entire pathway, and the test asserting GPe < 1.0 was
passing on a margin of about 0.3%.

**The fix is what the pallidal measurement supports.** Iontophoretic dopamine
in rat globus pallidus has "modest effects on the activity of pallidal
neurons": 32 per cent of cells increased by 23 +/- 2 per cent and 18 per cent
decreased, so the population-average direct effect is small and bidirectional
-- which is not what a coupling copied from a striatal MSN produces.

### A claim made here and withdrawn two hours later

This section first said that at 0.20 "four independent signs come right at
once" -- GPe down, subthalamic nucleus up, output nucleus up, indirect-pathway
MSNs up -- against the textbook signature of a D2 antagonist. **Then the
recordings were read, and the rat literature does not support two of those
four.**

| node | what was claimed | what is measured |
|---|---|---|
| GPe | should fall | **no consistent rate change.** High-dose haloperidol in awake rats produces a 6-8 Hz oscillation "not accompanied by consistent changes in the firing RATE of either CPu or GPe neurons" (Burkhardt et al. 2007, Eur J Neurosci 26:1912). An older study: "a moderate reduction in neuronal activity but only after administration of fairly high doses" (Bergstrom, Bromley & Walters 1982) |
| subthalamic nucleus | should rise, +20% | **97.5 +/- 34.9% of baseline** at 0.2 mg/kg cumulative iv and 94.2 +/- 47.6% at 0.8 -- no significant change in INTACT rats. The +20% belongs to the 6-OHDA LESIONED group, where 53% of cells rose by at least 20% against 7% of controls (Hollerman & Grace 1992, Brain Res 590:291). Quoting the lesioned figure as the intact one is exactly the error |
| striatal projection neurons | should rise | **1.9 -> 0.6 Hz, a 68% FALL**, in awake freely moving rats (Yael et al. 2013) -- see below |

Both 0.60 and 0.20 land inside the measured bands (GPe 1.002 and 0.986;
subthalamic 0.997 and 1.016), so **the rate measurements do not discriminate
between them.** The iontophoretic data is the whole of the case for 0.20, and
the "four signs" argument was wrong. It is left here struck through rather
than deleted because the mistake is instructive: a textbook pathway diagram
was used as if it were data, in a document whose whole subject is the
difference.

The striatal row needs its own caveat and it is not a defeat for the model.
Haloperidol makes a rat akinetic, the cortical drive onto the striatum
collapses with the movement, and a projection neuron that is driven by cortex
goes quiet. This model simulates a resting organism with a FIXED cortical
drive, so it computes the local disinhibition -- which does raise those cells
-- and cannot compute the behavioural loop that dominates the measurement.
The row is in the corpus with that recorded, because a disagreement with a
reason is worth more than an absence.

**What it still is not.** The dominant D2 locus in the globus pallidus is
PRESYNAPTIC, on striatopallidal terminals, where blockade increases GABA
release and so REINFORCES the inhibition instead of opposing it. This model
has no presynaptic machinery at all -- no receptor modulates a projection
weight anywhere in it -- so that mechanism is now a named absence. A
somatodendritic receptor with a large gain was a worse approximation of it than
a small one, which is the only claim being made here. The magnitudes also stay
small: GPe falls 1.4 per cent where the drug's measured effect on the
subthalamic nucleus is twenty, so the circuit's gains are weak even with every
direction right, and that is the next thing this layer needs.


## The first minute, measured at last

Every exposure row in this corpus was extravascular or a steady-state ratio,
so nothing tested the model's first minute -- and an early plasma peak has two
possible causes that no extravascular row can separate. An intravenous bolus
has no absorption at all, which is exactly what separates them, and Booze et
al. 1997 sampled ARTERIAL plasma in unanaesthetised freely moving rats with
its first timepoint at thirty seconds.

| cocaine 1 mg/kg iv | |
|---|---|
| measured, arterial plasma at 30 s | **755 +/- 119 ng/mL** (2.49 uM) |
| model | **8554 ng/mL** (28.2 uM) |
| | **11x too high** |

The dose is 3.3 umol/kg, so the measurement implies the drug has already
reached about **1.3 L/kg** of apparent volume within thirty seconds -- forty
times the plasma compartment, and 40 per cent of cocaine's measured Vss of 3.2
L/kg. The model at the same instant has diluted into about 0.12 L/kg. It is
not that its volume is wrong: its Vss is 1.8 L/kg against a measured 3.2. It
is that **the dose has not got there yet.**

That is the opposite of what this document concluded from the extravascular
rows, and the correction is worth stating as plainly as the original claim:
the early peak is a distribution problem, but the drug is leaving the central
pool too SLOWLY, not too fast.

Why the model cannot do better as built: an intravenous dose is deposited in
the plasma compartment, 31 mL/kg, and leaves it only by perfusion-limited
uptake, `Q_t (C_blood - C_t/Kp_t)`. The fast tissues fill with a time constant
of `V_t Kp_t / Q_t`, about one to two minutes for liver at cocaine's
partitioning, so at thirty seconds they are barely charged. A real animal
dilutes faster than that because the first pass through the lungs and the
richly perfused tissues takes drug out within a single circulation time, and
because the mixing volume includes the whole blood volume (64 mL/kg) and the
erythrocytes in it, not the plasma water alone.

**What this does and does not license.** It does not license slowing
absorption: the two defects point in opposite directions, and compensating one
with the other is what this document has already caught twice. It names the
mechanism to add -- a mixing compartment, or depositing an intravenous dose
into blood rather than plasma, with the lung as the first tissue it meets --
and it puts four rows in the corpus (`pk.cmax_plasma` at 0.5, 1.0 and 3.0
mg/kg iv, and the 30 s `pk.tmax_plasma`) so that whoever adds it is scored on
it. Those rows are also the first in this corpus that are dose-ranging on the
same route in the same animals, which makes them a test of linearity as well
as of magnitude.

One caveat kept with them: arterial plasma in the first minute is the high
side of the circulation, so the comparison above is the generous one, and the
30 s timepoint is the study's first sample rather than a resolved peak.


## Four of the circuit's resting rates had no source, and three were wrong

The `electro.firing_rate_*` rows were added to score the circuit layer and
immediately did something simpler: they audited it. Every node in the rate
network carries a resting frequency as a constant, the engine solves for the
bias that makes those constants an exact fixed point, and the code calls them
"measured resting rates" -- with no citation anywhere for any of them.

Against the first five measurements this corpus has ever held:

| | constant | measured | |
|---|---|---|---|
| striatal projection neurons | 1.2 | 1.9 Hz awake (Yael et al. 2013) | 0.63x |
| fast-spiking interneurons | 8.0 | 17.5 Hz awake | **0.46x** |
| cholinergic (tonically active) | 4.0 | 4.2 Hz awake | 0.95x |
| subthalamic nucleus | 12.0 | 9.3 Hz unanaesthetised (Kreiss et al. 1997) | 1.29x |
| entopeduncular nucleus | 45.0 | 21.96 Hz **under urethane** (Darbin et al. 2016) | 2.05x |

The first four are now the measured values, with their citations in the node
table. A cited measurement in the state the model simulates -- a resting awake
rat -- beats an uncited constant, and the rows hold them in place from now on.

**The fifth was deliberately left wrong, and the reason is the preparation.**
The entopeduncular rate was recorded under urethane at 1.4 g/kg, which
depresses basal ganglia output firing, while the striatal rows above are awake.
Substituting an anaesthetised rate into an otherwise awake circuit would mix
two states inside one network to make one number agree. The node keeps 45 Hz,
the row stands at 2.05x as an open disagreement, and what it needs is an awake
rodent measurement.

A note on what these rows can and cannot do, because it would be easy to
overclaim them: a resting rate is an INPUT to this model, not a prediction, so
such a row can never be failed by the dynamics -- only by the constant
disagreeing with the literature, which is exactly what happened. The
haloperidol fold-change rows in the same module are the ones that test the
circuit's behaviour.
