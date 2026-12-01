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
