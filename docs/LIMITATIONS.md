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

  **2026-12-01: three of those rows have now been replaced by primary
  measurements, and the rows were the defect.** Amphetamine at 1 mg/kg ip was
  entered as 0.085 uM against a published 0.906 uM (Slezak et al. 2018),
  morphine at 5 mg/kg as 0.31 against 2.09 (Hoekman & Ho 2011), and clozapine
  at 10 mg/kg as 1.45 against 0.857 (Baldessarini et al. 1993). The first two
  were five- to elevenfold low. So the sevenfold offset above is not one
  coherent binding-basis mismatch across fifteen compounds -- part of it is
  rows that are simply wrong, and the "read them as unbound" reading would
  have fitted the model to that error as surely as the total reading did.
  Every replacement states its binding basis and is scoreable. The remaining
  twelve consensus rows are still refused, and each one that gets a primary
  source should be expected to move by a similar factor.
- **Volume of distribution is no longer unconstrained, and the model is right
  on both compounds that constrain it.** `pk.vss` now holds two measured rat
  steady-state volumes -- haloperidol 9.6 L/kg (Cheng & Paalzow 1992) and
  cocaine 3.2 L/kg (Booze et al. 1997) -- against which the model gives 1.08x
  and 0.57x. The earlier conclusion that whole-body volume was five- to
  tenfold too small came from using dose over a measured peak as the volume,
  which is V/F at Tmax, and from an unsourced "literature rat Vss" column that
  contained human values. Two rows is not a calibration set: they are enough
  to refute a tenfold claim and not enough to fit a coefficient to.
- **Clearance is the exposure leg still missing a mechanism, and for an ester
  it is structural.** Six of the corpus's eleven measured clearances are now
  at or above hepatic blood flow (45 mL/min/kg here), so the well-stirred
  inversion is singular for more than half of them and they enter the
  calibration as lower bounds rather than values. Two are beyond any hepatic
  term at all: cocaine at 195-204 mL/min/kg (Booze et al. 1997, arterial
  sampling) and methylphenidate at 111.5 (Kotaki et al. 1988), four times and
  two and a half times the flow that delivers the drug to the liver.
  Both are esters, 35-40% of a methylphenidate dose comes back de-esterified
  (Egger et al. 1981), and a blood hydrolysis route now exists.
- **The blood hydrolysis route does not close that gap, and the measurement
  says why.** Cocaine's hydrolysis in rat blood is SLOW -- a blood degradation
  clearance of 0.056 mL/min/kg (Sukbuntherng et al. 1996), a plasma half-life
  over five hours -- so the route accounts for 0.03% of its clearance and the
  model still predicts 27 against a measured 201. Rat plasma carboxylesterase
  is about eighty times the human level but rat plasma butyrylcholinesterase,
  the enzyme for cocaine's benzoyl ester, is about thirty times LOWER
  (Rudakova et al. 2011): cocaine is a poor substrate for the esterase rat
  blood has and needs the one it lacks. Its hydrolysis is hepatic and tissue
  esterase, **and no retrieved source measures a tissue hydrolysis rate in the
  rat**, so tissue hydrolysis is a named absence here rather than a plasma
  number applied where it was not measured. Methylphenidate's blood rate has
  not been measured either, so its route reports itself absent and its
  clearance row stands as a demand for the experiment. Until a tissue rate
  exists, every ester's exposure is over-predicted by however much of its
  clearance is hydrolytic, and no fit to `pk.clearance` can absorb it without
  pushing the hepatic term past blood flow.
- **The intraperitoneal absorption cap is two to three times too fast against
  the only two measured times to peak in the corpus** -- 7 min predicted
  against 15 measured for amphetamine, 6 against 20 for morphine. It is a
  perfusion limit of ninety seconds, it binds for most compounds here, and it
  cannot simply be slowed: a sweep of it moves the whole Cmax distribution
  without narrowing it and breaks the two compounds whose Cmax currently
  agrees. The two `pk.tmax_plasma` rows exist so that this parameter is scored
  against a time rather than inferred from a concentration.
- **A releaser's regional pattern now comes from the right place, and its
  magnitude is right in the sparse terminal fields and twice too low in the
  dense ones.** Three things were wrong at once and they were compensating.

  Reverse transport was driven by `occupancy x releasing efficacy`, with the
  occupancy computed at the affinity model's dissociation constant -- the
  constant that describes *uptake inhibition*. Releasing is not uptake
  inhibition; it is a transport cycle with its own concentration-response,
  and in rat synaptosomes d-amphetamine releases dopamine with an EC50 of
  24.8 nM against the 1756 nM this model puts its binding at, and
  noradrenaline at 7.2 nM against 537 nM. At 2 mg/kg intraperitoneally the
  unbound brain concentration peaks near 1 uM, so **both carriers are
  saturated as releasers** and the drive carries no regional information. What
  the model computed instead was 36 per cent occupancy at the dopamine
  transporter against 65 at the noradrenaline one, and that difference is
  what made the cortex, whose dopamine is cleared by the noradrenaline
  transporter, come out above the striatum where the measurement puts it
  below. Release EC50s are now entered as data, per compound and per carrier,
  by exact name only: the same scaffold spans two orders of magnitude --
  fenfluramine is an amphetamine with a trifluoromethyl and releases no
  dopamine at all below 10 uM -- so a neighbour's potency carries no
  information and is refused rather than interpolated.

  Each pool's clearance is now split between its carrier, which saturates and
  which a transporter ligand takes away, and the non-carrier route, which is
  first-order because COMT's Michaelis constant for a monoamine is of order a
  hundred micromolar. That split is what makes the cortex respond *less* than
  the striatum: its non-carrier share is six times larger, so a given drive
  buys less of a rise. It also ends a real conflation, in which a
  monoamine-oxidase inhibitor got its effect by reducing the *transporter's*
  capacity.

  And reverse transport draws on a store of measured size, replaced at a
  measured rate, which is what makes the response peak and decay instead of
  rising to whatever the gain implies.

  | pool | before | now | measured |
  |---|---|---|---|
  | dopamine, dorsal striatum | 12.9x | 6.74x | 11.5x |
  | dopamine, accumbens | 12.4x | 6.51x | 13.5x |
  | dopamine, cortex | 26.1x | 8.68x | 8.8x |
  | noradrenaline, cortex | 31.2x | 9.63x | 9.4x |

  The geometric-mean fold error over the four falls from 1.86x to 1.37x, and
  the time to peak moves to twenty-one minutes against a measured twenty to
  thirty with nothing fitted to it. The regional ordering is still wrong:
  cortical dopamine comes out above striatal, 8.75-fold against 6.85, where
  the corpus has 8.8 against 11.5. The cortex-to-striatum ratio has gone from
  2.02 to 1.28 against a measured 0.77, so the error is down by about two
  thirds and has not changed sign.

  **That ordering error is not a separate defect.** Replacing the one global
  gain with the value each pool implies reproduces all four measurements, so
  the whole of the ordering error is the spread in those implied gains. Five
  physical quantities were tested as a regional scaling and three are worse
  than no regional term at all; the one that improves on it is a square root
  of a ratio whose first power over-predicts, which is a fitted exponent
  rather than a mechanism. The saturating translocation cycle that would do it
  honestly does not survive its own arithmetic, because cytosolic
  concentration is content per unit terminal volume and a sparse field has
  proportionally less of both. `docs/VALIDATION.md` has the table. What would
  settle it is a releaser dose-response within one region, which separates a
  gain from a saturation, and the corpus has one dose per region.

  What remains, then, is a 2.4-fold spread in the gain the four pools
  separately imply --
  4.87 and 5.92 in the two dense fields, 2.72 and 2.43 in the two sparse ones
  -- so a single fitted gain of 3.7 leaves the dense fields about twice too
  low. That is a residual with a stated size, not a cancellation.

  **The gain is fitted, and `docs/VALIDATION.md` says what that costs.** The
  dialysis magnitude domain is calibration for it and no longer a test of it.
  The spread above is what tests it, and the other domains stay held out.
- **The organism is no longer pharmacologically inert to anything the corpus
  can describe, and the four targets that took are new.** Twenty of the
  corpus's eighty-three compounds used to engage nothing at all, 138 rows
  between them. Widening the applicability gate would not have helped: for
  eight of them the receptor did not exist. There is now a cyclooxygenase, in
  both isoforms, an alpha-2-delta calcium channel subunit and a barbiturate
  site distinct from the benzodiazepine one, which takes the model to 56
  targets. Three compounds remain inert and two of them cannot be otherwise:
  vehicle has no structure and neither does lithium, which is an ion. The
  third is valproate, which needs targets this model does not have -- histone
  deacetylase and the GABA transaminase -- and 5 rows depend on it.

  Two of the new targets arrived below the floor of three annotated ligands
  that the affinity model requires before it will build a process, which is a
  floor worth having: two points cannot distinguish a trend from a
  coincidence. Both were filled out with congeners and, more usefully, with
  explicit inactives. GABA and vigabatrin are entered as non-binders at the
  alpha-2-delta subunit and barbituric acid as a non-binder at the barbiturate
  site, because the structure-activity line in both classes is sharp -- a
  3-alkyl substitution on the amino-acid backbone, a 5,5-dialkyl substitution
  on the ring -- and the molecules that sit just outside it are what stop the
  model predicting that every small amino acid is a gabapentinoid.

- **The barbiturate site is modelled as a separate population on the same
  receptor, and that is a simplification with a known edge.** A benzodiazepine
  raises the frequency of channel opening and cannot act without GABA, so its
  effect saturates; a barbiturate prolongs the open state and at high
  occupancy gates the channel directly, which is why one is survivable in
  overdose and the other is not. Two populations capture the different
  pharmacology and the different ceiling. What they do not capture is that the
  two sites are on one channel, so the model will not reproduce the
  interaction between them, and a benzodiazepine-barbiturate combination is
  outside what it can say.

- **The dorsal horn exists, and four things about it are weak enough to name.**
  The pathway is new and it is the shallowest subsystem in the model, so the
  places it will break are worth stating before anyone relies on it.

  *The functional-affinity shift is the load-bearing assumption.* A circuit
  effect is driven by a functional EC50 a hundredfold above the binding
  constant, on the standard ground that a displacement assay reports affinity
  for the high-affinity G-protein-coupled state. Without something of that
  kind the engine cannot have a dose-response at all -- mu occupancy is 98 per
  cent at the lowest morphine dose in the corpus -- but a single global factor
  across every modulator is certainly too crude, and one hundred is the middle
  of a range that spans ten to a thousand. What would settle it is a measured
  occupancy and a measured effect at the same dose for any one of these
  ligands.

  *Two gains are fitted.* The spinal and supraspinal opioid gains are
  calibrated against the morphine tail-flick series, so the analgesia
  magnitude domain is calibration for them and not a test of them.

  *The preparations are switches, not injuries.* Inflamed and nerve-injured
  are each a single sensitisation number, set before dosing and held. There is
  no carrageenan time course, no subunit upregulation with its own kinetics,
  no loss of inhibitory interneurons, and no spread to the uninjured side. The
  model therefore cannot say anything about how allodynia develops, only about
  a drug given to an animal that already has it.

  *Descending control is read from forebrain-declared pools.* The
  noradrenaline and serotonin pools carry no region list, which in this model
  means every site whose endogenous ligand they are, the spinal cord
  included -- so the tone the dorsal horn reads is not a proxy. But it is one
  pool for the whole of each, so spinal and forebrain monoamines rise and fall
  together, and a drug that acted on one and not the other would be
  misrepresented.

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
ligands each of the 56 targets has, and a target with fewer than three gets no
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

## Five readers were reading the wrong instant

Every corpus row states the interval it was measured over, and a simulation
serving it runs twenty minutes past that interval so the exposure rows sharing
the same run get their elimination phase. Five readers ignored the interval
and read the organism at the end of the run instead -- dialysis, occupancy,
physiology, endocrine, and the ethogram -- and locomotion was comparing an
eighty-minute distance with a sixty-minute measurement. All six are fixed and
VALIDATION.md records what each was worth; the occupancy one was the largest,
at 0.137 mean absolute occupancy error against 0.078.

The ethogram readers -- rearing, head twitch, wet-dog shake, yawn, grooming,
freezing, social interaction, stereotypy, tremor -- were the last of them,
and the hardest, because those quantities are accumulated in the discrete
state rather than in the integrated vector and there was no trajectory to
difference. They are scored from the behavioural process's own bout sequence
now, which answers an interval exactly rather than approximately: the time in
a state is the overlap of the interval with that state's bouts, and the
entries are the transitions into it that fall inside it. That mattered most
here of anywhere, because the behaviour windows are the narrowest in the
corpus -- `(20, 25)` and `(30, 35)` minutes appear 29 times between them --
so the run was often ten times the interval being scored.

What remains: the arena, gait, cognition and catalepsy readers take whole-run
or end-of-run figures. The arena occupancy and the gait report are
summaries the engines only produce once, and the cognitive tasks are scored
as task outcomes rather than as time series, so for those the window is not a
statistic that can be taken -- it would need the engine to run the task in
the window. They are listed here rather than quietly read as if the interval
had been honoured.

## Every simulation used to leak about six gigabytes, in SciPy (fixed)

Kept because the measurement is the useful part, and because the first
diagnosis prescribed a fix that would have made it worse.

`solve_ivp(method="LSODA")` does not release the Fortran solver's work arrays.
The arrays are `rwork` in `scipy/integrate/_ode.py`, sized
`22 + (max_order_s + 4) * n + n * n` doubles, so the cost is dominated by the
dense Jacobian term and scales as the square of the state count: about 2 MB
per call at 728 states. `gc.collect()` does not recover it -- 2200 isolated
calls retained 4.3 GB, of which an explicit collection returned 87 MB -- so it
is not a reference cycle waiting on the collector. Under `tracemalloc` a
540-interval run held **1081 live `rwork` blocks totalling 952 MB**, one pair
per interval, every one still reachable.

Since the orchestrator restarts the solver at every macro event, a multi-hour
run makes thousands of these calls, and this was the single largest memory
cost in the system -- the reason the whole corpus could not be scored in one
pass, and the reason a worker count above two or three was unsafe on a 16 GB
machine.

The fix is one `scipy.integrate.ode` reused for the whole run, restarted
between intervals by setting LSODA's ISTATE back to 1 in place
(`Orchestrator._restart`). Measured per run, each in its own process:

| run | states | intervals | before | after |
|---|---|---|---|---|
| cellular, 1 h, vehicle | 465 | 2160 | +3784 MB | +3 MB |
| integrated, 140 min, haloperidol 0.5 mg/kg sc | 728 | 16800 | +6345 MB | +11 MB |

A three-hundred-fold reduction, and about 4% faster rather than slower.

**The restart has to be in place.** There are three ways to re-initialise, and
the obvious one -- the documented public `set_initial_value` -- is *worse than
the problem*, because it calls `lsoda.reset`, which is what allocates `rwork`.
Measured over 2000 intervals at n=728, one strategy per process:

| strategy | high-water |
|---|---|
| a new `solve_ivp` per interval | +6898 MB |
| one `ode`, `set_initial_value` per interval | +7510 MB |
| one `ode`, ISTATE set back to 1 in place | **+4 MB** |

Switching solver was not the answer either: BDF on the same organ run had not
finished in ten minutes against LSODA's 8.8 seconds.

Two cautions attach to the fix. It reaches past SciPy's public API, so the
layout it depends on is verified when the integrator is built and reuse
disables itself with a note if a future SciPy moves ISTATE; `rattus` then uses
more memory rather than producing a wrong trajectory, and a test breaks the
layout deliberately to check that path. And **it changes run output slightly**:
re-initialising in place and constructing a new integrator give different
internal step sequences, so trajectories move by roughly what the tolerance
permits -- about 1e-3 relative on the slowest-converging block (`cog.value`)
and 2e-5 on an accumulating integral (`body.distance`). Both paths were
measured against a tight-tolerance reference and are equally far from it, so
this is slop the tolerance already allowed, not accuracy lost. It does mean a
number quoted from a run before this change can differ in its third decimal
from the same run after it.

## The tolerance does not control the small compartments

Found while checking the integrator change, and more consequential than it was.

`atol` is set per block, and `pk.amount` carries one value, 1e-3, for all
eighteen compartments. Two seconds after a 0.5 mg/kg subcutaneous dose those
compartments span 1e-8 to 1e-3, so for the smaller ones the tolerance permits
an absolute error far larger than the quantity itself:

| compartment index | amount at t=2 s | atol | relative error permitted |
|---|---|---|---|
| 16 | 2.8e-8 | 1e-3 | 35000x |
| 12 | 8.2e-5 | 1e-3 | 12x |
| 5 | 2.8e-3 | 1e-3 | 0.36 |

Against a reference integration at `rtol=1e-11` the shipped settings are about
**1e-2 relative** on those compartments -- a thousandfold worse than the
`rtol=3e-5` the orchestrator asks for, because for these variables `atol`, not
`rtol`, is binding. The error control is effectively absent where the drug has
only just begun to distribute.

The two compartments that are actually uncontrolled are the small ones. At
the end of a 140-minute run:

| compartment | volume | amount | relative error permitted | concentration error permitted |
|---|---|---|---|---|
| `brain_vascular` | 0.043 mL | 2.5e-3 nmol | 40% | 23 nM |
| `parenteral_depot` | -- | 2.6e-3 nmol | 38% | -- |
| `brain` | 1.38 mL | 3.0e-1 nmol | 0.33% | 0.7 nM |
| `plasma` | 7.80 mL | 3.5e-1 nmol | 0.29% | 0.1 nM |

23 nM of permitted error in the brain's vascular space is large next to
haloperidol's D2 affinity of about 1 nM, so this looked as though it ought to
matter.

**It does not, and that is the point of recording it.** The same simulation
run with `rtol` tightened by four orders of magnitude moves no endpoint the
scorecard reads:

| quantity | shipped vs 10000x tighter |
|---|---|
| receptor occupancy, worst of 201 sites | 1.0e-4 (the reported rounding) |
| `plasma_cmax_uM`, `plasma_tmax_h` | 1.2e-4 relative, 0 |
| `brain_auc_uM_h`, `plasma_auc_uM_h` | 3.4e-5, 7.5e-5 relative |
| every other exposure endpoint | <= 4e-4 relative |

Against a corpus whose median occupancy error is 0.176, a 1e-4 solver
difference is four orders of magnitude below the signal. The uniform `atol` is
still wrong in principle -- it should be derived from each compartment's
volume, since every consumer divides by volume to get a concentration, and
`StateLayout.atol` takes one scale per block rather than per variable -- but
fixing it would buy no accuracy, so it is a robustness item and not an
accuracy one. It is written down here so that it is not rediscovered and
mistaken for a lead.

## The same quantity is stored twice, and two of them disagree

`fraction unbound in rat plasma` lives in two places that serve different
roles, and nothing checks that they agree:

* `reference.FU_PLASMA_REFERENCE` is handed to `derive_disposition` as a
  **measured override**, so it is the number the simulation actually runs on;
* the `pk.fu_plasma` rows in `data/literature/pkinetics.py` are the corpus,
  which `calibrate.fit_fu` trains the fu *prediction* on and which the
  scorecard scores that prediction against.

Ten compounds appear in both. Eight agree to the digit. Two do not:

| compound | handed to the simulation | corpus row | ratio |
|---|---|---|---|
| fluoxetine | 0.05 | 0.015 | 3.3x |
| diazepam | 0.04 | 0.14 | 3.5x |

Eight exact matches and two large mismatches is the signature of one table
having been meant to mirror the other, with two entries left behind -- not of
two independent measurements.

The consequence is not cosmetic. Because the scorecard scores the *predicted*
fu against the corpus row, while the simulation runs on the override, a
compound can be simulated at a free fraction its own corpus row contradicts
and no domain reports anything. Fluoxetine is simulated with 3.3x more free
drug than its corpus row allows, and diazepam with 3.5x less.

**Diazepam resolves from primary data.** Equilibrium dialysis in rat plasma
gives about 86% bound, so fu is about 0.14, against about 98.5% bound and fu
about 0.015 in man; rat binding of diazepam is genuinely weaker than human.
The corpus row is right and the override is wrong, so diazepam has been
simulated with several-fold too little free drug.

**Fluoxetine does not resolve, and the direction matters.** There is no
measured rat fu to hand: human plasma is about 94% bound (fu about 0.06), and
the only rat-specific figure available is a predicted 0.087. Both contradict
the corpus row of 0.015. This is deliberately left alone rather than
corrected, because correcting it would be self-serving: the model
over-predicts SERT occupancy for fluoxetine (0.93 against an observed 0.35),
and adopting the corpus's lower fu would cut the free concentration 3.3x and
remove a large part of that error. An error that disappears when you adopt
whichever of two conflicting in-house numbers flatters the model has not been
fixed. It needs a measured rat value from primary literature, and until there
is one the SSRI occupancy residuals cannot be attributed to the model rather
than to its inputs.

This bears directly on the largest block of error in the scorecard: the four
worst scored observations are SSRI SERT occupancies, and all four over-predict
in the same direction.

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

## A failed checkpoint destroys the pass it was meant to protect

The first complete whole-corpus pass died at simulation 420 of 442, after two
and a half hours, with `OSError: [Errno 28] No space left on device` raised
from `_write_cache`. The machine's disk had filled.

The atomic write did its job: `twin_cache.json` still held its last good
checkpoint, 400 runs, and the pass resumed from it and finished in twenty
minutes. Nothing computed was lost. But the *scorecard* was lost, and the pass
was 95% done.

Two things are wrong, and neither is the disk.

**A checkpoint failure is treated as fatal.** `note()` calls `_write_cache` on
every twentieth run with no exception handling, so an unwritable cache aborts
the run it exists to protect. A checkpoint is an optimisation: failing to write
one should be reported and the pass should carry on, because the alternative is
exactly what happened -- losing the result to protect the cache of it. The
guard belongs around the write, with the failure surfaced in the report rather
than swallowed, so a pass that could not checkpoint is not silently believed to
have been resumable.

**The write needs as much free space as the cache is large.** Writing to
`<name>.partial` and renaming means the old and new copies coexist, so a
121 MB cache needs 121 MB free to check in. That is the correct way to get
atomicity and it should not change, but it doubles the requirement at the worst
moment, and the cache grows with every run. At 442 integrated runs the file
reached 121 MB of JSON at `indent=0`. Compressing it, or writing new runs
incrementally rather than rewriting the whole file at each checkpoint, would
remove the problem; either changes the cache format, which invalidates the
fingerprint and discards every cached run, so it must be done when no pass is
pending.

Neither is fixed here, for that reason: the fingerprint hashes every `.py` in
the package, so editing `twin.py` to fix this would have thrown away the 400
runs the fix exists to protect.
