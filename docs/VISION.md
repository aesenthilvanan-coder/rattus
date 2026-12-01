# Vision: reconstructing the organism, not approximating its outputs

## What this project is, stated against what it is not

RattusOS is an attempt to rebuild *Rattus norvegicus* as a working physical
and biological object inside a computer: molecules, receptors, cells, tissues,
organs, circuits, hormones, metabolism, posture, movement, behaviour, and the
laws that couple them. A compound enters the organism through the same route a
real one would, is distributed by the same mass balance, binds to the same
receptors, changes the same second messengers, moves the same circuit nodes,
shifts the same transmitter pools, and comes out as a change in an ethogram —
because each of those steps is a mechanism that was built and can be inspected,
not a learned mapping from dose to outcome.

The distinction is not stylistic, and it is the whole engineering premise, so
it is worth being exact about the alternative being rejected.

A species-scale foundation model trained on the published rat literature learns
the *conditional distribution of reported outcomes given reported
interventions*. It is extremely good at a specific thing: interpolating within
the manifold of experiments that have already been done. It fails in the one
place that matters here, and fails silently. A genuinely novel compound is, by
construction, off that manifold: its substructures, its target profile, its
partition behaviour, or its interaction with a transporter has no neighbour in
the training set. A learned model answers anyway, with a confident number drawn
from whatever nearby chemistry it has seen, and nothing in its internals
distinguishes "this follows from what I know" from "this is an extrapolation I
cannot support." There is no causal chain to audit, because there is no causal
chain.

A mechanistic reconstruction behaves differently when it is out of its depth,
and that is its principal advantage over a predictor of equal accuracy. Asked
about an unseen compound, it must route the intervention through named physical
steps, and each step either has a basis or does not. The structure gives a
partition coefficient and a set of ionisable centres by rule; the affinity
model either recognises the chemotype or declines to invent an affinity for it;
the transporter either recognises the molecule as a substrate or does not. Where
a step is unsupported the simulation says which step, and the report names it as
the weakest link in the chain. A prediction and its own competence assessment
come from the same computation.

The corollary is an architectural rule the codebase enforces rather than
documents: **nothing below the molecular engine is told which compound was
given.** The behaviour engine cannot see a name, a class label, or a dose. It
sees transmitter concentrations, receptor occupancies and circuit firing rates,
and nothing else — enforced by a test that parses the engine's AST and fails if
the compound identity is reachable from it. This is what makes a behavioural
prediction evidence of anything: the only path from "haloperidol" to
"catalepsy" runs through D2 occupancy, indirect-pathway drive and output-nucleus
firing, so if the catalepsy appears, the mechanism produced it. Remove that
rule and the model can be right for reasons that will not transfer to the next
molecule, which is the only molecule anyone cares about.

## The organism as one coupled system

At any instant the animal is one state vector. Every engine writes into its own
named blocks of it and reads whatever else it needs by name, so the organism is
a single system

    dX/dt = Phi(X, U, E, Theta)

with `U` the interventions, `E` the environment and `Theta` the parameters —
integrated by a stiff solver, addressed as biology
(`state.at("rec.occ_drug", "D2@dorsal_striatum")`).

This is the load-bearing commitment, and the reason the project is not a
federation of models with an orchestration layer. Cross-scale coupling is not
message passing between simulators; it is one Jacobian. When the receptor
engine reads striatal dopamine it reads the same number, at the same instant,
that the neural engine's derivative is currently producing — resolved to an
index once, at build time, then read straight out of `y` during derivative
evaluation. No value is latched at the last tick, so no feedback loop is
quietly broken by a lag that nobody chose. A drug that raises dopamine, thereby
raising autoreceptor occupancy, thereby reducing release, closes that loop
within the integration step, not a tick later.

Three further mechanisms make the single-system claim survivable at this scale:

- **Multirate operator splitting.** Receptor binding equilibrates in
  milliseconds, cAMP in a second, firing rates in tens of milliseconds,
  transcription in an hour, elimination in hours. Each engine declares a tick
  rate; the clock builds the exact union of tick times, integrates continuously
  between them and applies discrete updates at those instants. A tick rate is
  therefore both a modelling statement and a cost decision, and it is recorded
  as such.
- **A pre-derivative algebraic pass.** Variables whose relaxation is always
  fast relative to everything else are not integrated; they are solved before
  each derivative evaluation, so every engine in that pass sees one consistent
  set of them. Receptor occupancy is at equilibrium unless its off-rate is slow
  enough to matter; cAMP is algebraic. These are model reductions with stated
  validity conditions, not numerical conveniences, and the conditions are
  checked.
- **Invariants as conservation laws.** The PK engine carries amounts, not
  concentrations, so `sum(compartments) + cleared == administered` holds
  exactly and is asserted after every macro step. An arithmetic error in flux
  bookkeeping becomes an immediate failure rather than a plausible-looking
  concentration that propagates into a behavioural claim.

## What is established, what is inferred, what must be discovered

The honest version of this project's epistemics has three tiers, and keeping
them apart is the difference between a reconstruction and a very elaborate
guess. Every parameter in the system carries a provenance tag, and the audit
counts them by class, so the tiers are a property of the artefact and not of
the prose about it.

**Tier 1 — established, and imported rather than inferred.** Physical and
chemical law: mass balance, diffusion, the Henderson-Hasselbalch relation,
Michaelis-Menten kinetics, the well-stirred liver model, receptor occupancy
from mass action, rigid-body dynamics for the limb. Measured anatomy and
physiology: organ masses and blood flows, body composition, receptor
distributions, resting transmitter concentrations from microdialysis, baseline
firing rates, plasma hormone levels. Measured molecular facts: affinities at
characterised targets, substrate relationships at characterised transporters,
tissue binding. These enter as data with a citation, and the model's job is to
be consistent with them, not to learn them.

**Tier 2 — inferred, by rule or by constrained fit, and therefore scoreable.**
Properties of a molecule nobody has measured: logP, ionisation constants,
topological descriptors, fraction unbound, blood-to-plasma ratio,
brain-to-plasma unbound partitioning, intrinsic hepatic clearance, recognition
as a transporter or efflux substrate. Affinity at a target for a chemotype that
has been characterised but not for this exact molecule. These are the predictions
that decide whether the organism is right about a new compound, so the
discipline around them is strict and deliberately uncomfortable:

- Error is reported as leave-one-compound-out error, never as training fit. A
  number that describes how well a fit reproduces the points it was fitted to
  describes nothing about the next molecule.
- Signs are fixed a priori from the physical argument, before any fitting.
- A fit that generalises worse than the mechanistic prior it would replace is
  rejected, and the prior is retained. This has happened and is recorded: total
  brain partitioning still uses its Poulin-Theil prior, because improving the
  ionisation model made the theory better than the fitted scale.
- Winning on held-out error is necessary and not sufficient, and intrinsic
  hepatic clearance is the case that shows why. Nine clearance observations
  cannot support a structure-clearance model: an intercept alone generalises
  better than any structural term added to it -- held out, 1.02 log units
  against the prior's 1.31 -- so the rule above selects the intercept,
  and the honest consequence is that every compound is assigned the same
  intrinsic clearance and comes out near flow-limited. The selection is
  correct and the resulting model is uninformative, which is a statement
  about how little clearance data exists rather than about the fit. A
  degenerate winner has to be reported as degenerate, because the error
  figure alone conceals that the mechanism has stopped discriminating.
- A gain is never tuned against the endpoint it is then scored on. This is the
  one rule whose violation would be invisible in every summary statistic and
  would invalidate the entire exercise.
- Structural recognition rules (efflux substrate scoring, substituent
  increments on ionisation constants) are formulated from published
  physical-organic argument and then scored against data they did not see.
  Outliers are documented as outliers, not absorbed into a coefficient.

**Tier 3 — not yet reconstructed, and named.** Functional efficacy is the
weakest link in the chain and is stated as such: an affinity can be predicted
from structure far better than an agonist's intrinsic activity and bias at a
receptor can. Intrinsic activity at a receptor is still inferred from the
annotated activity of chemical neighbours, which is interpolation on the
training manifold and fails exactly where it matters; the only part of it that
has been lifted out is transporter substrate status, which was the sharpest
case — whether a molecule is carried *through* a monoamine transporter, and so
reverses it and releases transmitter, or merely occupies it, changes the
predicted dopamine response by roughly an order of magnitude, and it is now
recognised from the substrate pharmacophore rather than looked up. Receptor
efficacy has no equivalent rule yet, and the attempt is recorded rather than
pending: the message-address hypothesis separates agonists from antagonists at
the aminergic receptors with effect sizes around one standard deviation, and
the two-threshold rule that follows scores 78.6 per cent compound-wise against
a 73.8 per cent majority-class baseline, recognising 9 of 27 agonists. Eighteen
distinct annotated agonists cannot support a classifier whatever features are
chosen, so this item is blocked on measurements and not on work.
`docs/VALIDATION.md` has the numbers. Whole domains must not be answered by
analogy, and the mechanism is the only thing that gets one out of tier 3:
nociception was excluded from scoring by name, with the planner refusing to
schedule simulations for an endpoint no reader could score, and it left that
tier when a dorsal horn was built — not when the wording was softened. The
register of unrepresented domains is empty for the first time, which is a
statement about this list being short and shrinking rather than a claim that
the pathway is good; what it is worth is in `docs/VALIDATION.md`, including
the two gains in it that are fitted. Immune, metabolic and endocrine
reconstruction is present but shallow relative to the neural and
pharmacokinetic subsystems. The cell-level wiring of the circuit is a
constrained reduction, not a connectome. Development, ageing, the microbiome,
and chronic adaptation beyond transcriptional timescales are absent.

A reconstruction's claim to replace an experiment rests on tier 3 being short,
explicit, and shrinking. It does not rest on tier 2 being accurate, because
tier 2's accuracy can be measured and reported; tier 3 is where a wrong answer
can be produced with no warning. So the roadmap is written against tier 3, and
the register of what is excluded is a primary artefact, not an appendix.

## How a novel intervention actually propagates

The test of the architecture is what happens to a molecule the model has never
seen. There is exactly one path, and no shortcut around any step:

1. **Structure.** The SMILES is parsed into atoms, bonds, rings — a correct
   minimal cycle basis, because ring membership decides ionisation class,
   lipophilicity typing and every partition coefficient downstream — and into
   descriptors.
2. **Physical chemistry.** Partition behaviour and ionisation constants come
   from rules with published provenance. Nothing here is per-compound
   knowledge, and a test asserts the source contains no compound names.
3. **Disposition.** Fraction unbound, blood-to-plasma ratio, tissue
   partitioning, unbound brain partitioning as passive permeation divided by an
   efflux ratio, intrinsic clearance inverted through the well-stirred liver.
   Flow-limited observations are treated as censored data, not discarded.
4. **Exposure.** Route-specific administration into a mass-conserving
   physiological compartment model, giving a concentration time course in every
   tissue the rest of the organism will read. Route-specific means the barrier,
   not a label: an intraperitoneal dose crosses a single mesothelial layer into
   the portal circulation and an oral one crosses the gut epithelium, so they
   absorb at different rates from different depots, and what an oral dose fails
   to absorb is excreted rather than deleted from the mass balance.
5. **Molecular interaction.** Affinity at each of the characterised targets,
   from the chemotype model — which declines rather than extrapolates when the
   molecule is unlike anything it was built from. At a transporter, whether
   the molecule is *translocated* or merely bound is decided by the substrate
   pharmacophore, so a novel arylalkylamine is predicted to reverse the
   carrier because of its shape rather than because something similar to it
   was once annotated. Transport and clearance act through the carrier's own
   capacity rather than as absolute rates, so an inhibitor's effect scales
   with how much of that carrier there is.
6. **Receptor occupancy.** Mass action per receptor population per anatomical
   site, against the transmitter concentration the simulation is actually
   carrying, with desensitisation solved self-consistently with the baseline.
7. **Cellular signalling.** Second messengers per cell population, with
   G-protein coupling derived from the target table rather than entered twice.
8. **Circuit.** Firing rates across the node-and-projection network, with
   transmitter release and clearance as dynamic pools whose release
   coefficients were calibrated against uninhibited clearance capacity.
9. **Systemic, endocrine, immune, biomechanical response.** Cardiovascular and
   respiratory variables, hormone axes, inflammatory state, and a limb model
   that produces gait rather than scoring it.
10. **Behaviour.** An ethogram, computed from circuit and transmitter state,
    blind to everything above step 5.

Each arrow is a mechanism with parameters that carry provenance, and the
causal trace records what each engine concluded and on what evidence, so a
behavioural prediction can be read backwards to the molecular step that caused
it. When the chain's weakest link is an invented efficacy or an unrecognised
transporter interaction, the result says so, and that sentence is part of the
prediction.

## What would make this a replacement, and why running it is not that

The objective is a computationally functional replacement for live rat
experimentation. That objective is a regulatory and evidentiary claim, not a
software milestone, and the project's own rule is that internal evidence can
never move it. No amount of held-out accuracy computed here licenses the word
"validated"; the replacement register is moved by prospective, blinded
validation against experiments whose results were not available when the
prediction was locked, and by a formal qualification route such as FDA ISTAND.
Locked predictions exist in the codebase for exactly this reason, with tamper
detection, so that a prospective claim can be made in a form that cannot be
revised after the fact.

What internal work *can* do, and what the rest of this repository is about, is
make the organism mechanistically honest enough to be worth submitting to that
test: shorten tier 3, keep tier 2's held-out error falling, and ensure that
every number the system produces arrives attached to the chain of physical
steps that produced it and the name of the step that could be wrong.

See `ARCHITECTURE.md` for how the coupling is implemented, `VALIDATION.md` for
the current held-out numbers and how they were obtained, and `LIMITATIONS.md`
for the current contents of tier 3.
