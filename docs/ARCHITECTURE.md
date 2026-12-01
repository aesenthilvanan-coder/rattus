# Architecture

## The central operating principle

At any moment the organism is one vector. `StateLayout` hands out named slices
of it at build time; every engine writes into its own blocks and reads whatever
else it needs by name. The whole organism is therefore a single coupled system

    dX/dt = Phi(X, U, E, Theta)

that a stiff solver can integrate, while remaining addressable as biology:
`state.at("rec.occ_drug", "D2@dorsal_striatum")`, `state.named("neural.rate")`.

What the orchestrator adds on top is the part the equation hides:

- **Multirate operator splitting.** Each engine declares a `tick_hz`. The clock
  builds the exact union of tick times, integrates the continuous system between
  consecutive times, then applies the discrete updates due at that instant.
  Tick times are integration boundaries, so a tick rate is a cost decision as
  well as a modelling one.
- **A pre-derivative algebraic pass.** `pre_rhs` runs before every derivative
  evaluation and solves the quasi-steady-state variables, putting the result in
  `ctx.fast` so all engines in that pass see one consistent set of values.
- **Invariants.** Conservation laws are registered as callables and checked
  after every macro step. Drug mass balance is the sharp one: because the PK
  engine carries amounts rather than concentrations, `sum(compartments) +
  cleared == administered` is exact, and any error in the flux bookkeeping
  shows up immediately instead of as a plausible-looking concentration.
- **Causal trace and parameter audit.** Engines record what they concluded and
  on what evidence. The report renders the chain; the audit counts parameters
  by provenance class.

## The subsystem contract

```python
class Engine(Protocol):
    name: str
    params: ParamSet
    tick_hz: float | None
    order: int

    def declare(self, layout) -> None:   # register state blocks
    def wire(self, layout) -> None:      # resolve indices into others' blocks
    def pre_rhs(self, t, y, ctx) -> None # solve algebraic variables
    def initialise(self, state, ctx)     # self-consistent baseline
    def rhs(self, t, y, dy, state, ctx)  # add continuous derivatives
    def tick(self, t, dt, state, ctx)    # discrete update at own rate
```

`wire` is what makes cross-scale coupling cheap and lag-free: the receptor
engine resolves the index of `neural.da` once, then reads dopamine straight out
of `y` inside the derivative, rather than receiving a value latched at the last
tick.

- **Sweeps run one simulation per process.** `core.parallel.run_tasks` is the
  only way a scorecard pass or an ensemble reaches the machine's cores. It is
  not a process pool, for a reason worth keeping: a pool deadlocks when a
  worker is killed abruptly, because the child can die holding the lock on the
  queue the parent reads, and a sweep that hangs cannot be told apart from one
  that is still working. Here every task ends in a result, an error, or a
  deadline the parent enforces. It also bounds memory, which a long pass
  otherwise exhausts.

`python -m rattus coupling` probes the Jacobian at several states and prints
which state blocks actually influence which. That is the assembled organism's
real coupling graph, as opposed to the one the design intended.

## Information flow for one intervention

```
CompoundSpec(name, smiles, doses, measured_*)
  |
  v
MolecularEngine.register ------ descriptors, calibrated logP, fingerprint
MolecularEngine.profile  ------ per-target GP: pKi mean + sd + similarity
  |                             applicability gate; efficacy from neighbours,
  |                             and at a transporter, substrate status from the
  |                             pharmacophore where neighbours cannot carry it
  |                             -> Interaction(kon, koff, tau, mechanism)
  v
derive_disposition ------------ fu, Kp by tissue, Kp,uu, PS_in/PS_out,
  |                             CLint, CL_renal, ka.  Kp,uu is passive
  |                             permeability divided by an apparent
  |                             P-glycoprotein efflux ratio, so a transporter
  |                             liability lowers brain exposure without
  |                             touching the plasma model
  v
PharmacokineticsEngine -------- amounts in 18 compartments; publishes unbound
  |                             brain and plasma concentration from state.
  |                             Two depots: an injected dose crosses the
  |                             peritoneal mesothelium about twenty times
  |                             faster than an oral one crosses the gut, both
  |                             draining portally so first pass applies to
  |                             both
  v
ReceptorEngine ---------------- occupancy ODE (slow ligands) + competitive
  |                             equilibrium (fast ligands); operational
  |                             response relative to endogenous baseline
  v
CellularEngine ---------------- Gs/Gi/Gq projection matrices -> cAMP, PKA,
  |                             DARPP-32, Ca -> excitability multiplier
  |-----> GenomeEngine -------- transcription -> protein -> receptor number
  v
NeuralEngine ------------------ rate network fixed point; dopamine release,
  |                             uptake, autoreceptor control, releaser efflux;
  |                             receptor-gated corticostriatal plasticity
  |-----> SystemicEngine ------ baroreflex, temperature, QT
  |-----> NociceptionEngine --- afferent drive -> dorsal horn: prostaglandin
  |                             sensitisation, NMDA wind-up, segmental opioid
  |                             and cannabinoid inhibition, alpha-2-delta
  |                             reduction of evoked transmission, and
  |                             descending inhibition read from the *spinal
  |                             transmitter pools the NeuralEngine already
  |                             solves* -- so a reuptake inhibitor becomes an
  |                             analgesic with nothing entered for it.  Driven
  |                             by occupancy x intrinsic efficacy against a
  |                             functional EC50, not by the binding constant:
  |                             mu occupancy is 98% at the lowest analgesic
  |                             dose, so nothing computed from it can be
  |                             graded.  The preparation -- naive, inflamed,
  |                             nerve-injured -- is part of the simulation
  v
BiomechanicsEngine ----------- CPG frequency and amplitude -> hip excursion
  |                             (from the calibrated limb model) -> stride ->
  |                             target speed -> body speed with inertia
  v
BehaviourEngine -------------- 8-state CTMC over internal state only
  |
  |<---- EnvironmentEngine ---- position, walls, objects, resources
  |<---- SensoryEngine -------- state-dependent afferent gain
  |<---- CognitiveEngine ------ value map, novelty, action selection
  v
endpoints + causal trace + limiting steps + uncertainty
```

The loop closes at the bottom: behaviour sets whether the body moves, the body
moves through the world, the world changes what is sensed, sensation changes the
circuit, and the circuit changes behaviour. A compound that reduces movement
therefore also reduces sensory input, energy expenditure and the opportunity to
learn, rather than only reducing a locomotion score.

## Resolution

`ExperimentConfig.resolution` selects which engines are assembled:

| resolution | engines | use |
|---|---|---|
| `molecular` | PK, receptor | exposure and occupancy only |
| `cellular` | + cellular, genome | signalling and transcription |
| `organ` | + neural, systemic | circuit and peripheral physiology |
| `integrated` | + biomechanics, world, senses, cognition, behaviour | behavioural endpoints |

A question about D2 occupancy does not need a simulated arena, and
`--resolution molecular` runs roughly twenty times faster. This is the
adaptive-resolution principle applied at the level of which subsystems exist,
not just how finely they are integrated.

## Keeping declared breadth off the solver

The organism *declares* 553 receptor populations, 64 cell populations, 51
circuit nodes and 11 transmitter pools. A naive formulation of that is well
over two thousand differential equations, and an implicit method would then
spend two thousand derivative evaluations refreshing one Jacobian. The
integrated model actually hands the solver **717** state variables, and most
of the reduction is exact rather than approximate.

**Receptor populations are partitioned, not truncated.** `ReceptorEngine._partition`
splits them three ways:

- a ligand dissociating faster than 2/s is at equilibrium with its
  concentration at all times, so its occupancy is solved from competitive
  equilibrium,
- a population with no drug interaction and a *static* endogenous tone has a
  response that is constant for the entire simulation, so its contribution to
  every downstream deviation is identically zero,
- desensitisation can only change where an agonist's occupancy changes.

For a vehicle animal that leaves 159 of 515 integrated; for clozapine, with
sixteen interactions, 229. `rattus describe` prints the split. The partition is
decided from *nominal* parameter values rather than sampled ones, so the state
layout is identical across the members of an uncertainty ensemble and the
members are comparable.

**cAMP is algebraic.** Cyclic AMP equilibrates in well under a second while
the receptor occupancy driving it changes over minutes. Clearing the
Michaelis-Menten denominator gives `C = Km*P/(V' - P)` with `V'` the
DARPP-32-reduced maximal hydrolysis rate and DARPP-32 a slow state variable, so
it is a closed-form expression in the slow variables. It agrees with the
integrated version to 5e-11 µM and removed the fastest equation in the
organism.

**Observer ticks do not restart the integration.** Every tick is an
integration boundary, and a restart costs the solver its step size and
integration order. Engines declare `mutates_state`; a tick that only reads
state and publishes readouts runs at the next boundary the integrator was
going to stop at anyway.

**Rectifiers at the resting point are smoothed.** Physiological couplings are
often one-sided — a cytokine rise above basal drives something, a fall does
not — and writing that as `max(x, 0)` puts a corner in the derivative *exactly
where the solver spends all its time*. Replacing those with
`soft_relu` (`0.5*(x + sqrt(x² + eps²))`) cut the cost of an organ-level
simulation by half with no change in the answer. The corners that sit far from
the operating point are left alone.

## Reductions, and the conditions on them

Every reduction in this model states what it assumes.

**Algebraic cAMP.** Valid when cyclase and phosphodiesterase activities change
slowly compared with cAMP's own turnover, which holds for any receptor-driven
change. It is not valid for questions about cAMP transients on a sub-second
scale, such as a single dopamine release event.

**Quasi-steady-state receptor occupancy.** Applied when `koff > 2 /s`
(residence under ~0.5 s). Valid when the ligand's concentration changes slowly
compared with its own dissociation, which holds for every route except direct
intracerebral infusion on a sub-second schedule. Slower ligands keep full
kinetics, so a compound with a long residence time still behaves differently
from an equal-KD fast one during rising and falling exposure.

**Quasi-static circuit and transmitter levels.** Applied when
`neural_mode="quasistatic"` (the default). Valid when exposure changes slowly
compared with the circuit's ~100 ms settling time and dopamine's sub-second
clearance time, which holds for any systemic route. It is not valid for
questions about firing transients, bursts, oscillations, or the first second
after an intravenous bolus; use `neural_mode="dynamic"`. A test asserts the two
modes agree at steady state to within 5%.

**Reduced stride model.** The two-link limb is integrated at 0.5 ms across a
grid of pattern-generator amplitudes at startup, and a power law is fitted to
the resulting hip excursion. Long runs use the fit; `rattus gait` integrates
the limb directly. The reduction therefore inherits the mechanics rather than
replacing them, and the fit residual is reported in the causal trace.

## Why LSODA and not a sparsity-aware implicit method

The system spans six decades of rate constants, so an implicit method is the
obvious choice, and a probed Jacobian sparsity pattern (15.9% dense) would cut
Jacobian refresh cost. Measured on this model it does not pay: BDF with
`jac_sparsity` needed 3,885 derivative evaluations per simulated second against
LSODA's 65, because the clock restarts the integration at every tick boundary
and BDF pays for a Jacobian refresh each time while LSODA's non-stiff mode
often does not need one. `detect_sparsity` and `coupling_report` are retained as
diagnostics, and `use_sparsity=True` is available if the tick structure changes.

## Adding an engine

1. Define a `ParamSet` where every entry has units, an `Evidence` tag and a
   spread. A `Param` with neither `cv` nor `sd` is a point value and will
   contribute nothing to the uncertainty ensemble, which the calibration check
   will flag.
2. `declare` your state blocks with units, a characteristic scale (used for
   solver tolerances) and bounds.
3. `wire` any indices you need into other engines' blocks.
4. Put continuous biology in `rhs` and discrete or stochastic updates in
   `tick`, and set `tick_hz` from what the tick must accomplish.
5. In `initialise`, place your variables at a *solved* steady state, not an
   assumed one, and call `self.explain(...)` to put the reasoning in the trace.
6. Add it to `VirtualRat.RESOLUTION_ENGINES` at the resolutions where it belongs.
7. Add a test that the untreated organism does not drift because of it.
