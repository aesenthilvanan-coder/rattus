"""R08 - cognition and behavioural dynamics.

Behaviour here is a continuous-time Markov process over an ethogram whose
transition rates are functions of the organism's internal state: striatal
pathway balance, dopamine tone, cortical Gq drive, fatigue, energy, hydration
and sensory salience.  No transition rate is a function of a drug.  A drug
reaches behaviour only by changing one of those internal quantities, which is
what makes the behavioural prediction a consequence of the mechanism rather
than a relabelling of it.

The cognitive engine supplies the goal-directed part: a value map over the
arena updated by a dopamine-gated prediction error, a novelty map that
habituates, and a softmax action selection whose temperature depends on
dopamine tone.  Turning, not locomotion, is what it controls: whether the
animal moves at all is decided by the behavioural process, and how fast it
then moves is decided by the mechanics.

Endpoints are the quantities a behavioural pharmacologist actually scores:
distance travelled, time mobile, rearing frequency, grooming time, stereotypy,
immobility, and a catalepsy index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.engine import BaseEngine, Context, sigmoid
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout

#: The ethogram.  Several of these states exist because they are the
#: behavioural readouts that distinguish one mechanism from another in a rat:
#: head twitches track cortical 5-HT2A activation, yawning tracks D3
#: activation, tremor tracks cholinergic excess, freezing tracks amygdalar
#: output, and huddling tracks inflammatory signalling.  A model that scored
#: only distance travelled would collapse all of them into one number.
ETHOGRAM = ("rest", "locomote", "sniff", "rear", "groom", "eat", "drink",
            "stereotypy", "dig", "climb", "freeze", "social", "lick",
            "head_twitch", "wet_dog_shake", "yawn", "tremor", "huddle",
            "catalepsy")
LOCOMOTING = {"locomote", "sniff", "dig", "climb", "social"}
#: brief, countable acts: scored as events per unit time rather than as
#: occupancy, because that is how they are measured
EVENT_STATES = ("rear", "head_twitch", "wet_dog_shake", "yawn")


class CognitiveEngine(BaseEngine):
    """Value, novelty and action selection."""

    name = "cognitive"
    order = 90
    tick_hz = 1.0

    def __init__(self, grid: int = 8, arena_cm: float = 100.0):
        self.grid = grid
        self.arena_cm = arena_cm
        self.params = ParamSet(
            "cognitive.v1",
            {
                "learning_rate": Param(0.06, "per update", Evidence.ASSUMED,
                                       "value learning rate", cv=0.6,
                                       lower=0.0, upper=1.0),
                "da_rpe_gain": Param(1.8, "per fold change", Evidence.ASSUMED,
                                     "how strongly a dopamine deviation is read as "
                                     "a reward prediction error", cv=0.6,
                                     lower=0.0, upper=10.0),
                "novelty_weight": Param(0.9, "x", Evidence.ASSUMED,
                                        "weight of novelty against learned value in "
                                        "action selection", cv=0.5,
                                        lower=0.0, upper=5.0),
                "softmax_beta": Param(2.5, "1/value", Evidence.ASSUMED,
                                      "inverse temperature of action selection",
                                      cv=0.5, lower=0.1, upper=20.0),
                "beta_da_gain": Param(0.8, "per fold change", Evidence.ASSUMED,
                                      "sharpening of action selection by dopamine",
                                      cv=0.6, lower=-5.0, upper=5.0),
                "turn_rate_max": Param(2.6, "rad/s", Evidence.MEASURED,
                                       "maximum turning rate during exploration",
                                       cv=0.3, lower=0.1, upper=12.0),
                "thigmotaxis": Param(0.55, "weight", Evidence.ASSUMED,
                                     "preference for remaining near walls", cv=0.5,
                                     lower=-1.0, upper=3.0),
            },
        )

    def declare(self, layout: StateLayout) -> None:
        n = self.grid * self.grid
        layout.add("cog.value", [f"cell_{i}" for i in range(n)],
                   units="value", scale=1.0, lower=-5.0, upper=5.0)
        layout.add("cog.visits", [f"cell_{i}" for i in range(n)],
                   units="count", scale=10.0, lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_v = layout.block("cog.value").slice
        self._sl_n = layout.block("cog.visits").slice

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        state.set("cog.value", 0.0)
        state.set("cog.visits", 0.0)
        self._da_base = None

    def _cell(self, x: float, y: float) -> int:
        g = self.grid
        i = int(np.clip(x / self.arena_cm * g, 0, g - 1))
        j = int(np.clip(y / self.arena_cm * g, 0, g - 1))
        return j * g + i

    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        x = float(ctx.read("env.x_cm", self.arena_cm / 2))
        y = float(ctx.read("env.y_cm", self.arena_cm / 2))
        da = float(ctx.read("da.striatum_uM", 0.0))
        if self._da_base is None and da > 0:
            self._da_base = da
        base = self._da_base or max(da, 1e-9)
        da_fold = da / max(base, 1e-12)
        rpe = th["da_rpe_gain"] * math.tanh(da_fold - 1.0)

        v = state.y[self._sl_v]
        n = state.y[self._sl_n]
        c = self._cell(x, y)
        n[c] += dt
        at_food = float(ctx.read("env.at_food", 0.0))
        at_water = float(ctx.read("env.at_water", 0.0))
        salience = float(ctx.read("sensory.salience", 0.0))
        reward = 1.0 * at_food + 0.8 * at_water + 0.25 * salience
        v[c] += th["learning_rate"] * (reward + rpe - v[c])

        # action selection over the eight neighbouring cells
        g = self.grid
        i0, j0 = c % g, c // g
        cands, scores = [], []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                i, j = i0 + di, j0 + dj
                if not (0 <= i < g and 0 <= j < g):
                    continue
                k = j * g + i
                novelty = 1.0 / (1.0 + n[k])
                wall = min(i, j, g - 1 - i, g - 1 - j) / max(g / 2.0, 1.0)
                score = (v[k] + th["novelty_weight"] * novelty
                         + th["thigmotaxis"] * (1.0 - wall))
                cands.append((i, j))
                scores.append(score)
        beta = max(th["softmax_beta"] * (1.0 + th["beta_da_gain"] * (da_fold - 1.0)), 0.05)
        s = np.array(scores) * beta
        p = np.exp(s - s.max())
        p /= p.sum()
        pick = cands[int(ctx.rng.choice(len(cands), p=p))]
        tx = (pick[0] + 0.5) / g * self.arena_cm
        ty = (pick[1] + 0.5) / g * self.arena_cm
        desired = math.atan2(ty - y, tx - x)
        heading = float(state.get("env.heading")[0])
        err = (desired - heading + math.pi) % (2 * math.pi) - math.pi
        ctx.emit("cognitive.turn_rate_rad_s",
                 float(np.clip(err / max(dt, 1e-3), -th["turn_rate_max"],
                               th["turn_rate_max"])))
        ctx.emit("cognitive.rpe", rpe)
        ctx.emit("cognitive.exploration_drive",
                 float(th["novelty_weight"] / (1.0 + n[c])))
        ctx.emit("cognitive.value_here", float(v[c]))

    def summary(self, state: OrganismState) -> dict:
        v = state.get("cog.value")
        n = state.get("cog.visits")
        explored = int((n > 0.5).sum())
        return {
            "cells_visited": explored,
            "cells_total": int(len(n)),
            "coverage_fraction": round(explored / len(n), 3),
            "max_learned_value": round(float(v.max()), 4),
            "value_spread": round(float(v.std()), 4),
        }


class BehaviourEngine(BaseEngine):
    """Continuous-time ethogram driven entirely by internal state."""

    name = "behaviour"
    order = 95
    tick_hz = 2.0

    def __init__(self, record_bouts: bool = True):
        self.record_bouts = record_bouts
        self.params = ParamSet(
            "behaviour.v1",
            {
                "rate_rest_exit": Param(0.25, "1/s", Evidence.MEASURED,
                                        "rate of leaving a resting bout", cv=0.4,
                                        lower=1e-3, upper=5.0),
                "rate_locomote_exit": Param(0.33, "1/s", Evidence.MEASURED,
                                            "rate of ending a locomotor bout",
                                            cv=0.4, lower=1e-3, upper=5.0),
                "rate_rear_exit": Param(1.1, "1/s", Evidence.MEASURED,
                                        "rate of ending a rear", cv=0.4,
                                        lower=1e-3, upper=10.0),
                "rate_groom_exit": Param(0.12, "1/s", Evidence.MEASURED,
                                         "rate of ending a grooming bout", cv=0.4,
                                         lower=1e-3, upper=5.0),
                "rate_sniff_exit": Param(0.6, "1/s", Evidence.MEASURED,
                                         "rate of ending a sniffing bout", cv=0.4,
                                         lower=1e-3, upper=10.0),
                "rate_feed_exit": Param(0.05, "1/s", Evidence.MEASURED,
                                        "rate of ending a feeding bout", cv=0.4,
                                        lower=1e-3, upper=5.0),
                "rate_stereotypy_exit": Param(0.08, "1/s", Evidence.ASSUMED,
                                              "rate of ending a stereotyped bout",
                                              cv=0.5, lower=1e-3, upper=5.0),
                "balance_to_initiation": Param(
                    2.2, "per unit", Evidence.ASSUMED,
                    "sensitivity of movement initiation to the direct-minus-"
                    "indirect striatal balance", cv=0.5, lower=0.0, upper=10.0),
                "stereotypy_threshold": Param(
                    0.55, "balance units", Evidence.ASSUMED,
                    "pathway imbalance above which stereotyped motor sequences "
                    "begin to displace normal locomotion", cv=0.4,
                    lower=0.05, upper=5.0),
                "stereotypy_gain": Param(3.0, "per unit", Evidence.ASSUMED,
                                         "rate of entry into stereotypy above "
                                         "threshold", cv=0.6, lower=0.0, upper=20.0),
                "groom_5ht2a_gain": Param(1.6, "per unit response", Evidence.ASSUMED,
                                          "grooming sensitivity to cortical Gq drive",
                                          cv=0.6, lower=0.0, upper=10.0),
                # A location on a signed axis, so its spread is an absolute
                # standard deviation and not a coefficient of variation: a cv
                # is multiplicative and cannot describe a quantity that is
                # negative.  0.135 is the 30% of the nominal value that the cv
                # was meant to express.
                "catalepsy_midpoint": Param(-0.45, "balance units", Evidence.ASSUMED,
                                            "balance at which the catalepsy index "
                                            "reaches one half", sd=0.135,
                                            lower=-3.0, upper=0.0),
                "catalepsy_slope": Param(6.0, "per unit", Evidence.ASSUMED,
                                         "steepness of the catalepsy index", cv=0.4,
                                         lower=0.5, upper=40.0),
                "energy_use_locomotion": Param(2.4e-4, "1/s per cm/s",
                                               Evidence.ASSUMED,
                                               "energy depletion per unit speed",
                                               cv=0.5, lower=0.0, upper=1e-1),
                "hunger_threshold": Param(0.55, "normalised", Evidence.ASSUMED,
                                          "energy level below which feeding is "
                                          "strongly motivated", cv=0.3,
                                          lower=0.0, upper=1.0),
                "rate_dig_exit": Param(0.25, "1/s", Evidence.MEASURED,
                                       "rate of ending a digging bout", cv=0.4,
                                       lower=1e-3, upper=5.0),
                "rate_climb_exit": Param(0.45, "1/s", Evidence.MEASURED,
                                         "rate of ending a climbing bout",
                                         cv=0.4, lower=1e-3, upper=5.0),
                "rate_freeze_exit": Param(0.09, "1/s", Evidence.MEASURED,
                                          "rate of ending a freezing bout",
                                          cv=0.4, lower=1e-3, upper=5.0),
                "rate_social_exit": Param(0.30, "1/s", Evidence.MEASURED,
                                          "rate of ending a social bout",
                                          cv=0.4, lower=1e-3, upper=5.0),
                "rate_lick_exit": Param(0.50, "1/s", Evidence.MEASURED,
                                        "rate of ending a licking bout",
                                        cv=0.4, lower=1e-3, upper=5.0),
                "rate_event_exit": Param(3.0, "1/s", Evidence.MEASURED,
                                         "rate of ending a brief countable act "
                                         "such as a head twitch", cv=0.3,
                                         lower=0.2, upper=20.0),
                "rate_tremor_exit": Param(0.15, "1/s", Evidence.ASSUMED,
                                          "rate of ending a tremor episode",
                                          cv=0.5, lower=1e-3, upper=5.0),
                "rate_huddle_exit": Param(0.05, "1/s", Evidence.ASSUMED,
                                          "rate of ending a huddling bout",
                                          cv=0.5, lower=1e-3, upper=5.0),
                "rate_catalepsy_exit": Param(0.04, "1/s", Evidence.ASSUMED,
                                             "rate of breaking out of a "
                                             "cataleptic posture", cv=0.5,
                                             lower=1e-4, upper=5.0),
                "dig_gain": Param(0.25, "x", Evidence.ASSUMED,
                                  "digging propensity", cv=0.5, lower=0.0,
                                  upper=3.0),
                "climb_gain": Param(0.15, "x", Evidence.ASSUMED,
                                    "climbing propensity", cv=0.5, lower=0.0,
                                    upper=3.0),
                "freeze_gain": Param(1.8, "per fold amygdalar output",
                                     Evidence.ASSUMED,
                                     "freezing propensity per fold rise in "
                                     "central amygdala firing", cv=0.5,
                                     lower=0.0, upper=10.0),
                "social_gain": Param(0.12, "x", Evidence.ASSUMED,
                                     "social investigation propensity; zero "
                                     "without a conspecific present", cv=0.5,
                                     lower=0.0, upper=3.0),
                "lick_d1_gain": Param(1.2, "per unit response",
                                      Evidence.ASSUMED,
                                      "oral behaviour driven by D1 activation",
                                      cv=0.5, lower=0.0, upper=8.0),
                "head_twitch_gain": Param(
                    9.0, "per unit response", Evidence.ASSUMED,
                    "head-twitch rate at a unit cortical 5-HT2A response "
                    "deviation; the exponent above one reproduces the steep "
                    "dose-response this behaviour is known for", cv=0.6,
                    lower=0.0, upper=60.0),
                "wet_dog_gain": Param(3.0, "per unit response",
                                      Evidence.ASSUMED,
                                      "wet-dog shake rate from 5-HT2A "
                                      "activation", cv=0.6, lower=0.0,
                                      upper=30.0),
                "wet_dog_withdrawal_gain": Param(
                    4.0, "per unit response", Evidence.ASSUMED,
                    "wet-dog shakes from loss of mu opioid signalling, the "
                    "classic precipitated-withdrawal sign", cv=0.6,
                    lower=0.0, upper=30.0),
                "yawn_d3_gain": Param(
                    5.0, "per unit response", Evidence.ASSUMED,
                    "yawning rate from D3 activation", cv=0.6, lower=0.0,
                    upper=40.0),
                "tremor_ach_gain": Param(
                    1.6, "per fold acetylcholine", Evidence.ASSUMED,
                    "tremor propensity per fold rise in cortical "
                    "acetylcholine", cv=0.6, lower=0.0, upper=12.0),
                "huddle_gain": Param(1.4, "per unit sickness drive",
                                     Evidence.ASSUMED,
                                     "huddling propensity under inflammatory "
                                     "signalling", cv=0.5, lower=0.0,
                                     upper=8.0),
                "sedation_gain": Param(
                    2.6, "per unit response", Evidence.ASSUMED,
                    "resting propensity from potentiated GABA-A signalling",
                    cv=0.5, lower=0.0, upper=15.0),
                "catalepsy_entry_gain": Param(
                    1.5, "per unit imbalance", Evidence.ASSUMED,
                    "rate of entering a cataleptic posture", cv=0.5,
                    lower=0.0, upper=10.0),
                "catalepsy_bal_threshold": Param(
                    0.30, "balance units", Evidence.ASSUMED,
                    "imbalance towards the indirect pathway beyond which "
                    "cataleptic postures begin", cv=0.4, lower=0.0, upper=3.0),
            },
        )
        self.durations = {s: 0.0 for s in ETHOGRAM}
        self.entries = {s: 0 for s in ETHOGRAM}
        self.bouts: list[tuple[float, str]] = []
        self._cat_integral = 0.0
        self._cat_samples = 0

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("beh.time_in_state", list(ETHOGRAM), units="s", scale=100.0,
                   lower=0.0)
        layout.add("beh.energy", ["store"], units="normalised", scale=1.0,
                   lower=0.0, upper=1.0)
        layout.add("beh.hydration", ["store"], units="normalised", scale=1.0,
                   lower=0.0, upper=1.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_time = layout.block("beh.time_in_state").slice
        self._sl_energy = layout.block("beh.energy").slice
        self._sl_hyd = layout.block("beh.hydration").slice

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        state.set("beh.time_in_state", 0.0)
        state.set("beh.energy", 0.85)
        state.set("beh.hydration", 0.9)
        state.discrete["behaviour_state"] = "rest"
        for e in EVENT_STATES:
            state.discrete[f"{e}_count"] = 0
        self.durations = {s: 0.0 for s in ETHOGRAM}
        self.entries = {s: 0 for s in ETHOGRAM}
        self.bouts = [(0.0, "rest")]
        self._cat_integral = 0.0
        self._cat_samples = 0
        self.explain(
            ctx,
            "behavioural process initialised; every transition rate is a function "
            "of internal state only",
            quantities={"states": list(ETHOGRAM)},
            evidence=Evidence.MEASURED,
            confidence=Confidence.MODERATE,
        )

    # ---- continuous internal variables ----------------------------------
    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        cur = state.discrete.get("behaviour_state", "rest")
        speed = float(ctx.read("biomech.speed_cm_s", 0.0))
        e = y[self._sl_energy][0]
        h = y[self._sl_hyd][0]
        de = -th["energy_use_locomotion"] * speed - 2.0e-5
        dh = -3.0e-5
        if cur == "eat":
            de += 2.5e-3
        if cur == "drink":
            dh += 3.0e-3
        dy[self._sl_energy] += de
        dy[self._sl_hyd] += dh
        i = ETHOGRAM.index(cur)
        dy[self._sl_time.start + i] += 1.0

    # ---- the behavioural process ----------------------------------------
    def _rates(self, state: OrganismState, ctx: Context) -> dict[str, float]:
        """Entry propensity of every behavioural state from internal state only.

        Each expression below is a statement about which internal quantities
        drive a behaviour.  None of them can refer to a compound, because none
        of them is given one.
        """
        th = self.theta(ctx)
        bal = float(ctx.read("motor.pathway_balance", 0.0))
        cocon = float(ctx.read("biomech.cocontraction", 0.12))
        stepping = float(ctx.read("biomech.stepping", 1.0))
        fat = float(state.scalar("body.fatigue"))
        energy = float(state.scalar("beh.energy"))
        hyd = float(state.scalar("beh.hydration"))
        salience = float(ctx.read("sensory.salience", 0.5))
        explore = float(ctx.read("cognitive.exploration_drive", 0.3))
        at_food = float(ctx.read("env.at_food", 0.0))
        at_water = float(ctx.read("env.at_water", 0.0))
        wall = float(ctx.read("env.wall_distance_cm", 50.0))
        nociception = float(ctx.read("sensory.nociception", 0.0))

        # internal signalling variables the behavioural process reads
        gq = float(ctx.read("drive.5HT2A", 0.0))
        d1 = float(ctx.read("drive.D1", 0.0))
        d3 = float(ctx.read("drive.D3", 0.0))
        mor = float(ctx.read("drive.MOR", 0.0))
        bz = float(ctx.read("drive.GABAA_BZ", 0.0))
        ach = float(ctx.read("transmitter.ACh_cortex", 0.0))
        ach_fold = ach / 0.030 if ach > 0 else 1.0
        cea = float(ctx.read("neural.rate.CeA", 1.5)) / 1.5
        sickness = float(ctx.read("immune.sickness_drive", 0.0))
        cort = float(ctx.read("endo.cort_fold", 1.0))

        init = math.exp(th["balance_to_initiation"] * bal) * stepping * (1.0 - 0.6 * fat)
        hunger = max(0.0, th["hunger_threshold"] - energy) / max(th["hunger_threshold"], 1e-9)
        thirst = max(0.0, 0.6 - hyd) / 0.6
        stereo = th["stereotypy_gain"] * max(0.0, bal - th["stereotypy_threshold"])
        sedation = max(0.0, -bz) * 0.0 + max(0.0, bz) * th["sedation_gain"]

        return {
            "init": init,
            "explore": 0.35 + 0.9 * explore + 0.5 * salience,
            "rear": 0.10 * init * (0.5 + salience),
            "groom": (0.05 + th["groom_5ht2a_gain"] * max(gq, 0.0)
                      + 0.04 * fat + 0.3 * max(cort - 1.0, 0.0)),
            "eat": 1.2 * hunger * at_food + 0.02 * hunger,
            "drink": 1.0 * thirst * at_water + 0.02 * thirst,
            "stereotypy": stereo,
            "rest": (0.25 + 0.8 * fat + 0.9 * max(0.0, -bal)
                     + 2.0 * max(0.0, cocon - 0.5) + sedation),
            # ---- states that distinguish mechanisms ----------------------
            "dig": th["dig_gain"] * init * (0.3 + explore) * (1.0 if wall < 12.0 else 0.3),
            "climb": th["climb_gain"] * init * (0.2 + 0.8 * explore),
            "freeze": th["freeze_gain"] * max(cea - 1.0, 0.0) + 0.4 * nociception,
            "social": th["social_gain"] * init * (0.2 + 0.8 * explore),
            "lick": 0.04 + th["lick_d1_gain"] * max(d1, 0.0) + 0.5 * thirst,
            # cortical 5-HT2A activation; the standard rat and mouse readout
            # of a direct 5-HT2A agonist, and silent for an antagonist
            "head_twitch": th["head_twitch_gain"] * max(gq, 0.0) ** 1.5,
            "wet_dog_shake": (th["wet_dog_gain"] * max(gq, 0.0)
                              + th["wet_dog_withdrawal_gain"] * max(-mor, 0.0)),
            # D3-preferring agonists produce yawning at low doses
            "yawn": th["yawn_d3_gain"] * max(d3, 0.0),
            # cholinergic excess; the first sign of cholinesterase inhibition
            "tremor": th["tremor_ach_gain"] * max(ach_fold - 1.0, 0.0),
            "huddle": th["huddle_gain"] * sickness,
            "catalepsy": (th["catalepsy_entry_gain"]
                          * max(0.0, -bal - th["catalepsy_bal_threshold"])
                          * (0.5 + cocon)),
        }

    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        cur = state.discrete.get("behaviour_state", "rest")
        r = self._rates(state, ctx)

        # exit rate of the current state, then competition among destinations
        exit_rate = {
            "rest": th["rate_rest_exit"] * (r["init"] + 0.2),
            "locomote": th["rate_locomote_exit"],
            "rear": th["rate_rear_exit"],
            "groom": th["rate_groom_exit"],
            "sniff": th["rate_sniff_exit"],
            "eat": th["rate_feed_exit"],
            "drink": th["rate_feed_exit"],
            "stereotypy": th["rate_stereotypy_exit"],
            "dig": th["rate_dig_exit"],
            "climb": th["rate_climb_exit"],
            "freeze": th["rate_freeze_exit"],
            "social": th["rate_social_exit"],
            "lick": th["rate_lick_exit"],
            "head_twitch": th["rate_event_exit"],
            "wet_dog_shake": th["rate_event_exit"],
            "yawn": th["rate_event_exit"],
            "tremor": th["rate_tremor_exit"],
            "huddle": th["rate_huddle_exit"],
            "catalepsy": th["rate_catalepsy_exit"],
        }[cur]
        p_leave = 1.0 - math.exp(-max(exit_rate, 0.0) * dt)
        if ctx.rng.random() < p_leave:
            dest = {
                "rest": 0.0 if cur == "rest" else r["rest"],
                "locomote": r["init"] * r["explore"],
                "rear": r["rear"],
                "groom": r["groom"],
                "sniff": 0.6 * r["init"] * r["explore"],
                "eat": r["eat"],
                "drink": r["drink"],
                "stereotypy": r["stereotypy"],
                "dig": r["dig"],
                "climb": r["climb"],
                "freeze": r["freeze"],
                "social": r["social"],
                "lick": r["lick"],
                "head_twitch": r["head_twitch"],
                "wet_dog_shake": r["wet_dog_shake"],
                "yawn": r["yawn"],
                "tremor": r["tremor"],
                "huddle": r["huddle"],
                "catalepsy": r["catalepsy"],
            }
            dest[cur] = 0.0
            tot = sum(dest.values())
            if tot > 0:
                names = list(dest)
                p = np.array([dest[k] for k in names]) / tot
                nxt = names[int(ctx.rng.choice(len(names), p=p))]
                state.discrete["behaviour_state"] = nxt
                self.entries[nxt] += 1
                if nxt in EVENT_STATES:
                    key = f"{nxt}_count"
                    state.discrete[key] = state.discrete.get(key, 0) + 1
                if self.record_bouts:
                    self.bouts.append((t, nxt))
                cur = nxt

        ctx.emit("behaviour.state", cur)
        ctx.emit("behaviour.locomoting", 1.0 if cur in LOCOMOTING else 0.0)
        ctx.emit("behaviour.stereotypy", 1.0 if cur == "stereotypy" else 0.0)
        bal = float(ctx.read("motor.pathway_balance", 0.0))
        cat = float(sigmoid(th["catalepsy_slope"] * (th["catalepsy_midpoint"] - bal)))
        cocon = float(ctx.read("biomech.cocontraction", 0.12))
        cat = float(np.clip(cat * (0.4 + 0.6 * min(cocon / 0.5, 1.5)), 0.0, 1.0))
        ctx.emit("behaviour.catalepsy_index", cat)
        ctx.emit("behaviour.feeding", 1.0 if cur == "eat" else 0.0)
        ctx.emit("behaviour.energy", float(state.scalar("beh.energy")))
        ctx.emit("behaviour.hydration", float(state.scalar("beh.hydration")))
        self._cat_integral += cat
        self._cat_samples += 1

    # ---- endpoints ------------------------------------------------------
    def endpoints(self, state: OrganismState, ctx: Context,
                  window_s: float | None = None) -> dict:
        times = state.named("beh.time_in_state")
        total = sum(times.values()) or 1.0
        minutes = max(total / 60.0, 1e-9)
        dist = float(state.scalar("body.distance"))
        mobile = sum(times[k] for k in LOCOMOTING) + times["stereotypy"]
        immobile = times["rest"] + times["groom"] + times["freeze"] \
            + times["huddle"] + times["catalepsy"]
        out = {
            "distance_travelled_cm": round(dist, 1),
            "mean_speed_cm_s": round(dist / total, 3),
            "time_mobile_fraction": round(mobile / total, 4),
            "time_immobile_fraction": round(immobile / total, 4),
            "locomotion_time_s": round(times["locomote"], 1),
            "sniffing_time_s": round(times["sniff"], 1),
            "grooming_time_s": round(times["groom"], 1),
            "digging_time_s": round(times["dig"], 1),
            "climbing_time_s": round(times["climb"], 1),
            "freezing_time_fraction": round(times["freeze"] / total, 4),
            "social_time_s": round(times["social"], 1),
            "licking_time_s": round(times["lick"], 1),
            "tremor_time_fraction": round(times["tremor"] / total, 4),
            "huddling_time_fraction": round(times["huddle"] / total, 4),
            "cataleptic_posture_fraction": round(times["catalepsy"] / total, 4),
            "stereotypy_time_fraction": round(times["stereotypy"] / total, 4),
            "resting_time_fraction": round(times["rest"] / total, 4),
            "feeding_time_s": round(times["eat"], 1),
            "drinking_time_s": round(times["drink"], 1),
            "catalepsy_index": round(self._cat_integral / max(self._cat_samples, 1), 4),
            "energy_store": round(float(state.scalar("beh.energy")), 4),
            "hydration": round(float(state.scalar("beh.hydration")), 4),
            "bout_count": len(self.bouts),
            "observation_s": round(total, 1),
        }
        # countable acts are reported as a rate, which is how they are scored
        for e in EVENT_STATES:
            n = int(state.discrete.get(f"{e}_count", 0))
            out[f"{e}_count"] = n
            out[f"{e}_per_min"] = round(n / minutes, 3)
        return out

    def bout_table(self, limit: int = 40) -> list[dict]:
        """Bout structure, which carries information a time budget does not."""
        rows = []
        for k in range(len(self.bouts) - 1):
            t0, st = self.bouts[k]
            t1, _ = self.bouts[k + 1]
            rows.append({"t_s": round(t0, 1), "state": st,
                         "duration_s": round(t1 - t0, 1)})
        return rows[-limit:]

    def bout_series(self, end_s: float) -> tuple[list[float], list[str], float]:
        """The whole transition sequence, for scoring a stated interval.

        An ethogram observation is scored over the interval the row states --
        `(20, 25)` and `(30, 35)` minutes appear in this corpus -- while the
        run goes twenty minutes past the latest window it serves, so a
        whole-run fraction or count answers a different question from the one
        the row asked, and the dilution is always towards no effect.

        The bout sequence answers any interval exactly rather than
        approximately: the time in a state between two instants is the
        overlap of that interval with the bouts of that state, and the entries
        are the transitions into it that fall inside it.  Returned as parallel
        lists because this travels as JSON through the run cache.
        """
        times = [float(t) for t, _ in self.bouts]
        states = [str(k) for _, k in self.bouts]
        return times, states, float(end_s)

    def ethogram_summary(self, state: OrganismState) -> list[dict]:
        times = state.named("beh.time_in_state")
        total = sum(times.values()) or 1.0
        rows = [{"state": k, "time_s": round(v, 1),
                 "fraction": round(v / total, 4),
                 "entries": self.entries.get(k, 0)}
                for k, v in times.items()]
        rows.sort(key=lambda r: -r["fraction"])
        return rows
