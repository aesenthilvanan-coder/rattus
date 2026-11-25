"""R11 and R09 - the world, and the organism's access to it.

The environment is part of the simulation, not a backdrop.  The animal's
position changes because its body moved; what it can smell and see depends on
where it now is; whether it eats depends on whether it reached food; and food
changes its internal state, which changes what it does next.  That loop is the
reason a drug that reduces movement also reduces sensory input, energy
expenditure and the opportunity to learn, rather than only reducing a
locomotion score.

Sensory transduction is state-dependent: the same stimulus produces a smaller
afferent signal in a fatigued animal, and cortical gain is itself a drug
target through the Gq-coupled receptors the cellular engine tracks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.engine import BaseEngine, Context, sigmoid
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout


@dataclass
class Arena:
    """An open-field arena with walls, objects and resources."""

    width_cm: float = 100.0
    height_cm: float = 100.0
    lux: float = 120.0
    ambient_c: float = 22.0
    #: (x, y, radius_cm, novelty) - novelty decays with exploration
    objects: list[list[float]] = field(default_factory=lambda: [[70.0, 70.0, 5.0, 1.0]])
    food_xy: tuple[float, float] = (10.0, 90.0)
    water_xy: tuple[float, float] = (90.0, 10.0)
    resource_radius_cm: float = 6.0

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        m = 2.0
        return (float(np.clip(x, m, self.width_cm - m)),
                float(np.clip(y, m, self.height_cm - m)))

    def wall_distance(self, x: float, y: float) -> float:
        return float(min(x, y, self.width_cm - x, self.height_cm - y))

    def centre_distance(self, x: float, y: float) -> float:
        return math.hypot(x - self.width_cm / 2, y - self.height_cm / 2)


class EnvironmentEngine(BaseEngine):
    name = "environment"
    order = 80
    tick_hz = 2.0

    def __init__(self, arena: Arena | None = None):
        self.arena = arena or Arena()
        self.params = ParamSet(
            "environment.v1",
            {
                "object_habituation_rate": Param(
                    1.0 / 240.0, "1/s", Evidence.ASSUMED,
                    "decay of object novelty while the animal is near it",
                    cv=0.5, lower=0.0, upper=1.0),
                "novelty_recovery_rate": Param(
                    1.0 / 7200.0, "1/s", Evidence.ASSUMED,
                    "slow recovery of novelty when away from the object",
                    cv=0.6, lower=0.0, upper=1.0),
            },
        )
        self.path: list[tuple[float, float, float]] = []

    def declare(self, layout: StateLayout) -> None:
        layout.add("env.position", ["x_cm", "y_cm"], units="cm", scale=50.0)
        layout.add("env.heading", ["rad"], units="rad", scale=6.28)
        layout.add("env.object_novelty", [f"object_{i}" for i in
                                          range(max(len(self.arena.objects), 1))],
                   units="normalised", scale=1.0, lower=0.0, upper=1.0)
        layout.add("env.occupancy", ["centre_time_s", "periphery_time_s"],
                   units="s", scale=100.0, lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_pos = layout.block("env.position").slice
        self._sl_head = layout.block("env.heading").slice
        self._sl_nov = layout.block("env.object_novelty").slice
        self._sl_occ = layout.block("env.occupancy").slice

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        state.set("env.position", [self.arena.width_cm / 2, self.arena.height_cm / 2])
        state.set("env.heading", ctx.rng.uniform(0, 2 * math.pi))
        state.set("env.object_novelty", [o[3] for o in self.arena.objects]
                  if self.arena.objects else [0.0])
        state.set("env.occupancy", 0.0)
        self.path = [(0.0, self.arena.width_cm / 2, self.arena.height_cm / 2)]

    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        x, yy = y[self._sl_pos]
        nov = y[self._sl_nov]
        d = np.zeros(len(nov))
        for i, o in enumerate(self.arena.objects[:len(nov)]):
            near = math.hypot(x - o[0], yy - o[1]) < (o[2] + 8.0)
            if near:
                d[i] = -th["object_habituation_rate"] * nov[i]
            else:
                d[i] = th["novelty_recovery_rate"] * (1.0 - nov[i])
        dy[self._sl_nov] += d
        in_centre = self.arena.centre_distance(x, yy) < 0.25 * self.arena.width_cm
        dy[self._sl_occ] += np.array([1.0 if in_centre else 0.0,
                                      0.0 if in_centre else 1.0])

    def tick(self, t, dt, state, ctx) -> None:
        """Move the body, then publish what the world now looks like."""
        x, y = state.y[self._sl_pos]
        heading = float(state.y[self._sl_head][0])
        speed = float(ctx.read("biomech.speed_cm_s", 0.0))
        locomoting = float(ctx.read("behaviour.locomoting", 0.0))
        turn = float(ctx.read("cognitive.turn_rate_rad_s", 0.0))

        heading += turn * dt
        # walls are hard: the body cannot pass through them, and a blocked step
        # turns the animal, which is what produces wall-following
        nx = x + speed * locomoting * dt * math.cos(heading)
        ny = y + speed * locomoting * dt * math.sin(heading)
        cx, cy = self.arena.clamp(nx, ny)
        if abs(cx - nx) > 1e-9 or abs(cy - ny) > 1e-9:
            heading += ctx.rng.uniform(math.pi / 3, 2 * math.pi / 3) * ctx.rng.choice([-1, 1])
        state.y[self._sl_pos] = [cx, cy]
        state.y[self._sl_head] = [heading % (2 * math.pi)]
        self.path.append((t, cx, cy))

        a = self.arena
        nov = state.y[self._sl_nov]
        obj = a.objects[0] if a.objects else [0.0, 0.0, 1.0, 0.0]
        d_obj = math.hypot(cx - obj[0], cy - obj[1])
        ctx.emit("env.x_cm", cx)
        ctx.emit("env.y_cm", cy)
        ctx.emit("env.wall_distance_cm", a.wall_distance(cx, cy))
        ctx.emit("env.object_distance_cm", d_obj)
        ctx.emit("env.object_novelty", float(nov[0]) if len(nov) else 0.0)
        ctx.emit("env.at_food", float(math.hypot(cx - a.food_xy[0], cy - a.food_xy[1])
                                     < a.resource_radius_cm))
        ctx.emit("env.at_water", float(math.hypot(cx - a.water_xy[0], cy - a.water_xy[1])
                                      < a.resource_radius_cm))
        ctx.emit("env.lux", a.lux)
        ctx.emit("env.ambient_c", a.ambient_c)
        ctx.emit("env.in_centre", float(a.centre_distance(cx, cy)
                                        < 0.25 * a.width_cm))

    def summary(self, state: OrganismState) -> dict:
        occ = state.named("env.occupancy")
        tot = occ["centre_time_s"] + occ["periphery_time_s"]
        p = np.array([[q[1], q[2]] for q in self.path])
        return {
            "arena_cm": [self.arena.width_cm, self.arena.height_cm],
            "centre_time_fraction": round(occ["centre_time_s"] / max(tot, 1e-9), 4),
            "path_length_cm": round(float(np.abs(np.diff(p, axis=0)).sum()), 1)
            if len(p) > 1 else 0.0,
            "final_position_cm": [round(float(p[-1][0]), 1), round(float(p[-1][1]), 1)],
            "object_novelty_remaining": round(float(state.get("env.object_novelty")[0]), 4),
        }


class SensoryEngine(BaseEngine):
    """R09 - transduction of the world into afferent drive."""

    name = "sensory"
    order = 85
    tick_hz = 1.0
    mutates_state = False

    def __init__(self):
        self.params = ParamSet(
            "sensory.v1",
            {
                "visual_gain": Param(1.0, "x", Evidence.ASSUMED,
                                     "cortical gain on visual afferents", cv=0.3,
                                     lower=0.0, upper=5.0),
                "olfactory_gain": Param(1.4, "x", Evidence.ASSUMED,
                                        "olfactory gain; dominant modality in rat",
                                        cv=0.3, lower=0.0, upper=5.0),
                "tactile_gain": Param(1.2, "x", Evidence.ASSUMED,
                                      "vibrissal and plantar tactile gain", cv=0.3,
                                      lower=0.0, upper=5.0),
                "fatigue_attenuation": Param(0.45, "fraction", Evidence.ASSUMED,
                                             "reduction in afferent gain at full "
                                             "fatigue", cv=0.4, lower=0.0, upper=1.0),
                "nociceptive_threshold": Param(0.75, "normalised", Evidence.ASSUMED,
                                               "stimulus level at which nociceptive "
                                               "signalling begins", cv=0.3,
                                               lower=0.0, upper=2.0),
            },
        )

    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        fat = float(state.scalar("body.fatigue")) if self._has(state, "body.fatigue") else 0.0
        atten = 1.0 - th["fatigue_attenuation"] * fat
        # cortical Gq-coupled gain is itself a drug target
        cortical = float(ctx.read("cell.gain_cortex", 1.0))
        wall = float(ctx.read("env.wall_distance_cm", 50.0))
        d_obj = float(ctx.read("env.object_distance_cm", 100.0))
        nov = float(ctx.read("env.object_novelty", 0.0))
        lux = float(ctx.read("env.lux", 100.0))

        visual = th["visual_gain"] * atten * cortical * math.log1p(lux) / math.log(121.0)
        tactile = th["tactile_gain"] * atten * math.exp(-wall / 6.0)
        olfact = th["olfactory_gain"] * atten * math.exp(-d_obj / 25.0) * (0.3 + 0.7 * nov)
        intero = 1.0 - 0.5 * float(state.scalar("body.fatigue")) if self._has(
            state, "body.fatigue") else 1.0

        ctx.emit("sensory.visual", visual)
        ctx.emit("sensory.tactile", tactile)
        ctx.emit("sensory.olfactory", olfact)
        ctx.emit("sensory.interoceptive", intero)
        ctx.emit("sensory.salience", float(np.clip(olfact + 0.5 * visual, 0.0, 5.0)))
        ctx.emit("sensory.nociception",
                 max(0.0, tactile - th["nociceptive_threshold"]))

    @staticmethod
    def _has(state: OrganismState, name: str) -> bool:
        try:
            state.layout.block(name)
            return True
        except Exception:
            return False
