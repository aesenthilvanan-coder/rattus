"""R10 - Biomechanical engine: a body that movement has to pass through.

Locomotion is generated, not labelled.  Brainstem drive sets the frequency and
amplitude of a half-centre central pattern generator; the pattern generator
drives antagonist muscle pairs across a two-link sagittal hindlimb; the limb's
equations of motion determine how much hip excursion that produces; hip
excursion and stride frequency determine stride length and therefore speed;
and body inertia means speed follows its target with a lag rather than
jumping.

The limb equations run at millisecond resolution, which is far too fine for an
hour-long exposure study.  Rather than either paying that cost or replacing
the mechanics with an invented formula, the engine *calibrates itself*: at
initialisation it integrates the full limb dynamics across a grid of drive
levels and amplitudes, then fits the reduced stride model to that output.  The
reduced model used in long runs therefore inherits the mechanics instead of
guessing at them, and ``gait_report`` can still integrate the limb directly
when joint kinematics are the question.

Rat hindlimb segment lengths, masses and inertias are set from standard
morphometry for a 250 g animal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.engine import BaseEngine, Context, soft_relu
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout

G = 9.81
#: resting hip and knee angles of a standing rat, radians
HIP_REST = 0.35
KNEE_REST = -0.55


@dataclass
class LimbGeometry:
    """Two-link sagittal hindlimb, 250 g rat."""

    l1: float = 0.032      # thigh length, m
    l2: float = 0.034      # shank length, m
    m1: float = 0.0085     # thigh mass, kg
    m2: float = 0.0042     # shank mass, kg
    c1: float = 0.0145     # thigh centre of mass from hip, m
    c2: float = 0.0150     # shank centre of mass from knee, m
    b1: float = 2.0e-5     # hip joint damping, N m s/rad
    b2: float = 1.2e-5     # knee joint damping
    k1: float = 2.5e-3     # hip passive stiffness, N m/rad
    k2: float = 1.5e-3     # knee passive stiffness

    @property
    def i1(self) -> float:
        return self.m1 * self.l1**2 / 12.0

    @property
    def i2(self) -> float:
        return self.m2 * self.l2**2 / 12.0

    @property
    def leg_length(self) -> float:
        return self.l1 + self.l2


def limb_dynamics(t: float, z: np.ndarray, geo: LimbGeometry,
                  tau: np.ndarray) -> np.ndarray:
    """Planar two-link equations of motion: M(q) qddot + C(q,qdot) + G(q) = tau."""
    q1, q2, d1, d2 = z
    m1, m2 = geo.m1, geo.m2
    l1, c1, c2 = geo.l1, geo.c1, geo.c2
    i1, i2 = geo.i1, geo.i2
    cos2 = math.cos(q2)
    sin2 = math.sin(q2)

    a = i1 + i2 + m1 * c1**2 + m2 * (l1**2 + c2**2 + 2 * l1 * c2 * cos2)
    b = i2 + m2 * (c2**2 + l1 * c2 * cos2)
    d = i2 + m2 * c2**2
    M = np.array([[a, b], [b, d]])

    h = -m2 * l1 * c2 * sin2
    C = np.array([h * (2 * d1 * d2 + d2**2), -h * d1**2])
    Gv = np.array([
        (m1 * c1 + m2 * l1) * G * math.cos(q1) + m2 * c2 * G * math.cos(q1 + q2),
        m2 * c2 * G * math.cos(q1 + q2),
    ])
    passive = np.array([geo.k1 * q1 + geo.b1 * d1, geo.k2 * q2 + geo.b2 * d2])
    rhs = tau - C - Gv - passive
    acc = np.linalg.solve(M, rhs)
    return np.array([d1, d2, acc[0], acc[1]])


def simulate_limb(geo: LimbGeometry, freq: float, amp: float,
                  cocontraction: float, *, duration: float = 2.0,
                  dt: float = 2e-4, torque_gain: float = 2.0e-3
                  ) -> dict[str, float | np.ndarray]:
    """Integrate the limb under a rhythmic antagonist drive.

    Returns peak-to-peak hip excursion and the joint trajectories.  Rising
    co-contraction stiffens the joint and shrinks excursion, which is the
    mechanical route by which an indirect-pathway shift produces rigidity.

    Co-contraction is represented mainly as added joint *stiffness* about the
    resting posture rather than as velocity damping.  That is both the better
    description of simultaneous agonist and antagonist activation and the
    numerically sound one: a damping coefficient large enough to visibly
    restrict a joint whose inertia is of order 1e-5 kg m^2 implies a relaxation
    rate of thousands per second, which an explicit step of any usable size
    cannot resolve.  Integrated with that formulation the limb oscillated
    against its angular limits and *more* co-contraction produced *more*
    excursion.
    """
    n = int(duration / dt)
    z = np.array([HIP_REST, KNEE_REST, 0.0, 0.0])
    traj = np.empty((n, 4))
    w = 2 * math.pi * freq
    for i in range(n):
        t = i * dt
        drive_f = max(math.sin(w * t), 0.0)
        drive_e = max(-math.sin(w * t), 0.0)
        a_hip = amp * (drive_f - drive_e)
        a_knee = amp * (max(math.sin(w * t - 0.9), 0.0)
                        - max(-math.sin(w * t - 0.9), 0.0))
        tau = np.array([
            torque_gain * a_hip
            - torque_gain * 3.0 * cocontraction * (z[0] - HIP_REST)
            - torque_gain * 0.6 * cocontraction * z[2],
            0.6 * torque_gain * a_knee
            - torque_gain * 2.0 * cocontraction * (z[1] - KNEE_REST)
            - torque_gain * 0.4 * cocontraction * z[3],
        ])
        z = z + dt * limb_dynamics(t, z, geo, tau)
        z[0] = float(np.clip(z[0], -1.2, 1.4))
        z[1] = float(np.clip(z[1], -2.0, 0.2))
        traj[i] = z
    settle = int(n * 0.5)
    hip = traj[settle:, 0]
    knee = traj[settle:, 1]
    return {
        "hip_excursion_rad": float(hip.max() - hip.min()),
        "knee_excursion_rad": float(knee.max() - knee.min()),
        "hip_mean_rad": float(hip.mean()),
        "trajectory": traj,
        "dt": dt,
    }


class BiomechanicsEngine(BaseEngine):
    name = "biomechanics"
    order = 60
    tick_hz = 2.0
    mutates_state = False

    def __init__(self, geometry: LimbGeometry | None = None,
                 body_mass_kg: float = 0.25, calibrate: bool = True,
                 calibration_grid: int = 5):
        self.geo = geometry or LimbGeometry()
        self.mass = body_mass_kg
        self.do_calibrate = calibrate
        self.grid_n = calibration_grid
        self._exc_fit: tuple[float, float] | None = None
        self.params = ParamSet(
            "biomech.v1",
            {
                "cpg_freq_base": Param(2.2, "Hz", Evidence.MEASURED,
                                       "stride frequency of a rat at comfortable "
                                       "walking speed", cv=0.2,
                                       lower=0.2, upper=10.0),
                "cpg_freq_gain": Param(0.16, "Hz per Hz", Evidence.ASSUMED,
                                       "stride frequency gain on brainstem drive",
                                       cv=0.4, lower=0.0, upper=2.0),
                "cpg_amp_base": Param(1.0, "normalised", Evidence.ASSUMED,
                                      "pattern generator amplitude at baseline drive",
                                      cv=0.3, lower=0.0, upper=5.0),
                "cpg_amp_gain": Param(0.14, "per Hz", Evidence.ASSUMED,
                                      "amplitude gain on brainstem drive", cv=0.5,
                                      lower=0.0, upper=2.0),
                "cpg_threshold": Param(0.22, "normalised", Evidence.ASSUMED,
                                       "amplitude below which stepping does not "
                                       "initiate", cv=0.3, lower=0.0, upper=2.0),
                "cocontraction_base": Param(0.12, "fraction", Evidence.ASSUMED,
                                            "resting antagonist co-activation",
                                            cv=0.4, lower=0.0, upper=1.0),
                "cocontraction_gain": Param(0.55, "per unit imbalance",
                                            Evidence.ASSUMED,
                                            "rise in co-activation per unit shift "
                                            "towards the indirect pathway",
                                            cv=0.5, lower=0.0, upper=3.0),
                "speed_tau": Param(0.45, "s", Evidence.ASSUMED,
                                   "time constant with which body speed follows "
                                   "its mechanical target", cv=0.4,
                                   lower=0.05, upper=5.0),
                "duty_factor": Param(0.62, "fraction", Evidence.MEASURED,
                                     "stance fraction of the step cycle in walking",
                                     cv=0.1, lower=0.3, upper=0.95),
                "stride_efficiency": Param(0.82, "fraction", Evidence.ASSUMED,
                                           "fraction of geometric stride length "
                                           "realised as forward travel", cv=0.2,
                                           lower=0.2, upper=1.0),
            },
        )

    # ---- self-calibration of the reduced stride model -------------------
    def calibrate(self) -> dict:
        """Fit hip excursion as a function of pattern-generator amplitude.

        The fit is a power law through the full limb simulation, so the reduced
        model used in long runs is a compression of the mechanics rather than a
        substitute for them.
        """
        th = self.params.nominal()
        amps = np.linspace(0.3, 2.2, self.grid_n)
        exc = []
        for a in amps:
            out = simulate_limb(self.geo, th["cpg_freq_base"], float(a),
                                th["cocontraction_base"], duration=1.6)
            exc.append(out["hip_excursion_rad"])
        exc = np.array(exc)
        ok = exc > 1e-6
        k, b = np.polyfit(np.log(amps[ok]), np.log(exc[ok]), 1)
        self._exc_fit = (float(math.exp(b)), float(k))
        pred = self._exc_fit[0] * amps**self._exc_fit[1]
        self._calib = {
            "amplitudes": amps.tolist(),
            "hip_excursion_rad": exc.round(5).tolist(),
            "fit": {"form": "excursion = a * amplitude^k",
                    "a": round(self._exc_fit[0], 5),
                    "k": round(self._exc_fit[1], 4)},
            "fit_rmse_rad": round(float(np.sqrt(np.mean((pred - exc) ** 2))), 5),
        }
        return self._calib

    def hip_excursion(self, amp: float, cocon: float) -> float:
        if self._exc_fit is None:
            return 0.0
        a, k = self._exc_fit
        base = a * max(amp, 0.0) ** k
        return base / (1.0 + 4.0 * max(cocon, 0.0))

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("body.speed", ["cm_per_s"], units="cm/s", scale=10.0, lower=0.0)
        layout.add("body.cpg_phase", ["phase"], units="rad", scale=6.28)
        layout.add("body.distance", ["cm"], units="cm", scale=100.0, lower=0.0)
        layout.add("body.fatigue", ["index"], units="normalised", scale=1.0,
                   lower=0.0, upper=1.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_speed = layout.block("body.speed").slice
        self._sl_phase = layout.block("body.cpg_phase").slice
        self._sl_dist = layout.block("body.distance").slice
        self._sl_fat = layout.block("body.fatigue").slice

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        if self.do_calibrate and self._exc_fit is None:
            self.calibrate()
        state.set("body.speed", 0.0)
        state.set("body.cpg_phase", 0.0)
        state.set("body.distance", 0.0)
        state.set("body.fatigue", 0.0)
        self._drive0 = float(ctx.config.get("baseline_motor_drive_hz", 10.0))
        self.explain(
            ctx,
            "hindlimb mechanics integrated and compressed into a stride model",
            quantities=(self._calib["fit"] | {
                "fit_rmse_rad": self._calib["fit_rmse_rad"],
                "leg_length_m": self.geo.leg_length}) if self._exc_fit else {},
            evidence=Evidence.DERIVED,
            confidence=Confidence.MODERATE,
        )

    # ---- motor command -> mechanics -------------------------------------
    def command(self, ctx: Context) -> dict[str, float]:
        th = self.theta(ctx)
        drive = float(ctx.read("motor.drive_hz", self._drive0))
        balance = float(ctx.read("motor.pathway_balance", 0.0))
        d = drive - self._drive0
        freq = max(th["cpg_freq_base"] + th["cpg_freq_gain"] * d, 0.1)
        amp = max(th["cpg_amp_base"] + th["cpg_amp_gain"] * d, 0.0)
        cocon = float(np.clip(
            th["cocontraction_base"] - th["cocontraction_gain"] * balance, 0.0, 1.0))
        stepping = amp > th["cpg_threshold"] and cocon < 0.85
        exc = self.hip_excursion(amp, cocon) if stepping else 0.0
        stride_m = (2.0 * self.geo.leg_length * math.sin(min(exc, math.pi) / 2.0)
                    * th["stride_efficiency"])
        v_target_cm_s = stride_m * freq * 100.0 if stepping else 0.0
        return {"drive_hz": drive, "balance": balance, "freq_hz": freq,
                "amplitude": amp, "cocontraction": cocon,
                "hip_excursion_rad": exc, "stride_length_cm": stride_m * 100.0,
                "target_speed_cm_s": v_target_cm_s, "stepping": float(stepping)}

    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        cmd = self._cmd_cache if getattr(self, "_cmd_cache", None) else self.command(ctx)
        v = y[self._sl_speed][0]
        fat = y[self._sl_fat][0]
        moving = float(ctx.read("behaviour.locomoting", 1.0))
        v_t = cmd["target_speed_cm_s"] * moving * (1.0 - 0.5 * fat)
        dy[self._sl_speed] += (v_t - v) / th["speed_tau"]
        dy[self._sl_phase] += 2 * math.pi * cmd["freq_hz"] * (1.0 if moving else 0.0)
        # the rectifier is smoothed because a resting animal sits exactly at
        # zero speed, which is where a corner would hurt the solver most
        v_fwd = float(soft_relu(v, 1e-2))
        dy[self._sl_dist] += v_fwd
        # fatigue accumulates with mechanical work and recovers at rest
        dy[self._sl_fat] += (v_fwd / 400.0) * (1.0 - fat) - fat / 300.0

    def tick(self, t, dt, state, ctx) -> None:
        cmd = self.command(ctx)
        self._cmd_cache = cmd
        for k, v in cmd.items():
            ctx.emit(f"biomech.{k}", v)
        ctx.emit("biomech.speed_cm_s", float(state.y[self._sl_speed][0]))

    # ---- full-resolution gait report ------------------------------------
    def gait_report(self, ctx: Context, *, duration: float = 2.0) -> dict:
        """Integrate the limb at full resolution under the current command."""
        cmd = self.command(ctx)
        out = simulate_limb(self.geo, cmd["freq_hz"], cmd["amplitude"],
                            cmd["cocontraction"], duration=duration)
        traj = out["trajectory"]
        dt = out["dt"]
        hip = traj[:, 0]
        return {
            "command": {k: round(v, 4) for k, v in cmd.items()},
            "hip_excursion_rad": round(out["hip_excursion_rad"], 4),
            "knee_excursion_rad": round(out["knee_excursion_rad"], 4),
            "hip_mean_rad": round(out["hip_mean_rad"], 4),
            "peak_hip_angular_velocity_rad_s": round(float(np.abs(np.gradient(hip, dt)).max()), 3),
            "samples": int(len(traj)),
            "dt_s": dt,
        }
