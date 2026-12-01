#!/usr/bin/env python3
"""Is the occupancy error in the exposure chain or in the affinity table?

Each occupancy row gives two numbers for the same quantity: the free
concentration the model predicts over the row's window, and the free
concentration the measurement implies given the affinity the model used.
Their ratio is the error, in concentration units, but it is not attributable
on its own -- a wrong affinity and a wrong exposure look identical in one row.

Over many rows they separate, because an exposure error belongs to a compound
and an affinity error belongs to a target:

    log10(model / implied) = a[compound] + b[target] + noise

One animal has one free concentration, so every row of one compound at one
dose shares its ``a``; every row at one target shares its ``b`` whatever the
compound.  Fitting both at once is an ordinary least-squares problem with one
indeterminacy -- a constant can move between the two sets -- which is fixed
here by requiring the target effects to average zero.  That convention says
"the affinity panel is right on average", and it is a convention, not a
finding: the *spread* of the target effects is what the data determine.

Nothing here is fitted into the model.

    python scripts/occupancy_decompose.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattus.data.literature import CORPUS                      # noqa: E402
from rattus.data.literature.structures import STRUCTURES       # noqa: E402
from rattus.organism import (                                  # noqa: E402
    CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat,
)

#: Rows this close to full or empty occupancy carry almost no information
#: about a concentration: the implied value moves by orders of magnitude for
#: a measurement error of a hundredth, so they are reported and excluded.
_MIN_OCC, _MAX_OCC = 0.05, 0.95


def rows_with_both():
    """(row, model free concentration nM, implied free concentration nM)."""
    rat = VirtualRat()
    cfg = ExperimentConfig(duration_hours=110 / 60.0, resolution="molecular",
                           behaviour=False, calibrate_biomechanics=False,
                           wall_budget_s=300)
    corpus = [r for r in CORPUS if r.endpoint.startswith("occupancy")
              and r.compound in STRUCTURES]
    groups: dict[tuple, list] = defaultdict(list)
    for r in corpus:
        groups[(r.compound, r.dose_mg_kg, r.route)].append(r)

    out = []
    skipped = []
    for (name, dose, route), rs in sorted(groups.items()):
        res = rat.run(
            CompoundSpec(name=name, smiles=STRUCTURES[name],
                         doses=[DoseSpec(mg_per_kg=dose, route=route)]),
            cfg)
        pk = rat._last["handles"]["pk"]
        inter = {i.target: i for i in rat._last["handles"]["interactions"]}
        st = rat._last["orchestrator"].state
        t_min = np.array([x[0] for x in st.history]) / 60.0
        cu = np.array([pk.unbound_from_y(x[1])[0] for x in st.history]) * 1e3
        for r in rs:
            i = inter.get(r.measure)
            if i is None:
                skipped.append((r, "no interaction with this target"))
                continue
            if not (_MIN_OCC <= r.value <= _MAX_OCC):
                skipped.append((r, f"occupancy {r.value:.2f} is at the rail"))
                continue
            w = (t_min >= r.window_min[0]) & (t_min <= r.window_min[1])
            if not w.any():
                skipped.append((r, "window not reached"))
                continue
            model = float(cu[w].mean())
            implied = i.KD_nM * r.value / (1.0 - r.value)
            if model <= 0 or implied <= 0:
                skipped.append((r, "non-positive concentration"))
                continue
            out.append((r, model, implied))
        del res
    return out, skipped


def main() -> int:
    data, skipped = rows_with_both()
    if not data:
        print("no usable rows")
        return 1
    comps = sorted({r.compound for r, _, _ in data})
    tgts = sorted({r.measure for r, _, _ in data})
    ci = {c: k for k, c in enumerate(comps)}
    ti = {t: k for k, t in enumerate(tgts)}
    n, p, q = len(data), len(comps), len(tgts)
    X = np.zeros((n + 1, p + q))
    y = np.zeros(n + 1)
    for k, (r, model, implied) in enumerate(data):
        X[k, ci[r.compound]] = 1.0
        X[k, p + ti[r.measure]] = 1.0
        y[k] = np.log10(model / implied)
    # the constraint row: target effects average zero
    X[n, p:] = 1.0 / q
    y[n] = 0.0
    w = np.ones(n + 1)
    w[n] = np.sqrt(n)                      # a constraint, not an observation
    beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    fit = X[:n] @ beta
    resid = y[:n] - fit

    print(f"{n} usable rows, {p} compounds, {q} targets.  "
          f"Residual RMSE {np.sqrt((resid ** 2).mean()):.3f} log10 units "
          f"against {np.std(y[:n]):.3f} unexplained.\n")
    print("EXPOSURE: per-compound free-concentration error, model / implied")
    print("  (>1 = the model thinks the animal had more free drug than the "
          "occupancy says)")
    order = sorted(comps, key=lambda c: -beta[ci[c]])
    for c in order:
        k = sum(1 for r, _, _ in data if r.compound == c)
        print(f"  {c:16s} {10 ** beta[ci[c]]:8.2f}x   n={k}")
    print("\nAFFINITY: per-target error, relative to the panel's average")
    print("  (>1 = this target's KD is too strong for what the occupancies "
          "imply)")
    for t in sorted(tgts, key=lambda t: -beta[p + ti[t]]):
        k = sum(1 for r, _, _ in data if r.measure == t)
        print(f"  {t:10s} {10 ** beta[p + ti[t]]:8.2f}x   n={k}")

    print(f"\nspread of exposure effects : "
          f"{np.std(beta[:p]):.3f} log10 units")
    print(f"spread of affinity effects : {np.std(beta[p:]):.3f} log10 units")
    print(f"\nrows excluded: {len(skipped)}")
    reasons: dict[str, int] = defaultdict(int)
    for _r, why in skipped:
        reasons[why] += 1
    for why, k in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {k:3d}  {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
