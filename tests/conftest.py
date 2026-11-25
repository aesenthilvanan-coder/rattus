"""Test-session setup, and a way to see the suite's memory.

This reporting is here because the suite was being killed by the out-of-memory
killer in a different test each run, and there was no way to tell a test that
allocates too much from one that merely happened to be executing when the
limit was reached.  Printing resident size after every test answered it: the
size came back down each time, so nothing was accumulating, and the kills were
a single multi-gigabyte transient inside the integrator -- ``solve_ivp``
keeping every internal step -- meeting a machine that had little memory free.

The transient is fixed at the source, and this stays because the question
recurs.  ``RATTUS_TEST_RSS=1`` prints both the current size and the
high-water mark after each test; the pair is what distinguishes an expensive
test from a leaking one, which the mark alone cannot do because it never
falls.
"""

from __future__ import annotations

import gc
import os
import resource
import subprocess
import sys

import pytest

_SHOW_RSS = os.environ.get("RATTUS_TEST_RSS") == "1"


def _peak_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return usage / (1024.0 if sys.platform.startswith("linux") else 1048576.0)


def _current_mb() -> float:
    """Resident size now, which is the number that says whether memory came back.

    ``ru_maxrss`` is a high-water mark and never falls, so on its own it cannot
    tell a single large transient apart from an accumulating one.  The pair
    can: if the peak climbs while the current size returns to its earlier
    value, each test is merely expensive; if both climb together, the suite is
    holding memory it has finished with.
    """
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, timeout=5.0)
        return int(out.stdout.strip()) / 1024.0
    except Exception:                       # noqa: BLE001 - diagnostics only
        return float("nan")


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Collect between tests, and optionally report the high-water mark.

    The collection is not cosmetic: the organism holds reference cycles
    through its engines, so without it a finished test's arrays stay alive
    until the next generational collection, which may be several tests later
    and several gigabytes too late.
    """
    gc.collect()
    if _SHOW_RSS:
        print(f"\n[rss] {_current_mb():7.0f} MB now / {_peak_mb():7.0f} MB peak"
              f"  after {item.name}", flush=True)
