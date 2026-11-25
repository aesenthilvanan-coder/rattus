#!/usr/bin/env python3
"""Run the test suite in sequential chunks, each in its own process.

This exists because the suite was being killed by the out-of-memory killer in
a different test each run, which is the worst kind of failure: it looks like a
defect in whichever innocent test happened to be executing.  The cause was an
unbounded allocation in the integrator -- ``solve_ivp`` returning every
internal step it took, several gigabytes of it at 717 states, when only the
final column was ever read -- and that is fixed at the source, so the suite
now peaks well under a gigabyte.

The chunking stays as the defence rather than the fix.  The heaviest tests
still integrate whole organisms, CPython does not return freed arena memory to
the operating system, and a machine that is short of memory for an unrelated
reason -- a local model server, a virtual machine -- can still run out.  Split
across several shorter processes the peak is one chunk's worth, and a chunk
that dies is reported as killed while the remaining chunks still run, so the
diagnosis is never ambiguous again.  The cost is re-importing NumPy and SciPy
a few times.

    python scripts/run_suite.py                  # both files, 4 chunks each
    python scripts/run_suite.py --chunks 6       # smaller peak, more overhead
    python scripts/run_suite.py tests/test_twin.py
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_FILES = ("tests/test_rattus.py", "tests/test_twin.py")


def collect(path: str) -> list[str]:
    """Test ids in the order pytest would run them."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", path, "-q", "--collect-only"],
        cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stdout + out.stderr)
        raise SystemExit(f"collection failed for {path}")
    return [ln.strip() for ln in out.stdout.splitlines() if "::" in ln]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=list(DEFAULT_FILES))
    ap.add_argument("--chunks", type=int, default=4,
                    help="processes per file; more means a lower peak")
    args = ap.parse_args()

    failures: list[str] = []
    passed = 0
    for path in args.files or DEFAULT_FILES:
        ids = collect(path)
        if not ids:
            failures.append(f"{path}: collected nothing")
            continue
        size = max(1, -(-len(ids) // max(1, args.chunks)))
        chunks = [ids[i:i + size] for i in range(0, len(ids), size)]
        print(f"\n=== {path}: {len(ids)} tests in {len(chunks)} processes",
              flush=True)
        for n, chunk in enumerate(chunks, 1):
            print(f"--- chunk {n}/{len(chunks)} ({len(chunk)} tests)",
                  flush=True)
            res = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", *chunk],
                cwd=ROOT)
            if res.returncode == 0:
                passed += len(chunk)
            else:
                killed = res.returncode < 0 or res.returncode == 137
                failures.append(
                    f"{path} chunk {n} exited {res.returncode}"
                    + (" (killed -- most likely out of memory; close other"
                       " memory-heavy processes or raise --chunks)"
                       if killed else ""))

    print("\n=== summary")
    print(f"{passed} tests passed in chunks that exited cleanly")
    for f in failures:
        print(f"FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
