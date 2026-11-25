"""Running many simulations in separate processes, and surviving it.

Every sweep in this package -- a scorecard pass, an ensemble -- is a list of
independent simulations, and two properties matter more than speed.

**Memory must be returned between simulations.** One integrated-resolution run
allocates on the order of a gigabyte in transient arrays, and CPython does not
hand freed arena memory back to the operating system. Run in one process, a
sweep's resident size therefore grows to the sum of every run's worst
fragmentation until the kernel kills it. One process per simulation bounds it
to one run's worth per worker.

**A worker that dies must be reported, not waited on.** This is the part a
process pool does not give. ``ProcessPoolExecutor`` can deadlock when a child
is killed abruptly -- SIGKILL from the out-of-memory killer, a segfault in a
native library -- because the child may die holding the lock on the queue the
parent is reading: the parent then blocks forever, and so does its shutdown,
so even the ``with`` block cannot exit. A sweep that hangs is worse than one
that fails, because it is indistinguishable from one that is still working,
and the per-simulation wall budget cannot save it: that budget is enforced
*inside* the worker, which is the thing that died.

So this is deliberately not a pool. One process per task, a queue the parent
reads with a timeout, a hard deadline per task, and an unconditional kill when
it passes. Every task ends in exactly one of three states -- a result, an
error, or a timeout -- and the caller gets all three.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_mod
import time
from typing import Any, Callable, Iterable, Sequence

#: Extra time beyond a task's own wall budget before the parent kills it.
#: A spawned worker has to import NumPy and SciPy and rebuild the organism
#: before its own budget starts applying, so a deadline equal to the budget
#: would kill healthy workers on a loaded machine.
STARTUP_GRACE_S = 90.0

#: How long a worker found dead is given for its result to come off the queue
#: before it is reported as having produced none.
#:
#: A worker puts its result on the queue and then exits, and the parent may
#: notice the exit before it reads the queue.  Concluding from the exit alone
#: that nothing was produced is wrong, and wrong in the worst direction: the
#: task is reported as a failure, the result then arrives and is recorded as a
#: success, and the same task appears in both maps.  Any caller counting
#: failures sees one that never happened.  So a dead worker is not judged until
#: the queue has been read again, which the one-second read below guarantees
#: happens at least twice within this window.
DEAD_DRAIN_GRACE_S = 3.0


def _child(func: Callable[[Any], Any], key: str, payload: Any,
           out: "mp.Queue") -> None:
    """Run one task and put its outcome on the queue.

    The result is sent from inside the child rather than returned, so that a
    crash after the work is done still delivers whatever was produced, and an
    exception is delivered as text rather than as an unpicklable traceback.
    """
    try:
        out.put((key, func(payload), None))
    except BaseException as exc:            # noqa: BLE001 - reported, not raised
        out.put((key, None, f"{type(exc).__name__}: {exc}"))


def run_tasks(
    func: Callable[[Any], Any],
    tasks: Sequence[tuple[str, Any]],
    *,
    workers: int = 1,
    task_timeout_s: float | None = None,
    on_done: Callable[[str, Any, str | None], None] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run ``func`` on each task in its own process.

    ``tasks`` is a sequence of ``(key, payload)``; ``func`` and every payload
    must be importable and picklable, because the start method is *spawn* (the
    only safe one here: forking a process that holds a BLAS thread pool is how
    a sweep acquires a deadlock that only appears under load).

    Returns ``(results, errors)``, both keyed by task key. Every task appears
    in exactly one of them, including a task whose worker was killed from
    outside, which is the case this function exists for.
    """
    if not tasks:
        return {}, {}
    workers = max(1, int(workers))
    ctx = mp.get_context("spawn")
    out: "mp.Queue" = ctx.Queue()
    deadline_for = task_timeout_s + STARTUP_GRACE_S if task_timeout_s else None

    pending = list(tasks)
    running: dict[str, tuple[Any, float]] = {}
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    #: when a worker was first seen to have exited, for DEAD_DRAIN_GRACE_S
    dead_since: dict[str, float] = {}

    def report(key: str, value: Any, err: str | None) -> None:
        if err is None:
            results[key] = value
        else:
            errors[key] = err
        if on_done is not None:
            on_done(key, value, err)

    try:
        while pending or running:
            while pending and len(running) < workers:
                key, payload = pending.pop(0)
                proc = ctx.Process(target=_child,
                                   args=(func, key, payload, out),
                                   daemon=True)
                proc.start()
                running[key] = (proc,
                                time.monotonic() + deadline_for
                                if deadline_for else float("inf"))

            try:
                key, value, err = out.get(timeout=1.0)
            except queue_mod.Empty:
                pass
            else:
                proc = running.pop(key, (None, 0.0))[0]
                dead_since.pop(key, None)
                if proc is not None:
                    proc.join(timeout=30.0)
                    if proc.is_alive():          # delivered, then would not exit
                        _kill(proc)
                report(key, value, err)

            now = time.monotonic()
            for key, (proc, deadline) in list(running.items()):
                if now > deadline:
                    _kill(proc)
                    running.pop(key, None)
                    dead_since.pop(key, None)
                    report(key, None,
                           f"killed after {deadline_for:.0f}s without a result "
                           "(its own wall budget should have stopped it first)")
                elif not proc.is_alive():
                    # Exited.  Whether it produced anything is not yet known:
                    # its result may be sitting on the queue unread, so the
                    # verdict waits for DEAD_DRAIN_GRACE_S of further queue
                    # reads.  If the result arrives, the branch above pops the
                    # task and this one never sees it again.  If it does not,
                    # the worker was killed from outside or died in a way
                    # Python could not report -- the case a process pool turns
                    # into a hang.
                    first_seen = dead_since.setdefault(key, now)
                    if now - first_seen < DEAD_DRAIN_GRACE_S:
                        continue
                    proc.join(timeout=5.0)
                    code = proc.exitcode
                    running.pop(key, None)
                    dead_since.pop(key, None)
                    report(key, None,
                           f"worker exited with code {code} and produced no "
                           "result" + (" (killed, most likely out of memory)"
                                       if code in (-9, 137, -6) else ""))
    finally:
        for proc, _ in running.values():
            _kill(proc)
        out.close()
        out.cancel_join_thread()

    return results, errors


def _kill(proc: Any) -> None:
    """End a worker, without waiting on it for long enough to matter."""
    try:
        proc.kill()
    except Exception:                       # noqa: BLE001 - already gone
        pass
    try:
        proc.join(timeout=10.0)
    except Exception:                       # noqa: BLE001
        pass


def default_workers(requested: int | None = None) -> int:
    """How many simulations to run at once.

    One run holds roughly a gigabyte at its peak, so the limit is memory
    rather than cores: enough workers to use the machine, few enough that the
    out-of-memory killer never has to choose for us.
    """
    if requested:
        return max(1, int(requested))
    cores = os.cpu_count() or 2
    return max(1, min(4, cores - 1))


def iter_keyed(items: Iterable[Any],
               key: Callable[[Any], str]) -> list[tuple[str, Any]]:
    """Pair each item with its key, which is what :func:`run_tasks` takes."""
    return [(key(it), it) for it in items]
