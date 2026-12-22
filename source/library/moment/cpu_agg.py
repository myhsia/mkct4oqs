"""Aggregate CPU accounting across a case's inner joblib workers.

``time.process_time()`` in one process counts only that process.  The moment
engines hand frontiers and term lists to joblib's loky backend, whose tasks run
in separate worker processes: their CPU time never reaches the parent's
``process_time``.  Each parallel task therefore returns the CPU seconds it
spent (``process_time`` inside the worker), the parent adds them here, and an
engine's reported cumulative CPU at a checkpoint is

    process_time() - t_cpu + extra()

i.e. parent CPU since the start of the case plus the CPU of every worker task.
The accumulator belongs to the calling (case) process and is reset at the start
of each engine call; serial paths do not add anything because their CPU is
already counted by the parent's ``process_time``.
"""

import time

_EXTRA = [0.0]


def reset():
    """Zero the worker accumulator (called at the start of an engine run)."""
    _EXTRA[0] = 0.0


def add(dt):
    """Add the CPU seconds a worker task spent."""
    _EXTRA[0] += float(dt)


def extra():
    """Worker CPU seconds accumulated since :func:`reset`."""
    return _EXTRA[0]


def timed(func, *args, **kwargs):
    """Call ``func`` and return ``(result, process_time delta)``."""
    t0 = time.process_time()
    out = func(*args, **kwargs)
    return out, time.process_time() - t0
