"""Small reference-vs-fast engine benchmark.

Run from the project root with, for example::

    python benchmarks/bench_engine.py --iterations 8

The reference implementation is intentionally the slow side of this
benchmark: it materializes each candidate wall and runs its readable BFS.
The reported speedup is measured for the public ``legal_actions()`` call,
not for a private helper.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter


if __package__ in (None, ""):
    # Allow ``python benchmarks/bench_engine.py`` as well as ``python -m``.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.fast_engine import FastGameState
from ai.quoridor_engine import GameState


def _measure(callable_, iterations: int) -> float:
    for _ in range(2):
        callable_()
    started = perf_counter()
    for _ in range(iterations):
        callable_()
    return (perf_counter() - started) / iterations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iterations",
        type=int,
        default=8,
        help="timed calls per implementation (default: 8)",
    )
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    reference = GameState.initial()
    fast = FastGameState.from_reference(reference)
    reference_actions = reference.legal_actions()
    fast_actions = fast.legal_actions()
    if reference_actions != fast_actions:
        raise RuntimeError("fast engine does not match the reference initial position")

    reference_seconds = _measure(reference.legal_actions, args.iterations)
    fast_seconds = _measure(fast.legal_actions, args.iterations)
    speedup = reference_seconds / fast_seconds if fast_seconds else float("inf")

    print("Quoridor initial-position legal_actions benchmark")
    print(f"  legal actions : {len(reference_actions)}")
    print(f"  reference     : {reference_seconds * 1000:.3f} ms/call")
    print(f"  fast          : {fast_seconds * 1000:.3f} ms/call")
    print(f"  speedup       : {speedup:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
