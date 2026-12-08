"""Recompute `progress.FALLBACK_SECONDS_PER_CALL` from the current
historical pool of `llm-calls.jsonl` files.

Reads the same pool the estimator does: `load_historical_durations()`,
the newest `HIST_WINDOW_RUNS` runs' `llm-calls.jsonl` under the jobs
root (`progress._jobs_root()`), successful calls only. It prints the
per-stage mean across all models of `duration_ms / 1000`: a call is
priced at the mean, so its fallback is one too. The fallback only
prices a stage with no history for any model (the estimator uses
another model's history for the stage before it), so the cross-model
mean is the right baseline.

Usage (from python/):

    python -m engine.scripts.refresh_fallback_constants

Prints a recommended dict to paste into progress.py: whole seconds,
one decimal for stages whose calls take under a second.
"""
from __future__ import annotations

import statistics
from collections import defaultdict


from engine.progress import (  # noqa: E402
    FALLBACK_SECONDS_PER_CALL,
    PIPELINE_STAGES,
    load_historical_durations,
)


def main() -> None:
    hist = load_historical_durations()
    by_stage: dict[str, list[float]] = defaultdict(list)
    for (stage, _model), samples in hist.items():
        by_stage[stage].extend(samples)

    print(f"Pool: {len(hist)} (stage, model) keys, "
          f"{sum(len(v) for v in by_stage.values())} successful calls")
    print()
    print(f"{'stage':<18} {'n':>5} {'mean':>9} {'prior':>9} {'delta':>9} "
          f"{'recommended':>13}")
    print("-" * 68)
    for stage in PIPELINE_STAGES:
        durs = by_stage.get(stage, [])
        n = len(durs)
        if n == 0:
            continue
        mean = statistics.fmean(durs)
        prior = FALLBACK_SECONDS_PER_CALL.get(stage, 30.0)
        rec = round(mean, 1) if mean < 1 else round(mean)
        delta = mean - prior
        flag = "  ← drift" if abs(delta) >= 5 else ""
        print(f"{stage:<18} {n:>5} {mean:>8.2f}s {prior:>8.1f}s "
              f"{delta:>+8.1f}s {rec:>12}s{flag}")
    print()
    print("Paste into FALLBACK_SECONDS_PER_CALL after rounding "
          "and updating the snapshot date / pool size in the docstring.")


if __name__ == "__main__":
    main()
