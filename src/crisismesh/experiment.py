"""Experiment runner: three systems x scenarios A to E x many seeds.

Every seed re-chooses which roads are blocked and redraws report times,
sources and confidences, so the results are means over genuinely different
runs, not repeats of one case.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

from crisismesh.agents.proposer import Proposer
from crisismesh.evaluation import score_plan
from crisismesh.simulation.network import apply_blocked, pick_blocked_roads
from crisismesh.simulation.reports import make_noisy_scenario
from crisismesh.state import DisasterState, RoadStatus
from crisismesh.systems import RUNNERS, SYSTEMS

ProposerFactory = Callable[[int, str, str], Proposer]  # (seed, kind, system) -> proposer

METRICS = ("invalid_dec", "invalid_fin", "unmet_fin", "minutes_fin", "rejected", "fallbacks", "calls")


def reblock(base: DisasterState, seed: int, n_blocked: int) -> DisasterState:
    """Same network, but a seed-dependent choice of blocked roads (never cutting a zone off)."""
    open_state = base.model_copy(deep=True)
    for road in open_state.roads:
        road.status = RoadStatus.OPEN
    return apply_blocked(open_state, pick_blocked_roads(open_state, n=n_blocked, seed=seed))


def run_experiment(
    base: DisasterState,
    seeds: Iterable[int],
    proposer_factory: ProposerFactory,
    kinds: str = "ABCDEF",
    n_blocked: int = 2,
    systems: Iterable[str] = SYSTEMS,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    systems = tuple(systems)
    for seed in seeds:
        state = reblock(base, seed, n_blocked)
        for kind in kinds:
            try:
                scn = make_noisy_scenario(kind, state, seed=seed)
            except ValueError:  # e.g. no road can be blocked in E without cutting a zone off
                continue
            for system in systems:
                run = RUNNERS[system](scn, proposer_factory(seed, kind, system))
                dec = score_plan(scn.truth, run.plan_decision)
                fin = score_plan(scn.truth, run.plan_final)
                rows.append(
                    {
                        "seed": seed,
                        "kind": kind,
                        "system": system,
                        "invalid_dec": dec["invalid"],
                        "invalid_fin": fin["invalid"],
                        "unmet_fin": fin["unmet"],
                        "minutes_fin": fin["minutes"],
                        "rejected": run.rejected,
                        "fallbacks": run.fallbacks,
                        "calls": run.calls,
                        "parse_failures": run.parse_failures,
                    }
                )
        if progress:
            progress(f"seed {seed} done")
    return rows


def summarize(rows: list[dict], metrics: Iterable[str] = METRICS) -> dict[tuple[str, str], dict]:
    """Mean and 95% confidence half-width (normal approximation) per (kind, system)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["system"])].append(r)
    out: dict[tuple[str, str], dict] = {}
    for key, rs in groups.items():
        entry: dict = {"n": len(rs)}
        for m in metrics:
            vals = [r[m] for r in rs]
            mean = statistics.fmean(vals)
            ci = 1.96 * statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            entry[m] = (mean, ci)
        out[key] = entry
    return out


def to_markdown(summary: dict[tuple[str, str], dict], metric: str, systems: Iterable[str] = SYSTEMS) -> str:
    systems = tuple(systems)
    kinds = sorted({k for k, _ in summary})
    lines = ["| Scenario | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for kind in kinds:
        cells = []
        for s in systems:
            e = summary.get((kind, s))
            cells.append("-" if e is None else f"{e[metric][0]:.2f} ± {e[metric][1]:.2f}")
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_csv(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
