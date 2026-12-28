"""Show how noisy reports break plans, with no verification layer yet.

    python -m crisismesh.demo_noise
    python -m crisismesh.demo_noise --state data/processed/chennai_scenario_a.json

Columns are the number of hard-constraint violations of the plan when scored
against the ground truth (0 is good):
  latest@decision      naive belief (newest report wins), plan at decision time
  confidence@decision  confidence-weighted belief, plan at decision time
  after all reports    confidence-weighted belief once every report has arrived
  stale plan           the first plan, never revised (scenarios D and E)
"""

from __future__ import annotations

import argparse

from crisismesh.evaluation import plan_from_belief, score_plan, stale_plan_score
from crisismesh.simulation.network import load_state
from crisismesh.simulation.reports import make_noisy_scenario
from crisismesh.simulation.scenarios import make_scenario_a


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--state", default=None, help="saved DisasterState JSON (default: offline demo)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    base = load_state(args.state) if args.state else make_scenario_a()

    print(f"Base: {base.name}\n")
    header = f"{'':4s}{'latest@decision':>17s}{'confidence@decision':>21s}{'after all reports':>19s}{'stale plan':>12s}"
    print(header)
    for kind in "ABCDEF":
        scn = make_noisy_scenario(kind, base, seed=args.seed)
        a = score_plan(scn.truth, plan_from_belief(scn, scn.t_decision, "latest"))
        b = score_plan(scn.truth, plan_from_belief(scn, scn.t_decision, "confidence"))
        c = score_plan(scn.truth, plan_from_belief(scn, scn.t_final, "confidence"))
        s = stale_plan_score(scn)
        stale = "-" if s is None else str(s["invalid"])
        print(f"{kind:4s}{a['invalid']:>17d}{b['invalid']:>21d}{c['invalid']:>19d}{stale:>12s}   {scn.description}")


if __name__ == "__main__":
    main()
