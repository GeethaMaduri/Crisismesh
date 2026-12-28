"""Check that a language-model connection works and that its plan passes the verifier.

    export LLM_API_KEY=...          # your key; never put it in a file or in Git
    python scripts/test_llm.py --base-url https://<provider>/v1 --model <model-name>

Any provider with an OpenAI-compatible chat endpoint works. Copy the base URL and the
exact model name from the provider's own documentation.
"""

import argparse
import os

from crisismesh.agents.proposer import LLMProposer, ProposalError
from crisismesh.llm import OpenAICompatClient
from crisismesh.optimisation.constraints import unmet_demand, verify_plan
from crisismesh.simulation.network import load_state
from crisismesh.simulation.scenarios import make_scenario_a


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--state", default=None, help="saved DisasterState JSON (default: offline demo network)")
    args = p.parse_args()

    key = os.environ.get(args.api_key_env)
    if not key:
        raise SystemExit(f"Set the {args.api_key_env} environment variable first (export {args.api_key_env}=...).")

    state = load_state(args.state) if args.state else make_scenario_a()
    proposer = LLMProposer(OpenAICompatClient(args.base_url, key, args.model))
    try:
        plan = proposer.propose(state)
    except ProposalError as e:
        raise SystemExit(f"The model replied, but not with a usable plan: {e}")

    print("Allocations proposed:")
    for a in plan.allocations:
        print(f"  {a.zone_id:14s} -> {a.shelter_id}: {a.evacuees}")
    print("Ambulances:", [(m.ambulance_id, m.zone_id) for m in plan.ambulance_assignments])
    result = verify_plan(state, plan)
    print(f"\nUnplaced evacuees (on paper): {unmet_demand(state, plan)}")
    print(f"Verifier: {'PASSED' if result.passed else 'FAILED'}")
    for v in result.violations:
        print(f"  [{v.severity}] {v.code}: {v.message}")


if __name__ == "__main__":
    main()
