"""Run the experiments and write results/ (CSV + Markdown tables).

Offline, simulated LLM mistakes (default; no account or key needed):
    python experiments/run_experiments.py --state data/processed/chennai_scenario_a.json \
        --seeds 10 --fault-rate 0.3

Deterministic planner only (no mistakes at all):
    python experiments/run_experiments.py --state ... --proposer deterministic

A real language model (needs an API key in an environment variable):
    export LLM_API_KEY=...        # never commit this
    python experiments/run_experiments.py --state ... --proposer llm \
        --base-url https://<provider>/v1 --model <model-name> --seeds 3

The "faulty" proposer SIMULATES language-model mistakes. Report its results as
simulated. Only the "llm" proposer measures a real model.
"""

import argparse
import os
import time
from pathlib import Path

from crisismesh.agents.proposer import DeterministicProposer, FaultyProposer, LLMProposer
from crisismesh.experiment import METRICS, run_experiment, summarize, to_markdown, write_csv
from crisismesh.llm import CachedClient, OpenAICompatClient
from crisismesh.simulation.network import load_state
from crisismesh.simulation.scenarios import make_scenario_a


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--state", default=None, help="saved DisasterState JSON (default: offline demo network)")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--kinds", default="ABCDEF")
    p.add_argument("--n-blocked", type=int, default=2)
    p.add_argument("--proposer", choices=["faulty", "deterministic", "llm"], default="faulty")
    p.add_argument("--fault-rate", type=float, default=0.3)
    p.add_argument("--base-url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--cache-dir", default="data/llm_cache")
    p.add_argument("--out", default="experiments/results")
    args = p.parse_args()

    base = load_state(args.state) if args.state else make_scenario_a()

    if args.proposer == "llm":
        key = os.environ.get(args.api_key_env)
        if not (key and args.base_url and args.model):
            raise SystemExit(f"--proposer llm needs --base-url, --model and the {args.api_key_env} variable")
        client = CachedClient(OpenAICompatClient(args.base_url, key, args.model), args.cache_dir, tag=args.model)

        def factory(seed, kind, system):
            return LLMProposer(client)

        label = f"llm:{args.model}"
    elif args.proposer == "deterministic":

        def factory(seed, kind, system):
            return DeterministicProposer()

        label = "deterministic"
    else:

        def factory(seed, kind, system):
            # same mistakes for every system on the same seed and scenario (paired comparison)
            return FaultyProposer(DeterministicProposer(), args.fault_rate, seed=f"{seed}-{kind}")

        label = f"simulated-faults:{args.fault_rate}"

    start = time.time()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    rows = run_experiment(
        base, seeds, factory, kinds=args.kinds, n_blocked=args.n_blocked,
        progress=lambda m: print(f"{m} ({time.time() - start:.0f}s)", flush=True),
    )
    out = Path(args.out)
    write_csv(rows, out / "runs.csv")
    summary = summarize(rows)

    report = [f"# Results ({label}, {args.seeds} seeds, base {base.name})\n"]
    titles = {
        "invalid_dec": "Invalid recommendations in force at decision time (lower is better)",
        "invalid_fin": "Invalid recommendations after all reports have arrived",
        "unmet_fin": "Unmet evacuees after all reports have arrived",
        "minutes_fin": "Mean planned travel time to shelter in minutes after all reports (lower is better)",
        "rejected": "Proposals rejected by the verifier (CrisisMesh only)",
        "fallbacks": "Times the verifier fell back to the OR-Tools planner",
        "calls": "Proposer calls (cost)",
    }
    for m in METRICS:
        report.append(f"## {titles[m]}\n\nMean ± 95% CI over seeds.\n\n{to_markdown(summary, m)}\n")
    (out / "results.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"Wrote {out / 'runs.csv'} and {out / 'results.md'} ({len(rows)} runs, {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
