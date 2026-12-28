# CrisisMesh

Confidence-aware multi-agent coordination with constraint-based verification for dynamic flood response (Chennai).

Research prototype and decision-support tool. It is not an autonomous system for issuing real emergency instructions; every plan needs human approval.

## What works today (Phase 1 start)

- Typed shared state (`src/crisismesh/state.py`).
- Scenario A: 5 Chennai-named zones, 3 shelters, 8 ambulances, 2 blocked roads. The network, populations and capacities are **illustrative placeholders** until the OSM graph replaces them.
- Safe routing with Dijkstra and A* that skips blocked roads.
- OR-Tools evacuee allocation and a greedy ambulance placeholder.
- A deterministic verifier that catches blocked or broken routes, shelter and zone over-allocation, and double-assigned ambulances.
- Noisy report generator and Scenarios A to E (`simulation/reports.py`), a rule-based report parser, naive vs confidence-weighted belief building, and plan scoring against ground truth (`evaluation.py`).

Try the noise demo: `python -m crisismesh.demo_noise --state data/processed/chennai_scenario_a.json`

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows WSL2: same commands
pip install -e ".[dev]"
pytest
python -m crisismesh.demo
```

Services (optional until Phase 4):

```bash
cp .env.example .env          # then set POSTGRES_PASSWORD
docker compose up -d
```

## Build the real Chennai scenario (run on your own laptop, needs internet)

Use a terminal in the repo folder (VS Code terminal; on Windows use WSL2 Ubuntu).

```bash
pip install -e ".[dev,geo]"                    # adds osmnx, geopandas, shapely
python scripts/fetch_chennai_graph.py          # downloads roads -> data/raw/chennai_drive.graphml
python scripts/list_candidates.py              # lists real schools, colleges, hospitals near each zone
# edit data/chennai_config.json: move points, set real shelter and depot locations
python scripts/build_chennai_scenario.py       # converts, blocks 2 roads, plans, verifies
pytest
```

Every coordinate, evacuee count and capacity in `data/chennai_config.json` is an assumption. Document each one.

## Systems and experiments

Three systems are compared on scenarios A to F (see `src/crisismesh/systems.py`):

| System | Belief | Replans on later reports | Verifier |
| --- | --- | --- | --- |
| single | newest report wins | no | no |
| multi | newest report wins | yes | no |
| crisismesh | confidence-weighted | yes | yes, with repair and a safe fallback |

A proposer suggests the allocation (the OR-Tools planner, a language model, or a
fault-injecting wrapper that SIMULATES language-model mistakes). Routes always come
from code. Results are scored against the ground truth, never against the belief.

```bash
# offline, simulated mistakes (no key needed); about 1 minute per seed on the Chennai graph
python experiments/run_experiments.py --state data/processed/chennai_scenario_a.json --seeds 10 --fault-rate 0.3

# a real language model (check the connection first)
export LLM_API_KEY=...        # never commit a key
python scripts/test_llm.py --base-url https://<provider>/v1 --model <model-name>
python experiments/run_experiments.py --state data/processed/chennai_scenario_a.json \
    --proposer llm --base-url https://<provider>/v1 --model <model-name> --seeds 3
```

Output goes to `experiments/results/` (`runs.csv`, `results.md`). Results from `--proposer faulty`
are simulated and must be labelled that way in the paper; only `--proposer llm` measures a real model.
Model replies are cached in `data/llm_cache/`, so reruns are free and identical.

## Next steps

1. Check whether a Copernicus flood product exists for Chennai; otherwise build a synthetic flood layer and document it.
2. Add a scenario where the later, less reliable report is the correct one (a road that really reopened), to show the cost of cautious confidence handling.
3. Run the real-LLM experiment on a small number of seeds.
4. Wire the agents into a LangGraph workflow with a human approval interrupt.
5. Write the related-work table in `paper/`.

## Layout

```text
src/crisismesh/
  state.py          shared state, plan and verification schema
  simulation/       scenarios.py (offline demo), network.py (OSM converter), reports.py (noisy reports, scenarios A-F)
  optimisation/     routing.py, allocation.py, constraints.py
  evaluation.py     score plans against ground truth
  llm.py, systems.py, experiment.py   LLM client, the three systems, experiment runner
  agents/           proposer.py (LLM, deterministic, fault-injecting); more agents to come
  api/              (Phase 5) FastAPI
tests/              pytest suite
experiments/        baselines and evaluation runners
frontend/           (Phase 5) SvelteKit dashboard
paper/              IEEE LaTeX source
```
