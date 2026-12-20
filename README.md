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

## Next steps

1. Check whether a Copernicus flood product exists for Chennai; otherwise build a synthetic flood layer and document it.
2. Build the Incident Understanding Agent with a local Ollama model and Pydantic structured output.
3. Add the LangGraph workflow, the three compared systems, and the experiment runner.
4. Write the related-work table in `paper/`.

## Layout

```text
src/crisismesh/
  state.py          shared state, plan and verification schema
  simulation/       scenarios.py (offline demo), network.py (OSM converter), reports.py (noisy reports, scenarios A-E)
  optimisation/     routing.py, allocation.py, constraints.py
  evaluation.py     score plans against ground truth
  agents/           (Phase 2) incident, infrastructure, resource, ...
  api/              (Phase 5) FastAPI
tests/              pytest suite
experiments/        baselines and evaluation runners
frontend/           (Phase 5) SvelteKit dashboard
paper/              IEEE LaTeX source
```
