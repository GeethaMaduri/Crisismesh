from crisismesh.agents.proposer import DeterministicProposer, FaultyProposer
from crisismesh.experiment import reblock, run_experiment, summarize, to_markdown
from crisismesh.simulation.scenarios import make_scenario_a
from crisismesh.state import RoadStatus


def det(seed, kind, system):
    return DeterministicProposer()


def faulty(rate):
    return lambda seed, kind, system: FaultyProposer(DeterministicProposer(), rate, seed=f"{seed}-{kind}-{system}")


def blocked(state):
    return {r.key for r in state.roads if r.status == RoadStatus.BLOCKED}


def test_reblock_is_deterministic_and_varies_with_seed():
    base = make_scenario_a()
    assert blocked(reblock(base, 1, 2)) == blocked(reblock(base, 1, 2))
    assert len({frozenset(blocked(reblock(base, s, 2))) for s in range(8)}) > 1
    assert len(blocked(reblock(base, 0, 2))) == 2


def test_run_experiment_shapes_and_determinism():
    base = make_scenario_a()
    a = run_experiment(base, range(3), det)
    b = run_experiment(base, range(3), det)
    assert a == b
    assert {r["system"] for r in a} == {"single", "multi", "crisismesh"}
    assert {r["kind"] for r in a} <= set("ABCDEF")
    assert len(a) >= 3 * 3 * 4  # 3 seeds x 3 systems x at least 4 scenarios


def test_headline_pattern_without_faults():
    rows = run_experiment(make_scenario_a(), range(6), det)
    s = summarize(rows)
    # Scenario C: crisismesh handles the conflict, naive systems do not.
    assert s[("C", "crisismesh")]["invalid_dec"][0] == 0
    assert s[("C", "single")]["invalid_dec"][0] > 0
    assert s[("C", "multi")]["invalid_dec"][0] > 0
    # Stale plans: single never revises, the others do.
    for k in "DE":
        if (k, "single") in s:
            assert s[(k, "single")]["invalid_fin"][0] > 0
            assert s[(k, "multi")]["invalid_fin"][0] == 0
            assert s[(k, "crisismesh")]["invalid_fin"][0] == 0


def test_verifier_cuts_invalid_plans_under_faults():
    rows = run_experiment(make_scenario_a(), range(6), faulty(0.5), kinds="A")
    s = summarize(rows)
    assert s[("A", "crisismesh")]["invalid_dec"][0] == 0
    assert s[("A", "single")]["invalid_dec"][0] > 0
    assert s[("A", "crisismesh")]["rejected"][0] > 0


def test_markdown_table_has_every_system():
    s = summarize(run_experiment(make_scenario_a(), range(2), det, kinds="AC"))
    md = to_markdown(s, "invalid_dec")
    assert "single" in md and "multi" in md and "crisismesh" in md and "±" in md
