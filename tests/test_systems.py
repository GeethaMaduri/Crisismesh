import json

import pytest

from crisismesh.agents.proposer import (
    DeterministicProposer,
    FaultyProposer,
    LLMProposer,
    ProposalError,
    build_prompt,
)
from crisismesh.evaluation import score_plan
from crisismesh.llm import CachedClient, MockClient, extract_json
from crisismesh.optimisation.allocation import make_plan
from crisismesh.optimisation.constraints import verify_plan
from crisismesh.optimisation.routing import route_matrix
from crisismesh.simulation.reports import make_noisy_scenario
from crisismesh.simulation.scenarios import make_scenario_a
from crisismesh.systems import run_crisismesh, run_multi, run_single, verified_plan


def valid_reply(state):
    plan = make_plan(state)
    return json.dumps(
        {
            "allocations": [
                {"zone": a.zone_id, "shelter": a.shelter_id, "evacuees": a.evacuees}
                for a in plan.allocations
            ],
            "ambulances": [
                {"ambulance": m.ambulance_id, "zone": m.zone_id} for m in plan.ambulance_assignments
            ],
        }
    )


# ---- llm.py ----------------------------------------------------------------


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```\nDone') == {"a": 1}
    assert extract_json('noise {"a": {"b": 2}} noise') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_cached_client_calls_inner_once(tmp_path):
    inner = MockClient(["reply one", "reply two"])
    c = CachedClient(inner, tmp_path, tag="m")
    assert c.complete("s", "u") == "reply one"
    assert c.complete("s", "u") == "reply one"
    assert c.complete("s", "other") == "reply two"
    assert len(inner.prompts) == 2 and c.hits == 1 and c.misses == 2


# ---- proposers -------------------------------------------------------------


def test_llm_proposer_accepts_valid_json_and_plan_verifies():
    s = make_scenario_a()
    p = LLMProposer(MockClient([valid_reply(s)]))
    plan = p.propose(s)
    assert verify_plan(s, plan).passed and p.calls == 1


def test_llm_proposer_raises_on_garbage():
    with pytest.raises(ProposalError):
        LLMProposer(MockClient(["I cannot help with that."])).propose(make_scenario_a())
    with pytest.raises(ProposalError):
        LLMProposer(MockClient(['{"allocations": [{"zone": "a"}]}'])).propose(make_scenario_a())


def test_prompt_contains_state_and_feedback():
    s = make_scenario_a()
    text = build_prompt(s, route_matrix(s), ["SHELTER_OVER_CAPACITY: S1 too many"])
    assert "velachery: 350 people" in text and "S1" in text
    assert "REJECTED BY THE CHECKER" in text and "SHELTER_OVER_CAPACITY" in text
    assert "REJECTED" not in build_prompt(s, route_matrix(s))


def test_unknown_shelter_is_flagged_by_verifier():
    s = make_scenario_a()
    bad = json.dumps({"allocations": [{"zone": "velachery", "shelter": "NOPE", "evacuees": 10}], "ambulances": []})
    plan = LLMProposer(MockClient([bad])).propose(s)
    assert "ALLOCATION_UNKNOWN_ID" in {v.code for v in verify_plan(s, plan).errors}


def test_pair_with_no_safe_route_is_flagged_by_verifier():
    from crisismesh.state import RoadStatus

    s = make_scenario_a()
    for road in s.roads:
        if "S3" in (road.u, road.v):
            road.status = RoadStatus.BLOCKED  # S3 is cut off
    bad = json.dumps({"allocations": [{"zone": "velachery", "shelter": "S3", "evacuees": 10}], "ambulances": []})
    plan = LLMProposer(MockClient([bad])).propose(s)
    assert "ALLOCATION_NO_ROUTE" in {v.code for v in verify_plan(s, plan).errors}


def test_faulty_rate_zero_is_identity_and_rate_one_breaks_plan():
    s = make_scenario_a()
    clean = make_plan(s)
    assert FaultyProposer(DeterministicProposer(), 0.0).propose(s) == clean
    broken = FaultyProposer(DeterministicProposer(), 1.0, seed=3)
    plan = broken.propose(s)
    assert not verify_plan(s, plan).passed and broken.faults == 1 and broken.last_fault


def test_faulty_is_deterministic_for_a_seed():
    s = make_scenario_a()
    a = FaultyProposer(DeterministicProposer(), 1.0, seed="x").propose(s)
    b = FaultyProposer(DeterministicProposer(), 1.0, seed="x").propose(s)
    assert a == b


# ---- verified loop ---------------------------------------------------------


def test_verified_plan_accepts_good_proposal_without_repair():
    s = make_scenario_a()
    plan, stats = verified_plan(s, DeterministicProposer())
    assert stats.rejected == 0 and not stats.fallback and verify_plan(s, plan).passed


def test_verified_plan_repairs_after_feedback():
    s = make_scenario_a()
    client = MockClient(["not json", valid_reply(s)])
    plan, stats = verified_plan(s, LLMProposer(client), max_repairs=2)
    assert stats.parse_failures == 1 and stats.rejected == 1 and not stats.fallback
    assert "could not be parsed" in client.prompts[1][1]
    assert verify_plan(s, plan).passed


def test_verified_plan_falls_back_when_every_attempt_is_bad():
    s = make_scenario_a()
    plan, stats = verified_plan(s, FaultyProposer(DeterministicProposer(), 1.0, seed=1), max_repairs=2)
    assert stats.fallback and stats.attempts == 3 and stats.rejected == 3
    assert verify_plan(s, plan).passed


# ---- systems ---------------------------------------------------------------


def faulty(rate=0.0, seed=0):
    return FaultyProposer(DeterministicProposer(), rate, seed)


def scn(kind, seed=0):
    return make_noisy_scenario(kind, make_scenario_a(), seed=seed)


def invalid(s, plan):
    return score_plan(s.truth, plan)["invalid"]


def test_systems_agree_on_clean_scenario_with_no_faults():
    s = scn("A")
    for runner in (run_single, run_multi, run_crisismesh):
        r = runner(s, faulty(0.0))
        assert invalid(s, r.plan_decision) == 0 and invalid(s, r.plan_final) == 0


def test_conflict_scenario_c_separates_crisismesh_from_naive_systems():
    s = scn("C")
    assert invalid(s, run_single(s, faulty()).plan_decision) > 0
    assert invalid(s, run_multi(s, faulty()).plan_decision) > 0
    assert invalid(s, run_crisismesh(s, faulty()).plan_decision) == 0


def test_stale_plan_scenarios_d_and_e():
    for kind in ("D", "E"):
        s = scn(kind)
        assert invalid(s, run_single(s, faulty()).plan_final) > 0
        assert invalid(s, run_multi(s, faulty()).plan_final) == 0
        assert invalid(s, run_crisismesh(s, faulty()).plan_final) == 0


def test_delay_scenario_b_recovers_only_for_replanning_systems():
    s = scn("B")
    single, multi, cm = run_single(s, faulty()), run_multi(s, faulty()), run_crisismesh(s, faulty())
    assert invalid(s, single.plan_final) > 0
    assert invalid(s, multi.plan_decision) > 0 and invalid(s, multi.plan_final) == 0
    assert invalid(s, cm.plan_decision) > 0 and invalid(s, cm.plan_final) == 0


def test_verifier_screens_out_injected_faults_for_crisismesh_only():
    s = scn("A")
    assert invalid(s, run_single(s, faulty(1.0, seed=2)).plan_decision) > 0
    assert invalid(s, run_multi(s, faulty(1.0, seed=2)).plan_decision) > 0
    r = run_crisismesh(s, faulty(1.0, seed=2))
    assert invalid(s, r.plan_decision) == 0 and r.fallbacks >= 1 and r.rejected >= 3


def test_parse_failure_gives_empty_plan_for_unverified_systems():
    s = scn("A")
    r = run_single(s, LLMProposer(MockClient(["garbage"])))
    assert r.parse_failures == 1 and r.plan_decision.allocations == []
