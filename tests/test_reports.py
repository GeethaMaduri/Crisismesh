import pytest

from crisismesh.evaluation import plan_from_belief, score_plan, stale_plan_score
from crisismesh.simulation.reports import (
    SOURCES,
    apply_reports,
    make_noisy_scenario,
    parse_report,
)
from crisismesh.simulation.scenarios import make_scenario_a
from crisismesh.state import Report, RoadStatus


def rep(text, ts=0, conf=0.9, rid="r"):
    return Report(id=rid, text=text, source="official", timestamp=ts, confidence=conf)


def scn(kind, seed=0):
    return make_noisy_scenario(kind, make_scenario_a(), seed=seed)


def test_parser_reads_blocked_open_and_shelter():
    o = parse_report(rep("Road between J_guindy and S1 is flooded and impassable."))
    assert o.kind == "road" and o.key == frozenset({"J_guindy", "S1"}) and o.value is True
    o = parse_report(rep("Water has receded: road between A and B is passable again."))
    assert o.value is False
    o = parse_report(rep("Shelter S3: capacity now 120."))
    assert (o.kind, o.key, o.value) == ("shelter", "S3", 120)
    assert parse_report(rep("The weather is nice.")) is None


def test_impassable_is_not_read_as_passable():
    assert parse_report(rep("road between A and B is impassable")).value is True


def test_generated_reports_are_all_parseable():
    for kind in "ABCDEF":
        for r in scn(kind).reports:
            assert parse_report(r) is not None, r.text


def test_same_seed_same_scenario_different_seed_differs():
    a1 = [(r.text, r.timestamp, r.confidence) for r in scn("C", 1).reports]
    a2 = [(r.text, r.timestamp, r.confidence) for r in scn("C", 1).reports]
    a3 = [(r.text, r.timestamp, r.confidence) for r in scn("C", 2).reports]
    assert a1 == a2 and a1 != a3


def test_source_confidences_are_plausible():
    for r in scn("C").reports:
        assert abs(r.confidence - SOURCES[r.source]) <= 0.06


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        make_noisy_scenario("Z", make_scenario_a())


def test_a_belief_matches_truth_and_plan_is_valid():
    s = scn("A")
    belief = s.belief(policy="latest")
    assert {r.key for r in belief.roads if r.status == RoadStatus.BLOCKED} == {
        r.key for r in s.truth.roads if r.status == RoadStatus.BLOCKED
    }
    assert score_plan(s.truth, plan_from_belief(s, s.t_decision, "latest"))["invalid"] == 0


def test_b_delay_breaks_plan_until_late_report_arrives():
    s = scn("B")
    assert score_plan(s.truth, plan_from_belief(s, s.t_decision, "latest"))["invalid"] > 0
    assert score_plan(s.truth, plan_from_belief(s, s.t_final, "latest"))["invalid"] == 0


def test_c_conflict_fools_latest_but_not_confidence():
    s = scn("C")
    assert score_plan(s.truth, plan_from_belief(s, s.t_decision, "latest"))["invalid"] > 0
    assert score_plan(s.truth, plan_from_belief(s, s.t_decision, "confidence"))["invalid"] == 0


def test_c_confidence_marks_contested_roads_with_lower_confidence():
    s = scn("C")
    belief = s.belief(policy="confidence")
    blocked = [r for r in belief.roads if r.status == RoadStatus.BLOCKED]
    assert blocked and all(0.5 <= r.confidence < 1.0 for r in blocked)


def test_d_stale_plan_exceeds_shrunken_shelter_but_replan_is_valid():
    s = scn("D")
    stale = stale_plan_score(s)
    assert "SHELTER_OVER_CAPACITY" in stale["codes"]
    replanned = score_plan(s.truth, plan_from_belief(s, s.t_decision, "confidence"))
    assert replanned["invalid"] == 0 and replanned["unmet"] > 0


def test_e_stale_plan_uses_newly_blocked_road_but_replan_is_valid():
    s = scn("E")
    assert "ROUTE_BLOCKED" in stale_plan_score(s)["codes"]
    assert score_plan(s.truth, plan_from_belief(s, s.t_decision, "confidence"))["invalid"] == 0


def test_reports_after_decision_time_are_ignored():
    s = scn("B")
    late = [r for r in s.reports if r.timestamp > s.t_decision]
    assert late
    belief = apply_reports(s.belief_base(), s.reports, s.t_decision, "latest")
    blocked_keys = {r.key for r in belief.roads if r.status == RoadStatus.BLOCKED}
    for r in late:
        from crisismesh.simulation.reports import parse_report as p
        assert p(r).key not in blocked_keys


def test_scenario_f_road_really_reopens():
    s = scn("F")
    blocked_truth = {r.key for r in s.truth.roads if r.status.value == "blocked"}
    blocked_base = {r.key for r in make_scenario_a().roads if r.status.value == "blocked"}
    assert len(blocked_truth) == len(blocked_base) - 1
    assert any(r.source == "social_media" and parse_report(r).value is False for r in s.reports)
