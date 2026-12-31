"""Noisy incident reports and Scenarios A to E.

Each scenario has a ground-truth state and a list of timestamped reports.
Planners never see the truth: they build a *belief* from the reports that have
arrived by the decision time, plan on that belief, and are scored against the
truth. This is what lets us measure invalid recommendations.

Simplification: reports name roads as "road between <node> and <node>" so a
rule-based parser can read them. The LLM Incident Agent will later read free
text and map place names to nodes; this parser is also the rule-based baseline.

Times are minutes since the scenario started.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from crisismesh.optimisation.allocation import make_plan
from crisismesh.simulation.network import _every_zone_reaches_a_shelter
from crisismesh.optimisation.routing import route_matrix
from crisismesh.state import DisasterState, Report, RoadStatus

# Typical reliability of each source (a small random jitter is added per report).
SOURCES = {"official": 0.90, "field_team": 0.80, "resident_call": 0.60, "social_media": 0.50}

BLOCKED_TEMPLATES = [
    "Road between {u} and {v} is flooded and impassable.",
    "Water logging reported: road between {u} and {v} is closed.",
    "Road between {u} and {v} is submerged, avoid.",
]
OPEN_TEMPLATES = [
    "Road between {u} and {v} is clear and open.",
    "Water has receded: road between {u} and {v} is passable again.",
]

_ROAD_RE = re.compile(r"road between (\S+) and (\S+)", re.I)
_SHELTER_RE = re.compile(r"shelter (\S+?):?\s+capacity (?:is now|now|reduced to|down to) (\d+)", re.I)
_BLOCKED_RE = re.compile(r"\b(flooded|waterlogged|impassable|closed|blocked|submerged)\b", re.I)
_OPEN_RE = re.compile(r"\b(clear|open|passable|receded|reopened)\b", re.I)


@dataclass(frozen=True)
class Observation:
    kind: Literal["road", "shelter"]
    key: object  # frozenset of two node ids for a road, shelter id for a shelter
    value: object  # True if blocked (road), new capacity (shelter)


def parse_report(report: Report) -> Observation | None:
    """Rule-based parser. Returns None when the text is not understood."""
    text = report.text
    m = _SHELTER_RE.search(text)
    if m:
        return Observation("shelter", m.group(1), int(m.group(2)))
    m = _ROAD_RE.search(text)
    if m:
        u, v = m.group(1).rstrip(".,;:"), m.group(2).rstrip(".,;:")
        if _BLOCKED_RE.search(text):  # check blocked first: "impassable" must not read as "passable"
            return Observation("road", frozenset((u, v)), True)
        if _OPEN_RE.search(text):
            return Observation("road", frozenset((u, v)), False)
    return None


def apply_reports(
    base: DisasterState,
    reports: list[Report],
    t: float,
    policy: Literal["latest", "confidence"] = "latest",
    halflife: float = 120.0,
) -> DisasterState:
    """Belief state at time t from the reports that have arrived by then.

    latest:     the newest report about a road wins (naive baseline).
    confidence: every report votes with weight = confidence * 0.5 ** (age / halflife);
                the road is blocked if the blocked weight is at least the open weight
                (ties go to blocked, the safe side). Road.confidence records the margin.
    Shelter capacity reports always use the newest report.
    """
    state = base.model_copy(deep=True)
    road_votes: dict[frozenset, list[tuple[float, bool, float]]] = defaultdict(list)
    shelter_latest: dict[str, tuple[float, int]] = {}

    for rep in sorted(reports, key=lambda r: (r.timestamp, r.id)):
        if rep.timestamp > t:
            continue
        obs = parse_report(rep)
        if obs is None:
            continue
        if obs.kind == "road":
            road_votes[obs.key].append((rep.timestamp, bool(obs.value), rep.confidence))
        else:
            shelter_latest[str(obs.key)] = (rep.timestamp, int(obs.value))

    roads = {r.key: r for r in state.roads}
    for key, votes in road_votes.items():
        road = roads.get(key)
        if road is None:
            continue
        if policy == "latest":
            _, blocked, conf = votes[-1]
            road.confidence = conf
        else:
            score = total = 0.0
            for ts, is_blocked, conf in votes:
                w = conf * 0.5 ** ((t - ts) / halflife)
                score += w if is_blocked else -w
                total += w
            blocked = score >= 0
            road.confidence = 0.5 + 0.5 * abs(score) / total if total else 1.0
        road.status = RoadStatus.BLOCKED if blocked else RoadStatus.OPEN

    for shelter in state.shelters:
        if shelter.id in shelter_latest:
            shelter.capacity = shelter_latest[shelter.id][1]
    return state


@dataclass
class NoisyScenario:
    kind: str
    name: str
    truth: DisasterState  # state at decision time
    reports: list[Report]
    t_decision: int
    prior_truth: DisasterState | None = None  # state before the event (D, E)
    t_initial: int | None = None  # time of the first plan (D, E)
    description: str = ""

    @property
    def t_final(self) -> int:
        return max([self.t_decision] + [r.timestamp for r in self.reports])

    def belief_base(self) -> DisasterState:
        """Starting belief: right structure, every road assumed open."""
        base = (self.prior_truth if self.prior_truth is not None else self.truth).model_copy(deep=True)
        for road in base.roads:
            road.status = RoadStatus.OPEN
            road.confidence = 1.0
        return base

    def belief(self, t: float | None = None, policy: Literal["latest", "confidence"] = "latest") -> DisasterState:
        return apply_reports(self.belief_base(), self.reports, self.t_decision if t is None else t, policy)


def _blocked_roads(state: DisasterState):
    return sorted((r for r in state.roads if r.status == RoadStatus.BLOCKED), key=lambda r: (r.u, r.v))


def _total_best_time(state: DisasterState) -> float:
    """Sum over zones of the fastest route time to any shelter (large penalty if none)."""
    best: dict[str, float] = {}
    for route in route_matrix(state).values():
        best[route.zone_id] = min(best.get(route.zone_id, float("inf")), route.travel_time)
    return sum(best.get(z.id, 1e6) for z in state.zones)


def _most_useful_reopening(base: DisasterState, blocked) -> object:
    """The blocked road whose reopening saves the most travel time (ties: first by id)."""
    scores = []
    for road in blocked:
        trial = base.model_copy(deep=True)
        for r in trial.roads:
            if r.key == road.key:
                r.status = RoadStatus.OPEN
        scores.append((_total_best_time(trial), road.u, road.v, road))
    scores.sort(key=lambda t: t[:3])
    return scores[0][3]


def make_noisy_scenario(
    kind: str,
    base: DisasterState,
    seed: int = 0,
    t_decision: int = 60,
    t_initial: int = 20,
    p_delay: float = 0.5,
) -> NoisyScenario:
    """Build scenario A to F from a base state that already has
    blocked roads (for example Chennai Scenario A)."""
    kind = kind.upper()
    if kind not in "ABCDEF" or len(kind) != 1:
        raise ValueError("kind must be one of A, B, C, D, E, F")
    rng = random.Random(f"{kind}-{seed}")
    truth = base.model_copy(deep=True)
    reports: list[Report] = []
    blocked = _blocked_roads(base)
    if not blocked:
        raise ValueError("base state must have at least one blocked road")

    def conf(source: str) -> float:
        return round(min(max(SOURCES[source] + rng.uniform(-0.05, 0.05), 0.05), 0.99), 2)

    def add(text: str, source: str, ts: int) -> None:
        reports.append(Report(id=f"r{len(reports) + 1}", text=text, source=source, timestamp=ts, confidence=conf(source)))

    def road_report(road, is_blocked: bool, source: str, ts: int) -> None:
        templates = BLOCKED_TEMPLATES if is_blocked else OPEN_TEMPLATES
        add(rng.choice(templates).format(u=road.u, v=road.v), source, ts)

    prior = None
    t0 = None
    description = ""

    if kind == "A":
        description = "All reports accurate and on time (control)."
        for road in blocked:
            road_report(road, True, "official", rng.randint(5, 15))

    elif kind == "B":
        description = "Some blocked-road reports arrive after the planning decision."
        delayed = {0} | {i for i in range(1, len(blocked)) if rng.random() < p_delay}
        for i, road in enumerate(blocked):
            if i in delayed:
                road_report(road, True, "field_team", t_decision + rng.randint(10, 40))
            else:
                road_report(road, True, "official", rng.randint(5, 15))

    elif kind == "C":
        description = "A reliable source says blocked; a later, less reliable source says open."
        for road in blocked:
            road_report(road, True, "official", rng.randint(5, 15))
            road_report(road, False, "social_media", rng.randint(30, 50))

    elif kind == "D":
        description = "A shelter's capacity drops after the first plan was made."
        t0 = t_initial
        prior = base.model_copy(deep=True)
        for road in blocked:
            road_report(road, True, "official", rng.randint(5, 15))
        first_plan = make_plan(base)
        load = Counter()
        for a in first_plan.allocations:
            load[a.shelter_id] += a.evacuees
        target = sorted(load, key=lambda s: (-load[s], s))[0]
        new_cap = int(truth.shelter(target).capacity * 0.3)
        truth.shelter(target).capacity = new_cap
        add(f"Shelter {target}: capacity now {new_cap}.", "official", rng.randint(25, 40))

    elif kind == "F":
        description = (
            "A blocked road really reopens; only a later, weak source (social media) says so, "
            "while the official report is stale."
        )
        reopened = _most_useful_reopening(base, blocked)
        for road in truth.roads:
            if road.key == reopened.key:
                road.status = RoadStatus.OPEN
        for road in blocked:
            road_report(road, True, "official", rng.randint(5, 15))
        road_report(reopened, False, "social_media", rng.randint(30, 50))

    else:  # E
        description = "A road used by the first plan becomes impassable afterwards."
        t0 = t_initial
        prior = base.model_copy(deep=True)
        for road in blocked:
            road_report(road, True, "official", rng.randint(5, 15))
        first_plan = make_plan(base)
        usage: Counter[frozenset] = Counter()
        for route in first_plan.routes:
            for a, b in zip(route.path, route.path[1:]):
                usage[frozenset((a, b))] += 1
        already = {r.key for r in blocked}
        roads = {r.key: r for r in base.roads}
        chosen = None
        for key in sorted(usage, key=lambda k: (-usage[k], sorted(k))):
            if _every_zone_reaches_a_shelter(base, already | {key}):
                chosen = roads[key]
                break
        if chosen is None:
            raise ValueError("no road can be blocked without cutting a zone off")
        for road in truth.roads:
            if road.key == chosen.key:
                road.status = RoadStatus.BLOCKED
        road_report(chosen, True, "official", rng.randint(25, 40))

    return NoisyScenario(
        kind=kind,
        name=f"scenario_{kind.lower()}",
        truth=truth,
        reports=sorted(reports, key=lambda r: (r.timestamp, r.id)),
        t_decision=t_decision,
        prior_truth=prior,
        t_initial=t0,
        description=description,
    )
