"""Shared disaster state and plan schema.

Every agent reads and updates these typed objects, so agents exchange
validated data instead of free text. Times are minutes, except report
timestamps, which are minutes since the scenario started.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RoadStatus(str, Enum):
    OPEN = "open"
    BLOCKED = "blocked"


class Report(BaseModel):
    id: str
    text: str
    source: str
    timestamp: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)


class Road(BaseModel):
    u: str
    v: str
    travel_time: float = Field(gt=0)
    status: RoadStatus = RoadStatus.OPEN
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def key(self) -> frozenset[str]:
        return frozenset((self.u, self.v))


class Zone(BaseModel):
    id: str
    name: str
    node: str
    evacuees: int = Field(ge=0)


class Shelter(BaseModel):
    id: str
    name: str
    node: str
    capacity: int = Field(ge=0)
    load: int = Field(default=0, ge=0)

    @property
    def free(self) -> int:
        return max(self.capacity - self.load, 0)


class Ambulance(BaseModel):
    id: str
    depot_node: str


class DisasterState(BaseModel):
    """Everything the agents share about one scenario at one moment."""

    name: str
    seed: int = 0
    nodes: list[str]
    roads: list[Road]
    zones: list[Zone]
    shelters: list[Shelter]
    ambulances: list[Ambulance]
    reports: list[Report] = Field(default_factory=list)

    def zone(self, zone_id: str) -> Zone:
        return next(z for z in self.zones if z.id == zone_id)

    def shelter(self, shelter_id: str) -> Shelter:
        return next(s for s in self.shelters if s.id == shelter_id)


class Route(BaseModel):
    zone_id: str
    shelter_id: str
    path: list[str]
    travel_time: float


class Allocation(BaseModel):
    zone_id: str
    shelter_id: str
    evacuees: int = Field(gt=0)


class AmbulanceAssignment(BaseModel):
    ambulance_id: str
    zone_id: str


class Plan(BaseModel):
    routes: list[Route] = Field(default_factory=list)
    allocations: list[Allocation] = Field(default_factory=list)
    ambulance_assignments: list[AmbulanceAssignment] = Field(default_factory=list)


class Violation(BaseModel):
    code: str
    message: str
    severity: Literal["error", "warning"] = "error"


class VerificationResult(BaseModel):
    violations: list[Violation] = Field(default_factory=list)

    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "error"]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors
