"""Pure data structures representing scheduler jobs, active runs, and plans."""

from __future__ import annotations

from dataclasses import dataclass, field

from ruqola.policy import GPUQ

HOUR = 3600.0
MAX_RUNTIME_H = GPUQ.max_runtime_hours


@dataclass(frozen=True)
class Job:
    """A request for whole cards with optional VRAM stacking and duration limit."""

    id: str
    user: str
    gpus: int
    mem_gb: float | None
    limit_h: float
    submit_t: float
    join: tuple[int, ...] = ()


@dataclass(frozen=True)
class Running:
    """A job holding specific cards since start_t."""

    job: Job
    cards: tuple[int, ...]
    start_t: float

    @property
    def end_by(self) -> float:
        return self.start_t + self.job.limit_h * HOUR


@dataclass(frozen=True)
class Start:
    """Decision to start a queued job on selected cards immediately."""

    job_id: str
    cards: tuple[int, ...]


@dataclass(frozen=True)
class Reservation:
    """A promised future start time and card set for a waiting job."""

    job_id: str
    start_t: float
    cards: tuple[int, ...]


def _empty_starts() -> list[Start]:
    return []


def _empty_reservations() -> list[Reservation]:
    return []


def _empty_waiting() -> dict[str, str]:
    return {}


@dataclass
class Plan:
    """Planner output: immediate starts, reservations, and waiting reasons."""

    starts: list[Start] = field(default_factory=_empty_starts)
    reservations: list[Reservation] = field(default_factory=_empty_reservations)
    waiting: dict[str, str] = field(default_factory=_empty_waiting)
