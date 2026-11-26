"""Entidades puras del dominio de control de acceso biométrico."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass(frozen=True)
class FacialLandmarks:
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose_tip: tuple[float, float]
    right_mouth: tuple[float, float]
    left_mouth: tuple[float, float]

    def as_points(self) -> list[tuple[float, float]]:
        return [
            self.right_eye,
            self.left_eye,
            self.nose_tip,
            self.right_mouth,
            self.left_mouth,
        ]


@dataclass
class FaceDetection:
    bbox: BoundingBox
    score: float
    landmarks: FacialLandmarks
    raw_face: Optional[np.ndarray] = None


@dataclass
class AuthorizedPerson:
    id: Optional[int]
    name: str
    role: str = "Usuario"
    is_active: bool = True
    created_at: Optional[datetime] = None
    centroid: Optional[np.ndarray] = None
    sample_embeddings: list[np.ndarray] = field(default_factory=list)


@dataclass(frozen=True)
class RecognitionMatch:
    person: Optional[AuthorizedPerson]
    similarity: float
    is_match: bool


@dataclass(frozen=True)
class LivenessResult:
    passed: bool
    score: float
    reason: str
    challenge_prompt: Optional[str] = None
    is_warmup: bool = False


class AccessStatus(str, Enum):
    GRANTED = "GRANTED"
    DENIED = "DENIED"
    VERIFYING = "VERIFYING"
    COOLDOWN = "COOLDOWN"
    SPOOF_SUSPECTED = "SPOOF_SUSPECTED"
    NO_FACE = "NO_FACE"


@dataclass(frozen=True)
class AccessDecision:
    status: AccessStatus
    message: str
    person: Optional[AuthorizedPerson] = None
    confidence: float = 0.0
    liveness: Optional[LivenessResult] = None
    confirmation_progress: float = 0.0
    should_unlock: bool = False
    unlock_duration_seconds: float = 0.0
    cooldown_remaining: float = 0.0


@dataclass
class AccessEvent:
    timestamp: datetime
    status: AccessStatus
    person_id: Optional[int]
    person_name: str
    confidence: float
    liveness_passed: bool
    message: str
    snapshot_path: Optional[str] = None
    id: Optional[int] = None


@dataclass(frozen=True)
class DoorState:
    is_unlocked: bool
    unlocked_until: Optional[float] = None
    remaining_seconds: float = 0.0
    last_reason: str = ""
