"""Puertos (interfaces) de la Arquitectura Hexagonal para FaceGate AI."""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

from facegate.domain.entities import (
    AccessEvent,
    AuthorizedPerson,
    BoundingBox,
    DoorState,
    FaceDetection,
    LivenessResult,
)


@runtime_checkable
class FaceEnginePort(Protocol):
    def detect_faces(self, frame: np.ndarray) -> list[FaceDetection]:
        ...

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetection) -> np.ndarray:
        ...

    def compute_similarity(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        ...

    def compute_sharpness(self, frame: np.ndarray, bbox: BoundingBox) -> float:
        ...


@runtime_checkable
class LivenessDetectorPort(Protocol):
    def evaluate(self, frame: np.ndarray, detection: FaceDetection) -> LivenessResult:
        ...

    def reset(self) -> None:
        ...


@runtime_checkable
class PersonRepositoryPort(Protocol):
    def create_person(
        self,
        name: str,
        role: str,
        centroid: np.ndarray,
        sample_embeddings: list[np.ndarray],
    ) -> AuthorizedPerson:
        ...

    def get_person(self, person_id: int) -> Optional[AuthorizedPerson]:
        ...

    def list_persons(self, active_only: bool = False) -> list[AuthorizedPerson]:
        ...

    def set_person_active(self, person_id: int, is_active: bool) -> bool:
        ...

    def delete_person(self, person_id: int) -> bool:
        ...


@runtime_checkable
class AccessLogPort(Protocol):
    def record_event(self, event: AccessEvent) -> int:
        ...

    def list_events(self, limit: int = 50) -> list[AccessEvent]:
        ...

    def get_stats(self) -> dict[str, Any]:
        ...


@runtime_checkable
class ActuatorPort(Protocol):
    def unlock(
        self,
        duration_seconds: float,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        ...

    def lock(self, reason: str = "") -> bool:
        ...

    def notify_denied(
        self,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        ...

    def tick(self, now: Optional[float] = None) -> DoorState:
        ...

    def get_state(self, now: Optional[float] = None) -> DoorState:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class CameraPort(Protocol):
    def open(self) -> None:
        ...

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        ...

    def release(self) -> None:
        ...

    def is_opened(self) -> bool:
        ...
