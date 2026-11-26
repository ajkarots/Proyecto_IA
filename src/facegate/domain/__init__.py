"""Capa de dominio de FaceGate AI (entidades, puertos y política de acceso)."""

from facegate.domain.access_policy import AccessPolicyEngine
from facegate.domain.entities import (
    AccessDecision,
    AccessEvent,
    AccessStatus,
    AuthorizedPerson,
    BoundingBox,
    DoorState,
    FaceDetection,
    FacialLandmarks,
    LivenessResult,
    RecognitionMatch,
)
from facegate.domain.ports import (
    AccessLogPort,
    ActuatorPort,
    CameraPort,
    FaceEnginePort,
    LivenessDetectorPort,
    PersonRepositoryPort,
)

__all__ = [
    "AccessDecision",
    "AccessEvent",
    "AccessLogPort",
    "AccessPolicyEngine",
    "AccessStatus",
    "ActuatorPort",
    "AuthorizedPerson",
    "BoundingBox",
    "CameraPort",
    "DoorState",
    "FaceDetection",
    "FaceEnginePort",
    "FacialLandmarks",
    "LivenessDetectorPort",
    "LivenessResult",
    "PersonRepositoryPort",
    "RecognitionMatch",
]
