"""Caso de uso: orquestación frame-a-frame del control de acceso facial."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from facegate.domain.access_policy import AccessPolicyEngine
from facegate.domain.entities import (
    AccessDecision,
    AccessEvent,
    AccessStatus,
    AuthorizedPerson,
    DoorState,
    FaceDetection,
    RecognitionMatch,
)
from facegate.domain.ports import (
    AccessLogPort,
    ActuatorPort,
    FaceEnginePort,
    LivenessDetectorPort,
    PersonRepositoryPort,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameProcessingResult:
    decision: AccessDecision
    primary_face: Optional[FaceDetection]
    all_faces: list[FaceDetection]
    door_state: DoorState


class AccessControllerUseCase:
    """Coordina detección, extracción, matching híbrido, liveness, política, actuador y auditoría."""

    def __init__(
        self,
        face_engine: FaceEnginePort,
        liveness_detector: LivenessDetectorPort,
        person_repository: PersonRepositoryPort,
        access_log: AccessLogPort,
        actuator: ActuatorPort,
        policy: AccessPolicyEngine,
        denied_log_cooldown_seconds: float = 3.0,
        save_snapshots: bool = False,
        snapshots_dir: str | Path = "data/snapshots",
    ) -> None:
        self.face_engine = face_engine
        self.liveness_detector = liveness_detector
        self.person_repository = person_repository
        self.access_log = access_log
        self.actuator = actuator
        self.policy = policy
        self.denied_log_cooldown_seconds = max(0.0, denied_log_cooldown_seconds)
        self.save_snapshots = save_snapshots
        self.snapshots_dir = Path(snapshots_dir)

        self._authorized_persons: list[AuthorizedPerson] = []
        self._last_denied_log_time: float = -1e9
        self.reload_authorized_persons()

    def reload_authorized_persons(self) -> int:
        """Recarga la caché de personas activas autorizadas desde el repositorio."""
        self._authorized_persons = self.person_repository.list_persons(active_only=True)
        return len(self._authorized_persons)

    def match_embedding(self, embedding: np.ndarray) -> RecognitionMatch:
        """Matching híbrido: evalúa centroide y muestras individuales tomando la máxima similitud."""
        best_person: Optional[AuthorizedPerson] = None
        best_similarity: float = -1.0

        for person in self._authorized_persons:
            if not person.is_active:
                continue

            candidates: list[np.ndarray] = []
            if person.centroid is not None:
                candidates.append(person.centroid)
            if person.sample_embeddings:
                candidates.extend(person.sample_embeddings)

            if not candidates:
                continue

            person_best = max(
                float(self.face_engine.compute_similarity(embedding, ref))
                for ref in candidates
            )
            if person_best > best_similarity:
                best_similarity = person_best
                best_person = person

        if best_person is None:
            return RecognitionMatch(person=None, similarity=0.0, is_match=False)

        clamped_sim = max(0.0, min(1.0, best_similarity))
        return RecognitionMatch(
            person=best_person,
            similarity=clamped_sim,
            is_match=clamped_sim >= self.policy.similarity_threshold,
        )

    def _save_snapshot_if_enabled(self, frame: np.ndarray, status: AccessStatus) -> Optional[str]:
        if not self.save_snapshots or frame is None:
            return None
        try:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            path = self.snapshots_dir / f"{status.value.lower()}_{stamp}.jpg"
            ok, buf = cv2.imencode(".jpg", frame)
            if ok:
                buf.tofile(str(path))
                return str(path)
        except Exception as exc:
            logger.warning("No se pudo guardar snapshot de auditoría: %s", exc)
        return None

    def process_frame(
        self,
        frame: np.ndarray,
        now: Optional[float] = None,
    ) -> FrameProcessingResult:
        """Ejecuta el pipeline completo sobre un frame BGR."""
        current_time = time.monotonic() if now is None else now
        door_state = self.actuator.tick(now=current_time)

        detections = self.face_engine.detect_faces(frame)
        if not detections:
            self.liveness_detector.reset()
            decision = self.policy.evaluate(
                face_detected=False,
                match=None,
                liveness=None,
                now=current_time,
            )
            return FrameProcessingResult(
                decision=decision,
                primary_face=None,
                all_faces=[],
                door_state=door_state,
            )

        # Seleccionar el rostro principal (mayor área en píxeles)
        primary_face = max(detections, key=lambda d: d.bbox.area)
        embedding = self.face_engine.extract_embedding(frame, primary_face)
        match = self.match_embedding(embedding)
        liveness = self.liveness_detector.evaluate(frame, primary_face)

        decision = self.policy.evaluate(
            face_detected=True,
            match=match,
            liveness=liveness,
            now=current_time,
        )

        if decision.status == AccessStatus.GRANTED and decision.should_unlock:
            metadata = {
                "person_id": decision.person.id if decision.person else None,
                "person_name": decision.person.name if decision.person else "Desconocido",
                "confidence": round(decision.confidence, 4),
            }
            try:
                self.actuator.unlock(
                    duration_seconds=decision.unlock_duration_seconds,
                    reason=decision.message,
                    metadata=metadata,
                )
            except Exception as exc:
                logger.error("Error fail-safe al accionar cerradura en GRANTED: %s", exc)

            snapshot = self._save_snapshot_if_enabled(frame, decision.status)
            self._record_event_safe(
                AccessEvent(
                    timestamp=datetime.now(timezone.utc),
                    status=AccessStatus.GRANTED,
                    person_id=decision.person.id if decision.person else None,
                    person_name=decision.person.name if decision.person else "Desconocido",
                    confidence=decision.confidence,
                    liveness_passed=bool(liveness.passed if liveness else True),
                    message=decision.message,
                    snapshot_path=snapshot,
                )
            )
            self.liveness_detector.reset()
            door_state = self.actuator.get_state(now=current_time)

        elif decision.status in (AccessStatus.DENIED, AccessStatus.SPOOF_SUSPECTED):
            if (current_time - self._last_denied_log_time) >= self.denied_log_cooldown_seconds:
                self._last_denied_log_time = current_time
                metadata = {
                    "person_id": decision.person.id if decision.person else None,
                    "person_name": decision.person.name if decision.person else "Desconocido",
                    "confidence": round(decision.confidence, 4),
                    "status": decision.status.value,
                }
                try:
                    self.actuator.notify_denied(reason=decision.message, metadata=metadata)
                except Exception as exc:
                    logger.error("Error fail-safe al notificar acceso denegado: %s", exc)

                snapshot = self._save_snapshot_if_enabled(frame, decision.status)
                self._record_event_safe(
                    AccessEvent(
                        timestamp=datetime.now(timezone.utc),
                        status=decision.status,
                        person_id=decision.person.id if decision.person else None,
                        person_name=decision.person.name if decision.person else "Desconocido",
                        confidence=decision.confidence,
                        liveness_passed=bool(liveness.passed if liveness else False),
                        message=decision.message,
                        snapshot_path=snapshot,
                    )
                )

        return FrameProcessingResult(
            decision=decision,
            primary_face=primary_face,
            all_faces=detections,
            door_state=door_state,
        )

    def manual_unlock(
        self,
        duration_seconds: Optional[float] = None,
        reason: str = "Apertura manual por operador",
    ) -> bool:
        """Ejecuta una apertura manual controlada y la registra en auditoría."""
        duration = duration_seconds or self.policy.unlock_duration_seconds
        ok = False
        try:
            ok = self.actuator.unlock(
                duration_seconds=duration,
                reason=reason,
                metadata={"person_id": None, "person_name": "Operador Manual", "confidence": 1.0},
            )
        except Exception as exc:
            logger.error("Error fail-safe en apertura manual: %s", exc)

        self._record_event_safe(
            AccessEvent(
                timestamp=datetime.now(timezone.utc),
                status=AccessStatus.GRANTED,
                person_id=None,
                person_name="Operador Manual",
                confidence=1.0,
                liveness_passed=True,
                message=reason,
            )
        )
        return ok

    def reset(self) -> None:
        """Reinicia la política de acceso y el detector de vida."""
        self.policy.reset()
        self.liveness_detector.reset()

    def _record_event_safe(self, event: AccessEvent) -> None:
        try:
            self.access_log.record_event(event)
        except Exception as exc:
            logger.error("Error al persistir evento de acceso: %s", exc)
