"""Pruebas de aplicación: AccessControllerUseCase, EnrollPersonUseCase, UserManagementUseCase y Dashboard."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2
import numpy as np

from facegate.application.access_controller import AccessControllerUseCase
from facegate.application.enroll_person import EnrollPersonUseCase
from facegate.application.manage_users import UserManagementUseCase
from facegate.domain.access_policy import AccessPolicyEngine
from facegate.domain.entities import (
    AccessStatus,
    BoundingBox,
    DoorState,
    FaceDetection,
    FacialLandmarks,
    LivenessResult,
)
from facegate.infrastructure.ai.yunet_sface_engine import cosine_similarity, l2_normalize
from facegate.infrastructure.persistence.sqlite_repository import SQLiteAccessRepository
from facegate.presentation.web_dashboard import create_dashboard_app


def _make_detection(x: int = 50, y: int = 50, w: int = 120, h: int = 120, score: float = 0.95) -> FaceDetection:
    lm = FacialLandmarks(
        right_eye=(x + w * 0.35, y + h * 0.35),
        left_eye=(x + w * 0.65, y + h * 0.35),
        nose_tip=(x + w * 0.50, y + h * 0.55),
        right_mouth=(x + w * 0.38, y + h * 0.75),
        left_mouth=(x + w * 0.62, y + h * 0.75),
    )
    return FaceDetection(bbox=BoundingBox(x, y, w, h), score=score, landmarks=lm)


class FakeFaceEngine:
    def __init__(self) -> None:
        self.detections: list[FaceDetection] = []
        self.embedding: np.ndarray = l2_normalize(np.ones(128, dtype=np.float32))
        self.sharpness: float = 120.0
        self.last_extracted_detection: Optional[FaceDetection] = None

    def detect_faces(self, frame: np.ndarray) -> list[FaceDetection]:
        return list(self.detections)

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetection) -> np.ndarray:
        self.last_extracted_detection = detection
        return self.embedding.copy()

    def compute_similarity(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        return cosine_similarity(embedding_a, embedding_b)

    def compute_sharpness(self, frame: np.ndarray, bbox: BoundingBox) -> float:
        return self.sharpness


class FakeLivenessDetector:
    def __init__(self, result: Optional[LivenessResult] = None) -> None:
        self.result = result or LivenessResult(passed=True, score=0.9, reason="OK")
        self.reset_calls = 0

    def evaluate(self, frame: np.ndarray, detection: FaceDetection) -> LivenessResult:
        return self.result

    def reset(self) -> None:
        self.reset_calls += 1


class FakeActuator:
    def __init__(self, fail_on_unlock: bool = False) -> None:
        self.fail_on_unlock = fail_on_unlock
        self.unlock_calls: list[tuple[float, str]] = []
        self.denied_calls: list[str] = []
        self._unlocked_until: Optional[float] = None

    def unlock(self, duration_seconds: float, reason: str = "", metadata: Optional[dict[str, Any]] = None) -> bool:
        if self.fail_on_unlock:
            raise RuntimeError("Fallo simulado de hardware")
        self.unlock_calls.append((duration_seconds, reason))
        self._unlocked_until = 9999.0
        return True

    def lock(self, reason: str = "") -> bool:
        self._unlocked_until = None
        return True

    def notify_denied(self, reason: str = "", metadata: Optional[dict[str, Any]] = None) -> None:
        self.denied_calls.append(reason)

    def tick(self, now: Optional[float] = None) -> DoorState:
        return self.get_state(now=now)

    def get_state(self, now: Optional[float] = None) -> DoorState:
        return DoorState(
            is_unlocked=self._unlocked_until is not None,
            unlocked_until=self._unlocked_until,
            remaining_seconds=3.0 if self._unlocked_until is not None else 0.0,
        )

    def close(self) -> None:
        pass


class TestAccessControllerAndApplication(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = SQLiteAccessRepository(":memory:")
        self.engine = FakeFaceEngine()
        self.liveness = FakeLivenessDetector()
        self.actuator = FakeActuator()
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

        # Embeddings ortogonales para Alice y Desconocido
        self.vec_alice = np.zeros(128, dtype=np.float32)
        self.vec_alice[0] = 1.0
        self.vec_alice_alt = np.zeros(128, dtype=np.float32)
        self.vec_alice_alt[1] = 1.0
        self.vec_stranger = np.zeros(128, dtype=np.float32)
        self.vec_stranger[2] = 1.0

        self.person_alice = self.repo.create_person(
            name="Alice",
            role="Ingeniera",
            centroid=self.vec_alice,
            sample_embeddings=[self.vec_alice, self.vec_alice_alt],
        )

    def tearDown(self) -> None:
        self.repo.close()

    def test_full_grant_pipeline_and_hybrid_sample_matching(self) -> None:
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=2, cooldown_seconds=5.0)
        controller = AccessControllerUseCase(
            face_engine=self.engine,
            liveness_detector=self.liveness,
            person_repository=self.repo,
            access_log=self.repo,
            actuator=self.actuator,
            policy=policy,
        )

        # Usar la muestra alternativa (ortogonal al centroide) -> el matching híbrido debe reconocer a Alice
        small_face = _make_detection(10, 10, 60, 60)
        big_face = _make_detection(80, 40, 140, 140)
        self.engine.detections = [small_face, big_face]
        self.engine.embedding = self.vec_alice_alt

        r1 = controller.process_frame(self.frame, now=1.0)
        self.assertEqual(r1.decision.status, AccessStatus.VERIFYING)
        self.assertIs(r1.primary_face, big_face)
        self.assertIs(self.engine.last_extracted_detection, big_face)

        r2 = controller.process_frame(self.frame, now=1.1)
        self.assertEqual(r2.decision.status, AccessStatus.GRANTED)
        self.assertEqual(len(self.actuator.unlock_calls), 1)
        events = self.repo.list_events(limit=10)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].status, AccessStatus.GRANTED)
        self.assertEqual(events[0].person_name, "Alice")

    def test_actuator_failure_is_failsafe_and_does_not_crash(self) -> None:
        failing_actuator = FakeActuator(fail_on_unlock=True)
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=1)
        controller = AccessControllerUseCase(
            face_engine=self.engine,
            liveness_detector=self.liveness,
            person_repository=self.repo,
            access_log=self.repo,
            actuator=failing_actuator,
            policy=policy,
        )
        self.engine.detections = [_make_detection()]
        self.engine.embedding = self.vec_alice

        result = controller.process_frame(self.frame, now=2.0)
        self.assertEqual(result.decision.status, AccessStatus.GRANTED)
        self.assertEqual(len(self.repo.list_events(limit=5)), 1)

    def test_denied_events_are_rate_limited(self) -> None:
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=2)
        controller = AccessControllerUseCase(
            face_engine=self.engine,
            liveness_detector=self.liveness,
            person_repository=self.repo,
            access_log=self.repo,
            actuator=self.actuator,
            policy=policy,
            denied_log_cooldown_seconds=3.0,
        )
        self.engine.detections = [_make_detection()]
        self.engine.embedding = self.vec_stranger

        controller.process_frame(self.frame, now=10.0)
        controller.process_frame(self.frame, now=10.5)
        controller.process_frame(self.frame, now=11.0)
        self.assertEqual(len(self.repo.list_events(limit=10)), 1)
        self.assertEqual(len(self.actuator.denied_calls), 1)

        controller.process_frame(self.frame, now=13.5)
        self.assertEqual(len(self.repo.list_events(limit=10)), 2)

    def test_enroll_person_quality_filters_and_directory_enrollment(self) -> None:
        enroller = EnrollPersonUseCase(
            face_engine=self.engine,
            person_repository=self.repo,
            target_samples=3,
            min_face_size_px=80,
            min_sharpness=40.0,
            min_detection_score=0.80,
        )

        # 0 rostros
        self.engine.detections = []
        self.assertFalse(enroller.evaluate_frame(self.frame).accepted)

        # 2 rostros
        self.engine.detections = [_make_detection(), _make_detection()]
        self.assertFalse(enroller.evaluate_frame(self.frame).accepted)

        # Rostro pequeño
        self.engine.detections = [_make_detection(w=40, h=40)]
        self.assertFalse(enroller.evaluate_frame(self.frame).accepted)

        # Imagen borrosa
        self.engine.detections = [_make_detection(w=100, h=100)]
        self.engine.sharpness = 12.0
        self.assertFalse(enroller.evaluate_frame(self.frame).accepted)

        # Imagen válida -> enrolamiento desde carpeta temporal
        self.engine.sharpness = 95.0
        self.engine.embedding = self.vec_stranger
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx in range(3):
                img_path = Path(tmpdir) / f"sample_{idx}.png"
                cv2.imwrite(str(img_path), np.full((160, 160, 3), 120, dtype=np.uint8))

            person, report = enroller.enroll_from_directory("Bob", "Operador", tmpdir)
            self.assertEqual(person.name, "Bob")
            self.assertEqual(report["accepted_samples"], 3)
            self.assertAlmostEqual(float(np.linalg.norm(person.centroid)), 1.0, places=5)

    def test_user_management_and_flask_dashboard_api(self) -> None:
        service = UserManagementUseCase(self.repo, self.repo)
        app = create_dashboard_app(user_service=service, actuator=self.actuator, unlock_duration=3.5)
        client = app.test_client()

        resp_html = client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        self.assertIn(b"FaceGate AI", resp_html.data)

        resp_status = client.get("/api/status")
        self.assertEqual(resp_status.status_code, 200)
        self.assertEqual(resp_status.get_json()["stats"]["active_users"], 1)

        resp_users = client.get("/api/users")
        self.assertEqual(len(resp_users.get_json()["users"]), 1)

        resp_unlock = client.post("/api/unlock", json={"duration_seconds": 5.0})
        self.assertEqual(resp_unlock.status_code, 200)
        self.assertTrue(resp_unlock.get_json()["ok"])
        self.assertEqual(len(self.actuator.unlock_calls), 1)

        resp_logs = client.get("/api/logs")
        self.assertEqual(len(resp_logs.get_json()["logs"]), 1)

        # Toggle + Delete
        toggled = client.post(f"/api/users/{self.person_alice.id}/toggle")
        self.assertFalse(toggled.get_json()["user"]["is_active"])
        deleted = client.delete(f"/api/users/{self.person_alice.id}")
        self.assertTrue(deleted.get_json()["deleted"])


if __name__ == "__main__":
    unittest.main()
