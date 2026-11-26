"""Pruebas de similitud biométrica, nitidez Laplaciana, yaw y HeuristicLivenessDetector."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from facegate.domain.entities import BoundingBox, FaceDetection, FacialLandmarks
from facegate.infrastructure.ai.liveness_detector import (
    HeuristicLivenessDetector,
    compute_yaw_ratio,
)
from facegate.infrastructure.ai.yunet_sface_engine import (
    compute_laplacian_sharpness,
    cosine_similarity,
    l2_distance,
    l2_normalize,
)


def _sharp_frame(width: int = 240, height: int = 240) -> np.ndarray:
    """Crea una textura de tablero de ajedrez nítida con alta varianza Laplaciana."""
    yy, xx = np.indices((height, width))
    board = (((xx // 4) + (yy // 4)) % 2 * 255).astype(np.uint8)
    return np.stack([board, board, board], axis=-1)


def _blurry_frame(width: int = 240, height: int = 240) -> np.ndarray:
    return np.full((height, width, 3), 128, dtype=np.uint8)


def _face_with_yaw(nose_offset_x: float = 0.0, jitter: float = 0.0) -> FaceDetection:
    bbox = BoundingBox(40 + int(jitter * 2), 40, 120, 120)
    lm = FacialLandmarks(
        right_eye=(80.0 + jitter, 85.0),
        left_eye=(120.0 + jitter, 85.0),
        nose_tip=(100.0 + nose_offset_x + jitter, 105.0 + jitter * 0.5),
        right_mouth=(85.0 + jitter, 130.0),
        left_mouth=(115.0 + jitter, 130.0),
    )
    return FaceDetection(bbox=bbox, score=0.98, landmarks=lm)


class TestLivenessAndSimilarity(unittest.TestCase):
    def test_similarity_and_distance_math(self) -> None:
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        c = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

        self.assertAlmostEqual(cosine_similarity(a, a), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, c), -1.0, places=5)
        self.assertAlmostEqual(l2_distance(a, a), 0.0, places=5)
        self.assertAlmostEqual(l2_distance(a, b), np.sqrt(2.0), places=5)
        self.assertAlmostEqual(float(np.linalg.norm(l2_normalize(np.array([3.0, 4.0])))), 1.0, places=5)

    def test_laplacian_sharpness_distinguishes_blur_from_texture(self) -> None:
        sharp = compute_laplacian_sharpness(_sharp_frame())
        blurry = compute_laplacian_sharpness(_blurry_frame())
        self.assertGreater(sharp, 1000.0)
        self.assertLess(blurry, 1.0)

    def test_compute_yaw_ratio(self) -> None:
        frontal = _face_with_yaw(0.0).landmarks
        left = _face_with_yaw(-10.0).landmarks
        right = _face_with_yaw(10.0).landmarks

        self.assertAlmostEqual(compute_yaw_ratio(frontal), 0.0, places=5)
        self.assertAlmostEqual(compute_yaw_ratio(left), -0.25, places=5)
        self.assertAlmostEqual(compute_yaw_ratio(right), 0.25, places=5)

    def test_passive_liveness_rejects_blur_and_static_photo_but_accepts_micro_motion(self) -> None:
        detector = HeuristicLivenessDetector(
            enabled=True,
            active_challenge=False,
            min_sharpness=30.0,
            motion_window_frames=8,
            min_motion_std=0.005,
            warmup_frames=6,
        )
        sharp = _sharp_frame()
        blurry = _blurry_frame()

        # 1. Rechazo inmediato por baja nitidez
        res_blur = detector.evaluate(blurry, _face_with_yaw(0.0))
        self.assertFalse(res_blur.passed)
        self.assertFalse(res_blur.is_warmup)

        # 2. Foto completamente estática durante warmup -> detectada como spoof
        static_face = _face_with_yaw(0.0, jitter=0.0)
        last_res = None
        for _ in range(7):
            last_res = detector.evaluate(sharp, static_face)
        self.assertIsNotNone(last_res)
        self.assertFalse(last_res.passed)
        self.assertIn("micromovimiento", last_res.reason.lower())

        # 3. Reset + rostro con micromovimiento natural -> aprobado
        detector.reset()
        for step in range(8):
            jitter = (step % 4) * 1.5 - 2.0
            res_live = detector.evaluate(sharp, _face_with_yaw(nose_offset_x=jitter * 0.6, jitter=jitter))
        self.assertTrue(res_live.passed)

    def test_active_challenge_requires_head_turn_and_persists_until_reset(self) -> None:
        detector = HeuristicLivenessDetector(
            enabled=True,
            active_challenge=True,
            min_sharpness=30.0,
            yaw_threshold=0.14,
            challenge_direction="right",
        )
        sharp = _sharp_frame()

        # Rostro frontal -> espera desafío activo (warmup=True)
        r_wait = detector.evaluate(sharp, _face_with_yaw(0.0))
        self.assertFalse(r_wait.passed)
        self.assertTrue(r_wait.is_warmup)
        self.assertIn("DERECHA", r_wait.challenge_prompt or "")

        # Gira cabeza a la derecha (yaw = +0.25 >= 0.14) -> aprueba
        r_pass = detector.evaluate(sharp, _face_with_yaw(10.0))
        self.assertTrue(r_pass.passed)

        # Vuelve al centro -> mantiene aprobado hasta reset()
        r_stay = detector.evaluate(sharp, _face_with_yaw(0.0))
        self.assertTrue(r_stay.passed)

        detector.reset()
        r_after_reset = detector.evaluate(sharp, _face_with_yaw(0.0))
        self.assertFalse(r_after_reset.passed)
        self.assertTrue(r_after_reset.is_warmup)


if __name__ == "__main__":
    unittest.main()
