"""Pruebas de integración reales cargando modelos ONNX YuNet y SFace de OpenCV Zoo."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2
import numpy as np

from facegate.config import load_config
from facegate.domain.entities import BoundingBox, FaceDetection, FacialLandmarks
from facegate.infrastructure.ai.yunet_sface_engine import YuNetSFaceEngine, cosine_similarity


class TestYuNetSFaceIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        project_root = Path(__file__).resolve().parent.parent
        config = load_config(project_root / "config.yaml")
        cls.yunet_path = project_root / config.ai.yunet_path
        cls.sface_path = project_root / config.ai.sface_path

        if not cls.yunet_path.exists() or not cls.sface_path.exists():
            raise unittest.SkipTest(
                "Modelos ONNX no encontrados; ejecute 'python main.py download-models' primero."
            )

        cls.engine = YuNetSFaceEngine(
            yunet_model_path=cls.yunet_path,
            sface_model_path=cls.sface_path,
            score_threshold=0.75,
        )

    def test_detect_faces_on_synthetic_image_runs_cleanly_with_dynamic_resize(self) -> None:
        img_a = np.zeros((240, 320, 3), dtype=np.uint8)
        img_b = np.full((480, 640, 3), 180, dtype=np.uint8)
        cv2.circle(img_b, (320, 240), 80, (210, 190, 175), -1)

        faces_a = self.engine.detect_faces(img_a)
        faces_b = self.engine.detect_faces(img_b)

        self.assertIsInstance(faces_a, list)
        self.assertIsInstance(faces_b, list)

    def test_sface_embedding_extraction_and_self_match_equals_one(self) -> None:
        # Imagen sintética con un rostro estilizado y landmarks conocidos para probar alignCrop + feature
        frame = np.full((320, 320, 3), 40, dtype=np.uint8)
        cv2.ellipse(frame, (160, 160), (70, 90), 0, 0, 360, (190, 175, 160), -1)
        cv2.circle(frame, (132, 138), 10, (45, 45, 45), -1)
        cv2.circle(frame, (188, 138), 10, (45, 45, 45), -1)
        cv2.line(frame, (160, 145), (160, 178), (120, 100, 95), 4)
        cv2.ellipse(frame, (160, 204), (24, 10), 0, 0, 180, (90, 70, 75), 3)

        raw_face = np.array(
            [90, 70, 140, 180, 132, 138, 188, 138, 160, 172, 136, 204, 184, 204, 0.99],
            dtype=np.float32,
        )
        detection = FaceDetection(
            bbox=BoundingBox(90, 70, 140, 180),
            score=0.99,
            landmarks=FacialLandmarks(
                right_eye=(132.0, 138.0),
                left_eye=(188.0, 138.0),
                nose_tip=(160.0, 172.0),
                right_mouth=(136.0, 204.0),
                left_mouth=(184.0, 204.0),
            ),
            raw_face=raw_face,
        )

        emb1 = self.engine.extract_embedding(frame, detection)
        emb2 = self.engine.extract_embedding(frame, detection)

        self.assertEqual(emb1.shape, (128,))
        self.assertEqual(emb1.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(emb1)), 1.0, places=4)
        self.assertAlmostEqual(cosine_similarity(emb1, emb2), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
