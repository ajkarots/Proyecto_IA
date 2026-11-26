"""Motor biométrico basado en OpenCV Zoo: YuNet (detección) + SFace (embeddings 128-D)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from facegate.domain.entities import BoundingBox, FaceDetection, FacialLandmarks


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Normaliza un vector en norma L2 retornando float32 1-D."""
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return (vec / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula la similitud coseno entre dos embeddings en el rango [-1.0, 1.0]."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"Dimensiones incompatibles para similitud coseno: {va.shape} vs {vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = float(np.dot(va, vb) / (na * nb))
    return max(-1.0, min(1.0, sim))


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula la distancia euclidiana (L2) entre dos embeddings."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape:
        raise ValueError(f"Dimensiones incompatibles para distancia L2: {va.shape} vs {vb.shape}")
    return float(np.linalg.norm(va - vb))


def compute_laplacian_sharpness(image_crop: np.ndarray) -> float:
    """Estima nitidez mediante varianza del operador Laplaciano."""
    if image_crop is None or image_crop.size == 0:
        return 0.0
    if image_crop.ndim == 3:
        gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_crop
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _safe_crop(frame: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w, int(bbox.x)))
    y1 = max(0, min(h, int(bbox.y)))
    x2 = max(x1, min(w, int(bbox.x + bbox.width)))
    y2 = max(y1, min(h, int(bbox.y + bbox.height)))
    return frame[y1:y2, x1:x2]


class YuNetSFaceEngine:
    """Implementación real de FaceEnginePort usando cv2.FaceDetectorYN y cv2.FaceRecognizerSF."""

    def __init__(
        self,
        yunet_model_path: str | Path,
        sface_model_path: str | Path,
        score_threshold: float = 0.80,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
    ) -> None:
        self.yunet_model_path = Path(yunet_model_path)
        self.sface_model_path = Path(sface_model_path)

        if not self.yunet_model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo YuNet en '{self.yunet_model_path}'. "
                "Ejecute: python main.py download-models"
            )
        if not self.sface_model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo SFace en '{self.sface_model_path}'. "
                "Ejecute: python main.py download-models"
            )

        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError(
                "Su instalación de OpenCV no incluye FaceDetectorYN / FaceRecognizerSF. "
                "Actualice opencv-python>=4.9.0."
            )

        self._current_input_size: tuple[int, int] = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.yunet_model_path),
            "",
            self._current_input_size,
            float(score_threshold),
            float(nms_threshold),
            int(top_k),
        )
        self._recognizer = cv2.FaceRecognizerSF.create(
            str(self.sface_model_path),
            "",
        )

    def _ensure_input_size(self, width: int, height: int) -> None:
        size = (int(width), int(height))
        if size != self._current_input_size:
            self._detector.setInputSize(size)
            self._current_input_size = size

    def detect_faces(self, frame: np.ndarray) -> list[FaceDetection]:
        """Detecta rostros con YuNet y extrae bbox, confianza y 5 landmarks faciales."""
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        self._ensure_input_size(width, height)

        _, raw_faces = self._detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections: list[FaceDetection] = []
        for row in raw_faces:
            raw_row = np.asarray(row, dtype=np.float32).reshape(-1)
            if raw_row.size < 15:
                continue

            bbox = BoundingBox(
                x=int(round(float(raw_row[0]))),
                y=int(round(float(raw_row[1]))),
                width=max(0, int(round(float(raw_row[2])))),
                height=max(0, int(round(float(raw_row[3])))),
            )
            landmarks = FacialLandmarks(
                right_eye=(float(raw_row[4]), float(raw_row[5])),
                left_eye=(float(raw_row[6]), float(raw_row[7])),
                nose_tip=(float(raw_row[8]), float(raw_row[9])),
                right_mouth=(float(raw_row[10]), float(raw_row[11])),
                left_mouth=(float(raw_row[12]), float(raw_row[13])),
            )
            score = float(raw_row[14])
            detections.append(
                FaceDetection(
                    bbox=bbox,
                    score=score,
                    landmarks=landmarks,
                    raw_face=raw_row,
                )
            )

        detections.sort(key=lambda d: d.bbox.area, reverse=True)
        return detections

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetection) -> np.ndarray:
        """Alinea el rostro usando los 5 landmarks y extrae un vector 128-D normalizado L2."""
        raw_face: Optional[np.ndarray] = detection.raw_face
        if raw_face is None:
            lm = detection.landmarks
            raw_face = np.array(
                [
                    detection.bbox.x,
                    detection.bbox.y,
                    detection.bbox.width,
                    detection.bbox.height,
                    lm.right_eye[0],
                    lm.right_eye[1],
                    lm.left_eye[0],
                    lm.left_eye[1],
                    lm.nose_tip[0],
                    lm.nose_tip[1],
                    lm.right_mouth[0],
                    lm.right_mouth[1],
                    lm.left_mouth[0],
                    lm.left_mouth[1],
                    detection.score,
                ],
                dtype=np.float32,
            )

        aligned = self._recognizer.alignCrop(frame, raw_face.astype(np.float32))
        feature = self._recognizer.feature(aligned)
        return l2_normalize(feature)

    def compute_similarity(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        return cosine_similarity(embedding_a, embedding_b)

    def compute_sharpness(self, frame: np.ndarray, bbox: BoundingBox) -> float:
        crop = _safe_crop(frame, bbox)
        return compute_laplacian_sharpness(crop)
