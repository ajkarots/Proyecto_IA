"""Detector heurístico de prueba de vida (anti-spoofing pasivo y desafío activo)."""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Optional

import numpy as np

from facegate.domain.entities import BoundingBox, FaceDetection, FacialLandmarks, LivenessResult
from facegate.infrastructure.ai.yunet_sface_engine import compute_laplacian_sharpness


def compute_yaw_ratio(landmarks: FacialLandmarks) -> float:
    """Calcula la razón de giro horizontal (yaw) a partir de los 5 landmarks de YuNet.

    Valor cercano a 0.0 indica rostro frontal; negativo/positivo indica giro hacia izquierda/derecha.
    """
    eye_mid_x = (landmarks.right_eye[0] + landmarks.left_eye[0]) / 2.0
    dx = landmarks.left_eye[0] - landmarks.right_eye[0]
    dy = landmarks.left_eye[1] - landmarks.right_eye[1]
    inter_ocular = max(1e-6, math.hypot(dx, dy))
    return float((landmarks.nose_tip[0] - eye_mid_x) / inter_ocular)


def _crop_face(frame: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.empty((0, 0), dtype=np.uint8)
    h, w = frame.shape[:2]
    x1 = max(0, min(w, int(bbox.x)))
    y1 = max(0, min(h, int(bbox.y)))
    x2 = max(x1, min(w, int(bbox.x + bbox.width)))
    y2 = max(y1, min(h, int(bbox.y + bbox.height)))
    return frame[y1:y2, x1:x2]


class HeuristicLivenessDetector:
    """Combina nitidez Laplaciana, micromovimiento temporal y desafío activo de giro de cabeza."""

    def __init__(
        self,
        enabled: bool = True,
        active_challenge: bool = False,
        min_sharpness: float = 30.0,
        motion_window_frames: int = 12,
        min_motion_std: float = 0.003,
        warmup_frames: int = 8,
        yaw_threshold: float = 0.14,
        challenge_direction: Optional[str] = None,
    ) -> None:
        if challenge_direction not in (None, "left", "right"):
            raise ValueError("challenge_direction debe ser None, 'left' o 'right'")

        self.enabled = enabled
        self.active_challenge = active_challenge
        self.min_sharpness = max(0.0, min_sharpness)
        self.motion_window_frames = max(3, motion_window_frames)
        self.min_motion_std = max(0.0, min_motion_std)
        self.warmup_frames = max(2, warmup_frames)
        self.yaw_threshold = max(0.02, yaw_threshold)
        self._fixed_direction = challenge_direction

        self._landmark_history: deque[np.ndarray] = deque(maxlen=self.motion_window_frames)
        self._challenge_direction: str = self._pick_direction()
        self._challenge_passed: bool = False

    def _pick_direction(self) -> str:
        if self._fixed_direction is not None:
            return self._fixed_direction
        return random.choice(["left", "right"])

    def reset(self) -> None:
        self._landmark_history.clear()
        self._challenge_passed = False
        self._challenge_direction = self._pick_direction()

    @staticmethod
    def _extract_motion_signature(detection: FaceDetection) -> np.ndarray:
        """Vector normalizado de landmarks + centro de bbox para medir micro-pose y micro-movimiento."""
        bbox = detection.bbox
        scale_w = max(1.0, float(bbox.width))
        scale_h = max(1.0, float(bbox.height))
        cx, cy = bbox.center
        lm = detection.landmarks
        points = lm.as_points()

        rel_coords: list[float] = []
        for px, py in points:
            rel_coords.append((px - cx) / scale_w)
            rel_coords.append((py - cy) / scale_h)
        # Incluir posición normalizada del centro respecto al tamaño del rostro para detectar rigidez absoluta
        rel_coords.append(cx / scale_w)
        rel_coords.append(cy / scale_h)
        rel_coords.append(compute_yaw_ratio(lm))
        return np.asarray(rel_coords, dtype=np.float32)

    def evaluate(self, frame: np.ndarray, detection: FaceDetection) -> LivenessResult:
        """Evalúa si el rostro corresponde a una persona viva o a un posible ataque spoof."""
        if not self.enabled:
            return LivenessResult(passed=True, score=1.0, reason="Liveness desactivado")

        # 1. Análisis de textura / nitidez Laplaciana (detecta fotos borrosas o reflejo de pantalla)
        crop = _crop_face(frame, detection.bbox)
        sharpness = compute_laplacian_sharpness(crop)
        sharpness_score = min(1.0, sharpness / max(1.0, self.min_sharpness * 2.0))

        if sharpness < self.min_sharpness:
            return LivenessResult(
                passed=False,
                score=sharpness_score,
                reason=f"Baja nitidez facial ({sharpness:.1f} < {self.min_sharpness:.1f})",
                is_warmup=False,
            )

        # 2. Desafío activo (giro suave de cabeza) si está habilitado
        if self.active_challenge:
            if not self._challenge_passed:
                yaw = compute_yaw_ratio(detection.landmarks)
                if self._challenge_direction == "left" and yaw <= -self.yaw_threshold:
                    self._challenge_passed = True
                elif self._challenge_direction == "right" and yaw >= self.yaw_threshold:
                    self._challenge_passed = True
                else:
                    dir_label = "IZQUIERDA" if self._challenge_direction == "left" else "DERECHA"
                    return LivenessResult(
                        passed=False,
                        score=min(0.95, abs(yaw) / self.yaw_threshold),
                        reason=f"Desafío activo pendiente ({dir_label})",
                        challenge_prompt=f"Prueba de vida: gire levemente la cabeza hacia la {dir_label}",
                        is_warmup=True,
                    )

            return LivenessResult(
                passed=True,
                score=max(0.85, sharpness_score),
                reason="Prueba de vida activa superada",
                is_warmup=False,
            )

        # 3. Modo pasivo: varianza de micromovimiento de landmarks en ventana deslizante
        sig = self._extract_motion_signature(detection)
        self._landmark_history.append(sig)

        if len(self._landmark_history) < self.warmup_frames:
            return LivenessResult(
                passed=True,
                score=max(0.6, sharpness_score),
                reason="Nitidez válida (calibrando micromovimiento)",
                is_warmup=False,
            )

        stacked = np.stack(list(self._landmark_history), axis=0)
        motion_std = float(np.mean(np.std(stacked, axis=0)))

        if motion_std < self.min_motion_std:
            return LivenessResult(
                passed=False,
                score=min(0.4, motion_std / max(1e-6, self.min_motion_std)),
                reason="Sin micromovimiento natural (posible fotografía estática)",
                is_warmup=False,
            )

        combined_score = min(1.0, 0.5 * sharpness_score + 0.5 * min(1.0, motion_std / (self.min_motion_std * 4.0)))
        return LivenessResult(
            passed=True,
            score=combined_score,
            reason="Liveness pasivo verificado",
            is_warmup=False,
        )
