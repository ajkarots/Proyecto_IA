"""Renderizador de HUD biométrico sobre OpenCV para control de acceso y enrolamiento."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from facegate.application.access_controller import FrameProcessingResult
from facegate.application.enroll_person import SampleEvaluation
from facegate.domain.entities import AccessStatus, BoundingBox, FaceDetection

STATUS_COLORS_BGR: dict[AccessStatus, tuple[int, int, int]] = {
    AccessStatus.GRANTED: (80, 210, 60),
    AccessStatus.COOLDOWN: (110, 200, 90),
    AccessStatus.VERIFYING: (0, 195, 255),
    AccessStatus.DENIED: (60, 60, 235),
    AccessStatus.SPOOF_SUSPECTED: (0, 110, 255),
    AccessStatus.NO_FACE: (170, 170, 170),
}


def _draw_corner_box(
    frame: np.ndarray,
    bbox: BoundingBox,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = bbox.as_xyxy()
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    corner_len = max(12, min(bbox.width, bbox.height) // 5)

    # Esquinas reforzadas tipo escáner biométrico
    corners = [
        ((x1, y1), (x1 + corner_len, y1), (x1, y1 + corner_len)),
        ((x2, y1), (x2 - corner_len, y1), (x2, y1 + corner_len)),
        ((x1, y2), (x1 + corner_len, y2), (x1, y2 - corner_len)),
        ((x2, y2), (x2 - corner_len, y2), (x2, y2 - corner_len)),
    ]
    for origin, p1, p2 in corners:
        cv2.line(frame, origin, p1, color, thickness + 1, cv2.LINE_AA)
        cv2.line(frame, origin, p2, color, thickness + 1, cv2.LINE_AA)


def _draw_alpha_rect(
    frame: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.65,
) -> None:
    h, w = frame.shape[:2]
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(w, pt2[0]), min(h, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    overlay = frame[y1:y2, x1:x2].copy()
    cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), color, -1)
    cv2.addWeighted(overlay, alpha, frame[y1:y2, x1:x2], 1.0 - alpha, 0, frame[y1:y2, x1:x2])


class HUDRenderer:
    """Dibuja la interfaz biométrica limpia en tiempo real sobre frames OpenCV."""

    def __init__(self, show_landmarks: bool = True, show_fps: bool = True) -> None:
        self.show_landmarks = show_landmarks
        self.show_fps = show_fps

    def render_access_hud(
        self,
        frame: np.ndarray,
        result: FrameProcessingResult,
        fps: float = 0.0,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        decision = result.decision
        door = result.door_state
        color = STATUS_COLORS_BGR.get(decision.status, (180, 180, 180))

        # 1. Banner superior de estado de puerta + FPS
        banner_color = (40, 130, 40) if door.is_unlocked else (35, 35, 42)
        _draw_alpha_rect(canvas, (0, 0), (w, 44), banner_color, alpha=0.82)

        if door.is_unlocked:
            door_text = f"PUERTA ABIERTA ({door.remaining_seconds:.1f}s)"
            door_text_color = (140, 255, 140)
        else:
            door_text = "PUERTA CERRADA"
            door_text_color = (220, 220, 230)

        cv2.putText(
            canvas,
            f"FaceGate AI  |  {door_text}",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            door_text_color,
            2,
            cv2.LINE_AA,
        )

        if self.show_fps:
            fps_label = f"{fps:.1f} FPS"
            cv2.putText(
                canvas,
                fps_label,
                (w - 110, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (200, 220, 240),
                1,
                cv2.LINE_AA,
            )

        # 2. Rostros secundarios en gris tenue
        for face in result.all_faces:
            if result.primary_face is not None and face is result.primary_face:
                continue
            x1, y1, x2, y2 = face.bbox.as_xyxy()
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 110, 110), 1, cv2.LINE_AA)

        # 3. Rostro principal con caja biométrica, landmarks, etiqueta, liveness y progreso
        if result.primary_face is not None:
            face = result.primary_face
            _draw_corner_box(canvas, face.bbox, color, thickness=2)

            if self.show_landmarks:
                for lx, ly in face.landmarks.as_points():
                    cv2.circle(canvas, (int(round(lx)), int(round(ly))), 3, color, -1, cv2.LINE_AA)

            # Etiqueta superior del rostro: nombre + similitud coseno %
            sim_pct = decision.confidence * 100.0
            if decision.person is not None:
                title = f"{decision.person.name} ({sim_pct:.1f}%)"
            else:
                title = f"Desconocido ({sim_pct:.1f}%)"

            label_y = max(62, face.bbox.y - 12)
            _draw_alpha_rect(
                canvas,
                (face.bbox.x, label_y - 22),
                (min(w - 8, face.bbox.x + max(face.bbox.width, 230)), label_y + 6),
                (25, 25, 30),
                alpha=0.75,
            )
            cv2.putText(
                canvas,
                title,
                (face.bbox.x + 6, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

            # Badge de Liveness
            if decision.liveness is not None:
                if decision.liveness.passed:
                    badge_txt = f"LIVENESS OK ({decision.liveness.score * 100:.0f}%)"
                    badge_color = (80, 220, 80)
                elif decision.liveness.is_warmup:
                    badge_txt = "DESAFIO LIVENESS"
                    badge_color = (0, 200, 255)
                else:
                    badge_txt = "ALERTA SPOOF"
                    badge_color = (40, 80, 255)

                badge_y = min(h - 62, face.bbox.y + face.bbox.height + 20)
                _draw_alpha_rect(
                    canvas,
                    (face.bbox.x, badge_y - 16),
                    (min(w - 8, face.bbox.x + 190), badge_y + 6),
                    (20, 20, 25),
                    alpha=0.75,
                )
                cv2.putText(
                    canvas,
                    badge_txt,
                    (face.bbox.x + 6, badge_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    badge_color,
                    1,
                    cv2.LINE_AA,
                )

            # Barra de progreso multi-frame
            if decision.confirmation_progress > 0.0:
                bar_x1 = face.bbox.x
                bar_x2 = min(w - 10, face.bbox.x + max(face.bbox.width, 140))
                bar_y1 = min(h - 46, face.bbox.y + face.bbox.height + 28)
                bar_y2 = bar_y1 + 8
                cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (60, 60, 65), -1)
                fill_w = int((bar_x2 - bar_x1) * max(0.0, min(1.0, decision.confirmation_progress)))
                cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), color, -1)

        # 4. Panel inferior de estado + controles de teclado
        _draw_alpha_rect(canvas, (0, h - 54), (w, h), (22, 24, 30), alpha=0.82)
        cv2.putText(
            canvas,
            f"[{decision.status.value}] {decision.message}",
            (14, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "[Q] Salir  |  [E] Registrar usuario  |  [M] Abrir  |  [R] Resetear",
            (14, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (190, 195, 205),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def render_enrollment_hud(
        self,
        frame: np.ndarray,
        evaluation: Optional[SampleEvaluation],
        collected: int,
        target: int,
        person_name: str,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        _draw_alpha_rect(canvas, (0, 0), (w, 46), (25, 32, 46), alpha=0.85)
        cv2.putText(
            canvas,
            f"Enrolamiento: {person_name}  ({collected}/{target} muestras)",
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 240, 250),
            2,
            cv2.LINE_AA,
        )

        # Barra superior de avance
        progress = min(1.0, collected / float(max(1, target)))
        cv2.rectangle(canvas, (0, 44), (w, 48), (50, 55, 65), -1)
        cv2.rectangle(canvas, (0, 44), (int(w * progress), 48), (80, 220, 100), -1)

        msg = "Alinee su rostro frente a la camara"
        color = (0, 195, 255)
        if evaluation is not None:
            msg = evaluation.reason
            color = (80, 220, 90) if evaluation.accepted else (60, 110, 245)
            if evaluation.detection is not None:
                _draw_corner_box(canvas, evaluation.detection.bbox, color, thickness=2)
                if self.show_landmarks:
                    for lx, ly in evaluation.detection.landmarks.as_points():
                        cv2.circle(canvas, (int(round(lx)), int(round(ly))), 3, color, -1, cv2.LINE_AA)

        _draw_alpha_rect(canvas, (0, h - 50), (w, h), (22, 24, 30), alpha=0.82)
        cv2.putText(
            canvas,
            msg,
            (14, h - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Mueva suavemente el rostro entre capturas  |  [Q] Cancelar",
            (14, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (190, 195, 205),
            1,
            cv2.LINE_AA,
        )
        return canvas
