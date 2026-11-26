"""Caso de uso: enrolamiento biométrico con validación de calidad."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from facegate.domain.entities import AuthorizedPerson, FaceDetection
from facegate.domain.ports import FaceEnginePort, PersonRepositoryPort

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SampleEvaluation:
    accepted: bool
    reason: str
    detection: Optional[FaceDetection] = None
    embedding: Optional[np.ndarray] = None
    sharpness: float = 0.0


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return (vec / norm).astype(np.float32)


def _read_image_unicode(image_path: Path) -> Optional[np.ndarray]:
    """Lee imágenes desde disco tolerando rutas Unicode en Windows."""
    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


class EnrollPersonUseCase:
    """Valida muestras faciales, calcula centroide L2 y persiste el enrolamiento."""

    def __init__(
        self,
        face_engine: FaceEnginePort,
        person_repository: PersonRepositoryPort,
        target_samples: int = 8,
        min_face_size_px: int = 80,
        min_sharpness: float = 40.0,
        min_detection_score: float = 0.75,
    ) -> None:
        self.face_engine = face_engine
        self.person_repository = person_repository
        self.target_samples = max(1, target_samples)
        self.min_face_size_px = max(20, min_face_size_px)
        self.min_sharpness = max(0.0, min_sharpness)
        self.min_detection_score = min_detection_score

    def evaluate_frame(self, frame: np.ndarray) -> SampleEvaluation:
        """Evalúa si un frame cumple calidad biométrica para enrolamiento."""
        if frame is None or frame.size == 0:
            return SampleEvaluation(accepted=False, reason="Frame vacío o inválido")

        detections = self.face_engine.detect_faces(frame)
        if len(detections) == 0:
            return SampleEvaluation(accepted=False, reason="No se detectó ningún rostro")
        if len(detections) > 1:
            return SampleEvaluation(
                accepted=False,
                reason=f"Se detectaron {len(detections)} rostros; debe haber exactamente 1",
            )

        detection = detections[0]
        if detection.score < self.min_detection_score:
            return SampleEvaluation(
                accepted=False,
                reason=f"Confianza de detección baja ({detection.score:.2f} < {self.min_detection_score:.2f})",
                detection=detection,
            )

        bbox = detection.bbox
        if bbox.width < self.min_face_size_px or bbox.height < self.min_face_size_px:
            return SampleEvaluation(
                accepted=False,
                reason=(
                    f"Rostro demasiado pequeño ({bbox.width}x{bbox.height}px; "
                    f"mínimo {self.min_face_size_px}px)"
                ),
                detection=detection,
            )

        sharpness = float(self.face_engine.compute_sharpness(frame, bbox))
        if sharpness < self.min_sharpness:
            return SampleEvaluation(
                accepted=False,
                reason=f"Imagen borrosa (nitidez {sharpness:.1f} < {self.min_sharpness:.1f})",
                detection=detection,
                sharpness=sharpness,
            )

        embedding = _l2_normalize(self.face_engine.extract_embedding(frame, detection))
        return SampleEvaluation(
            accepted=True,
            reason="Muestra biométrica válida",
            detection=detection,
            embedding=embedding,
            sharpness=sharpness,
        )

    @staticmethod
    def compute_centroid(embeddings: list[np.ndarray]) -> np.ndarray:
        """Calcula el vector centroide normalizado L2 a partir de múltiples muestras."""
        if not embeddings:
            raise ValueError("Se requiere al menos un embedding para calcular el centroide.")
        stacked = np.stack([_l2_normalize(e) for e in embeddings], axis=0)
        mean_vec = np.mean(stacked, axis=0)
        return _l2_normalize(mean_vec)

    def finalize_enrollment(
        self,
        name: str,
        role: str,
        embeddings: list[np.ndarray],
    ) -> AuthorizedPerson:
        """Guarda a la persona junto con su centroide y muestras individuales."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("El nombre de la persona no puede estar vacío.")
        if not embeddings:
            raise ValueError("No hay muestras biométricas válidas para enrolar.")

        normalized_samples = [_l2_normalize(e) for e in embeddings]
        centroid = self.compute_centroid(normalized_samples)
        clean_role = role.strip() or "Usuario"
        return self.person_repository.create_person(
            name=clean_name,
            role=clean_role,
            centroid=centroid,
            sample_embeddings=normalized_samples,
        )

    def enroll_from_directory(
        self,
        name: str,
        role: str,
        folder_path: str | Path,
    ) -> tuple[AuthorizedPerson, dict[str, Any]]:
        """Enrola a una persona a partir de una carpeta de fotografías existentes."""
        folder = Path(folder_path)
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"La carpeta no existe o no es un directorio: {folder}")

        image_files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not image_files:
            raise ValueError(f"No se encontraron imágenes soportadas en: {folder}")

        accepted_embeddings: list[np.ndarray] = []
        rejected_details: list[dict[str, str]] = []

        for img_path in image_files:
            frame = _read_image_unicode(img_path)
            if frame is None:
                rejected_details.append({"file": img_path.name, "reason": "No se pudo decodificar la imagen"})
                continue

            evaluation = self.evaluate_frame(frame)
            if evaluation.accepted and evaluation.embedding is not None:
                accepted_embeddings.append(evaluation.embedding)
            else:
                rejected_details.append({"file": img_path.name, "reason": evaluation.reason})

        if not accepted_embeddings:
            reasons = "; ".join(f"{r['file']}: {r['reason']}" for r in rejected_details[:5])
            raise ValueError(
                f"Ninguna imagen superó el filtro de calidad biométrica. Detalles: {reasons}"
            )

        person = self.finalize_enrollment(name=name, role=role, embeddings=accepted_embeddings)
        report = {
            "total_images": len(image_files),
            "accepted_samples": len(accepted_embeddings),
            "rejected_images": len(rejected_details),
            "rejected_details": rejected_details,
        }
        return person, report
