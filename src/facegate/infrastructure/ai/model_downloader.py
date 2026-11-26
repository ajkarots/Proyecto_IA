"""Descargador oficial de modelos ONNX desde OpenCV Zoo con validación atómica."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_NAME = "face_recognition_sface_2021dec.onnx"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    min_size_bytes: int


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yunet",
        filename=YUNET_MODEL_NAME,
        url=YUNET_URL,
        min_size_bytes=100_000,  # ~233 KB real
    ),
    ModelSpec(
        key="sface",
        filename=SFACE_MODEL_NAME,
        url=SFACE_URL,
        min_size_bytes=20_000_000,  # ~38.7 MB real
    ),
)

ProgressCallback = Callable[[str, int, Optional[int]], None]


def download_file_atomic(
    url: str,
    target_path: Path,
    min_size_bytes: int,
    timeout: int = 120,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Descarga un archivo por streaming a un temporal, valida su tamaño y lo renombra atómicamente."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")

    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            total_header = resp.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else None
            downloaded = 0

            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65_536):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        progress_callback(target_path.name, downloaded, total_bytes)

        actual_size = tmp_path.stat().st_size
        if actual_size < min_size_bytes:
            raise RuntimeError(
                f"El archivo descargado {target_path.name} es demasiado pequeño "
                f"({actual_size} bytes < mínimo esperado {min_size_bytes} bytes)."
            )

        os.replace(str(tmp_path), str(target_path))
        return target_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def ensure_models(
    models_dir: str | Path = "models",
    force: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> dict[str, Path]:
    """Asegura que los modelos oficiales YuNet y SFace existan y sean válidos."""
    base_dir = Path(models_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Path] = {}

    for spec in MODEL_SPECS:
        target = base_dir / spec.filename
        needs_download = force or (not target.exists()) or (target.stat().st_size < spec.min_size_bytes)
        if needs_download:
            download_file_atomic(
                url=spec.url,
                target_path=target,
                min_size_bytes=spec.min_size_bytes,
                progress_callback=progress_callback,
            )
        results[spec.key] = target

    return results


def get_model_status(models_dir: str | Path = "models") -> dict[str, dict[str, Any]]:
    """Inspecciona la existencia y tamaño de los modelos ONNX esperados."""
    base_dir = Path(models_dir)
    status: dict[str, dict[str, Any]] = {}
    for spec in MODEL_SPECS:
        target = base_dir / spec.filename
        exists = target.exists()
        size = target.stat().st_size if exists else 0
        valid = exists and size >= spec.min_size_bytes
        status[spec.key] = {
            "filename": spec.filename,
            "path": str(target),
            "exists": exists,
            "size_bytes": size,
            "valid": valid,
            "url": spec.url,
        }
    return status
