"""Adaptadores de visión por computadora e IA (OpenCV YuNet + SFace + Liveness)."""

from facegate.infrastructure.ai.liveness_detector import (
    HeuristicLivenessDetector,
    compute_yaw_ratio,
)
from facegate.infrastructure.ai.model_downloader import (
    SFACE_MODEL_NAME,
    YUNET_MODEL_NAME,
    ensure_models,
    get_model_status,
)
from facegate.infrastructure.ai.yunet_sface_engine import (
    YuNetSFaceEngine,
    compute_laplacian_sharpness,
    cosine_similarity,
    l2_distance,
    l2_normalize,
)

__all__ = [
    "HeuristicLivenessDetector",
    "SFACE_MODEL_NAME",
    "YUNET_MODEL_NAME",
    "YuNetSFaceEngine",
    "compute_laplacian_sharpness",
    "compute_yaw_ratio",
    "cosine_similarity",
    "ensure_models",
    "get_model_status",
    "l2_distance",
    "l2_normalize",
]
