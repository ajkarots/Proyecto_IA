"""Configuración tipada para FaceGate AI."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass
class CameraConfig:
    index: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    use_dshow_windows: bool = True
    flip_horizontal: bool = True


@dataclass
class AIConfig:
    models_dir: str = "models"
    yunet_model: str = "face_detection_yunet_2023mar.onnx"
    sface_model: str = "face_recognition_sface_2021dec.onnx"
    detection_score_threshold: float = 0.80
    nms_threshold: float = 0.30
    top_k: int = 5000
    min_face_size_px: int = 80
    min_sharpness_laplacian: float = 40.0

    @property
    def yunet_path(self) -> Path:
        return Path(self.models_dir) / self.yunet_model

    @property
    def sface_path(self) -> Path:
        return Path(self.models_dir) / self.sface_model


@dataclass
class LivenessConfig:
    enabled: bool = True
    active_challenge: bool = False
    min_sharpness: float = 30.0
    motion_window_frames: int = 12
    min_motion_std: float = 0.003
    warmup_frames: int = 8
    yaw_threshold: float = 0.14


@dataclass
class PolicyConfig:
    similarity_threshold: float = 0.42
    required_consecutive_frames: int = 5
    max_missed_frames: int = 3
    unlock_duration_seconds: float = 4.0
    cooldown_seconds: float = 6.0
    denied_log_cooldown_seconds: float = 3.0


@dataclass
class ActuatorConfig:
    type: str = "simulated"
    beep_on_events: bool = False
    serial_port: str = "COM3"
    serial_baudrate: int = 115200
    serial_timeout: float = 2.0
    webhook_url: str = ""
    webhook_token: str = ""
    webhook_timeout: float = 5.0
    composite_targets: list[str] = field(default_factory=lambda: ["simulated"])


@dataclass
class StorageConfig:
    db_path: str = "data/facegate.db"
    snapshots_dir: str = "data/snapshots"
    save_snapshots: bool = False


@dataclass
class UIConfig:
    window_name: str = "FaceGate AI - Control de Acceso Biometrico"
    show_landmarks: bool = True
    show_fps: bool = True
    enroll_target_samples: int = 8


@dataclass
class DashboardConfig:
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    liveness: LivenessConfig = field(default_factory=LivenessConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)


def _build_section(cls: type[T], raw_data: Any) -> T:
    if not isinstance(raw_data, dict):
        return cls()
    valid_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in raw_data.items() if k in valid_names}
    return cls(**filtered)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Carga la configuración desde YAML y aplica valores por defecto seguros."""
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"El archivo de configuración {config_path} debe contener un mapeo YAML.")

    return AppConfig(
        camera=_build_section(CameraConfig, raw.get("camera")),
        ai=_build_section(AIConfig, raw.get("ai")),
        liveness=_build_section(LivenessConfig, raw.get("liveness")),
        policy=_build_section(PolicyConfig, raw.get("policy")),
        actuator=_build_section(ActuatorConfig, raw.get("actuator")),
        storage=_build_section(StorageConfig, raw.get("storage")),
        ui=_build_section(UIConfig, raw.get("ui")),
        dashboard=_build_section(DashboardConfig, raw.get("dashboard")),
    )
