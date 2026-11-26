"""Fábrica de actuadores y patrón Composite para accionar múltiples salidas en paralelo."""

from __future__ import annotations

import logging
from typing import Any, Optional

from facegate.config import ActuatorConfig
from facegate.domain.entities import DoorState
from facegate.domain.ports import ActuatorPort
from facegate.infrastructure.actuators.serial_actuator import SerialDoorActuator
from facegate.infrastructure.actuators.simulated_door import SimulatedDoorActuator
from facegate.infrastructure.actuators.webhook_actuator import WebhookDoorActuator

logger = logging.getLogger(__name__)


class CompositeDoorActuator:
    """Agrupa múltiples actuadores de forma tolerante a fallos (fail-safe)."""

    def __init__(self, actuators: list[ActuatorPort]) -> None:
        if not actuators:
            raise ValueError("CompositeDoorActuator requiere al menos un actuador.")
        self.actuators = actuators

    def unlock(
        self,
        duration_seconds: float,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        any_ok = False
        for actuator in self.actuators:
            try:
                if actuator.unlock(duration_seconds=duration_seconds, reason=reason, metadata=metadata):
                    any_ok = True
            except Exception as exc:
                logger.error("Error fail-safe en actuador compuesto (unlock): %s", exc)
        return any_ok

    def lock(self, reason: str = "") -> bool:
        any_ok = False
        for actuator in self.actuators:
            try:
                if actuator.lock(reason=reason):
                    any_ok = True
            except Exception as exc:
                logger.error("Error fail-safe en actuador compuesto (lock): %s", exc)
        return any_ok

    def notify_denied(
        self,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        for actuator in self.actuators:
            try:
                actuator.notify_denied(reason=reason, metadata=metadata)
            except Exception as exc:
                logger.error("Error fail-safe en actuador compuesto (notify_denied): %s", exc)

    def tick(self, now: Optional[float] = None) -> DoorState:
        states: list[DoorState] = []
        for actuator in self.actuators:
            try:
                states.append(actuator.tick(now=now))
            except Exception as exc:
                logger.error("Error fail-safe en actuador compuesto (tick): %s", exc)
        unlocked = [s for s in states if s.is_unlocked]
        if unlocked:
            return max(unlocked, key=lambda s: s.remaining_seconds)
        return states[0] if states else DoorState(is_unlocked=False)

    def get_state(self, now: Optional[float] = None) -> DoorState:
        return self.tick(now=now)

    def close(self) -> None:
        for actuator in self.actuators:
            try:
                actuator.close()
            except Exception as exc:
                logger.error("Error al cerrar actuador compuesto: %s", exc)


def _build_single_actuator(kind: str, config: ActuatorConfig) -> ActuatorPort:
    normalized = kind.strip().lower()
    if normalized == "simulated":
        return SimulatedDoorActuator(beep_on_events=config.beep_on_events)
    if normalized == "serial":
        return SerialDoorActuator(
            port=config.serial_port,
            baudrate=config.serial_baudrate,
            timeout=config.serial_timeout,
        )
    if normalized == "webhook":
        return WebhookDoorActuator(
            url=config.webhook_url,
            token=config.webhook_token,
            timeout=config.webhook_timeout,
        )
    raise ValueError(
        f"Tipo de actuador no soportado: '{kind}'. "
        "Opciones válidas: simulated, serial, webhook, composite."
    )


def create_actuator(config: ActuatorConfig) -> ActuatorPort:
    """Crea la instancia de ActuatorPort según ActuatorConfig."""
    kind = config.type.strip().lower()
    if kind == "composite":
        targets = [t for t in config.composite_targets if t.strip().lower() != "composite"]
        if not targets:
            targets = ["simulated"]
        instances = [_build_single_actuator(t, config) for t in targets]
        return CompositeDoorActuator(instances)
    return _build_single_actuator(kind, config)
