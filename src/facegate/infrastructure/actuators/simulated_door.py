"""Actuador de puerta simulado por software con temporizador de autocierre y aviso opcional."""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Any, Optional

from facegate.domain.entities import DoorState

logger = logging.getLogger(__name__)


def _safe_beep(frequency: int, duration_ms: int) -> None:
    if sys.platform != "win32":
        return
    try:
        import winsound

        winsound.Beep(frequency, duration_ms)
    except Exception:
        pass


class SimulatedDoorActuator:
    """Simula una cerradura electromecánica con autocierre temporal y logs claros."""

    def __init__(self, beep_on_events: bool = False) -> None:
        self.beep_on_events = beep_on_events
        self._lock = threading.Lock()
        self._is_unlocked: bool = False
        self._unlocked_until: Optional[float] = None
        self._last_reason: str = "Cerradura inicializada"

    @property
    def is_unlocked(self) -> bool:
        return self.get_state().is_unlocked

    @property
    def unlock_until(self) -> Optional[float]:
        with self._lock:
            return self._unlocked_until

    def unlock(
        self,
        duration_seconds: float,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> bool:
        current = time.monotonic() if now is None else now
        duration = max(0.5, float(duration_seconds))
        with self._lock:
            self._is_unlocked = True
            self._unlocked_until = current + duration
            self._last_reason = reason or "Puerta abierta (simulada)"

        logger.info("[PUERTA SIMULADA] ABIERTA por %.1fs — %s", duration, self._last_reason)
        if self.beep_on_events:
            _safe_beep(1200, 180)
        return True

    def lock(self, reason: str = "") -> bool:
        with self._lock:
            was_open = self._is_unlocked
            self._is_unlocked = False
            self._unlocked_until = None
            self._last_reason = reason or "Puerta cerrada (simulada)"
        if was_open:
            logger.info("[PUERTA SIMULADA] CERRADA — %s", self._last_reason)
        return True

    def notify_denied(
        self,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        logger.warning("[PUERTA SIMULADA] ACCESO DENEGADO — %s", reason or "No autorizado")
        if self.beep_on_events:
            _safe_beep(420, 260)

    def tick(self, now: Optional[float] = None) -> DoorState:
        current = time.monotonic() if now is None else now
        auto_locked = False
        with self._lock:
            if self._is_unlocked and self._unlocked_until is not None and current >= self._unlocked_until:
                self._is_unlocked = False
                self._unlocked_until = None
                self._last_reason = "Cierre automático completado"
                auto_locked = True
            remaining = (
                max(0.0, self._unlocked_until - current)
                if self._is_unlocked and self._unlocked_until is not None
                else 0.0
            )
            state = DoorState(
                is_unlocked=self._is_unlocked,
                unlocked_until=self._unlocked_until,
                remaining_seconds=remaining,
                last_reason=self._last_reason,
            )

        if auto_locked:
            logger.info("[PUERTA SIMULADA] AUTOCIERRE activado.")
        return state

    def get_state(self, now: Optional[float] = None) -> DoorState:
        return self.tick(now=now)

    def close(self) -> None:
        self.lock(reason="Actuador simulado detenido")
