"""Actuador Webhook HTTP JSON para integración con cerraduras inteligentes, Home Assistant o APIs."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import requests

from facegate.domain.entities import DoorState

logger = logging.getLogger(__name__)


class WebhookDoorActuator:
    """Envía eventos HTTP POST JSON autenticados opcionalmente con Bearer Token."""

    def __init__(
        self,
        url: str,
        token: str = "",
        timeout: float = 5.0,
        http_post: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not url or not url.strip():
            raise ValueError("WebhookDoorActuator requiere una URL válida (actuator.webhook_url).")
        self.url = url.strip()
        self.token = token.strip()
        self.timeout = max(0.5, float(timeout))
        self._http_post = http_post or requests.post

        self._lock = threading.Lock()
        self._is_unlocked: bool = False
        self._unlocked_until: Optional[float] = None
        self._last_reason: str = "Webhook inicializado"

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _post_event(
        self,
        event_name: str,
        duration_seconds: float,
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        meta = metadata or {}
        payload = {
            "event": event_name,
            "person_name": meta.get("person_name", "Desconocido"),
            "person_id": meta.get("person_id"),
            "confidence": float(meta.get("confidence", 0.0)),
            "duration_seconds": float(duration_seconds),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            response = self._http_post(
                self.url,
                json=payload,
                headers=self._build_headers(),
                timeout=self.timeout,
            )
            status_code = getattr(response, "status_code", 200)
            ok = 200 <= int(status_code) < 300
            if not ok:
                logger.warning("[WEBHOOK] HTTP %s al enviar %s a %s", status_code, event_name, self.url)
            return ok
        except Exception as exc:
            logger.error("[WEBHOOK] Error fail-safe al enviar %s a %s: %s", event_name, self.url, exc)
            return False

    def unlock(
        self,
        duration_seconds: float,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> bool:
        current = time.monotonic() if now is None else now
        duration = max(0.5, float(duration_seconds))
        ok = self._post_event("ACCESS_GRANTED", duration_seconds=duration, metadata=metadata)
        if ok:
            with self._lock:
                self._is_unlocked = True
                self._unlocked_until = current + duration
                self._last_reason = reason or "Webhook ACCESS_GRANTED"
        return ok

    def lock(self, reason: str = "") -> bool:
        ok = self._post_event("DOOR_LOCKED", duration_seconds=0.0, metadata={"person_name": "Sistema"})
        with self._lock:
            self._is_unlocked = False
            self._unlocked_until = None
            self._last_reason = reason or "Webhook DOOR_LOCKED"
        return ok

    def notify_denied(
        self,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self._post_event("ACCESS_DENIED", duration_seconds=0.0, metadata=metadata)

    def tick(self, now: Optional[float] = None) -> DoorState:
        current = time.monotonic() if now is None else now
        with self._lock:
            if self._is_unlocked and self._unlocked_until is not None and current >= self._unlocked_until:
                self._is_unlocked = False
                self._unlocked_until = None
                self._last_reason = "Ventana de apertura Webhook finalizada"
            remaining = (
                max(0.0, self._unlocked_until - current)
                if self._is_unlocked and self._unlocked_until is not None
                else 0.0
            )
            return DoorState(
                is_unlocked=self._is_unlocked,
                unlocked_until=self._unlocked_until,
                remaining_seconds=remaining,
                last_reason=self._last_reason,
            )

    def get_state(self, now: Optional[float] = None) -> DoorState:
        return self.tick(now=now)

    def close(self) -> None:
        with self._lock:
            self._is_unlocked = False
            self._unlocked_until = None
