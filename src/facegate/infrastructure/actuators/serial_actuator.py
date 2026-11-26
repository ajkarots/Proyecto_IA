"""Actuador serial para Arduino / ESP32 (115200 baud) con importación perezosa de pyserial."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

from facegate.domain.entities import DoorState

logger = logging.getLogger(__name__)


def _load_pyserial():
    try:
        import serial  # type: ignore

        return serial
    except ImportError as exc:
        raise RuntimeError(
            "El actuador 'serial' requiere la librería 'pyserial', que no está instalada. "
            "Instálela ejecutando: pip install pyserial"
        ) from exc


class SerialDoorActuator:
    """Comunica comandos ASCII al microcontrolador: OPEN:<seg>, LOCK, DENY y PING."""

    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 115200,
        timeout: float = 2.0,
        serial_factory: Optional[Callable[..., Any]] = None,
        auto_connect: bool = True,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self._serial_factory = serial_factory
        self._conn: Optional[Any] = None
        self._lock = threading.Lock()
        self._is_unlocked: bool = False
        self._unlocked_until: Optional[float] = None
        self._last_reason: str = "Inicializado (serial)"

        if auto_connect:
            self.connect()

    def connect(self) -> None:
        """Abre la conexión serie validando disponibilidad de pyserial."""
        with self._lock:
            if self._conn is not None and getattr(self._conn, "is_open", True):
                return
            if self._serial_factory is not None:
                self._conn = self._serial_factory(
                    port=self.port,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                )
            else:
                serial_mod = _load_pyserial()
                try:
                    # Evita que DTR/RTS reinicien o dejen trabada en modo bootloader a la ESP32-CAM
                    conn = serial_mod.Serial()
                    conn.port = self.port
                    conn.baudrate = self.baudrate
                    conn.timeout = self.timeout
                    conn.dtr = False
                    conn.rts = False
                    conn.open()
                    self._conn = conn
                except Exception as exc:
                    msg = str(exc)
                    if "PermissionError" in msg or "Acceso denegado" in msg or "Access is denied" in msg:
                        raise RuntimeError(
                            f"No se pudo abrir {self.port} (Acceso denegado): el puerto está ocupado "
                            "por otro programa. Cerrá el Monitor Serie / Arduino IDE y volvé a intentar."
                        ) from exc
                    raise
            logger.info("[ACTUADOR SERIAL] Conectado a %s @ %d baud", self.port, self.baudrate)

    def _send_command(self, command: str) -> str:
        """Envía un comando terminado en '\\n' y retorna la línea de respuesta."""
        with self._lock:
            if self._conn is None or not getattr(self._conn, "is_open", True):
                raise ConnectionError(f"Puerto serial {self.port} no está conectado.")
            if hasattr(self._conn, "reset_input_buffer"):
                self._conn.reset_input_buffer()
            payload = (command.strip() + "\n").encode("ascii")
            self._conn.write(payload)
            if hasattr(self._conn, "flush"):
                self._conn.flush()
            raw_reply = self._conn.readline()
            if isinstance(raw_reply, bytes):
                return raw_reply.decode("ascii", errors="replace").strip()
            return str(raw_reply).strip()

    def ping(self) -> bool:
        try:
            reply = self._send_command("PING")
            return reply.upper().startswith("PONG")
        except Exception as exc:
            logger.warning("[ACTUADOR SERIAL] Fallo en PING (%s): %s", self.port, exc)
            return False

    def unlock(
        self,
        duration_seconds: float,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> bool:
        seconds_int = max(1, int(round(duration_seconds)))
        current = time.monotonic() if now is None else now
        try:
            reply = self._send_command(f"OPEN:{seconds_int}")
            ok = reply.upper().startswith("OK:") or reply == ""
            if ok:
                with self._lock:
                    self._is_unlocked = True
                    self._unlocked_until = current + seconds_int
                    self._last_reason = reason or f"Serial OPEN:{seconds_int}"
                logger.info("[ACTUADOR SERIAL] OPEN:%d -> %s", seconds_int, reply or "(sin respuesta)")
            else:
                logger.warning("[ACTUADOR SERIAL] Respuesta inesperada a OPEN:%d -> %s", seconds_int, reply)
            return ok
        except Exception as exc:
            logger.error("[ACTUADOR SERIAL] Error fail-safe al enviar OPEN:%d: %s", seconds_int, exc)
            return False

    def lock(self, reason: str = "") -> bool:
        try:
            reply = self._send_command("LOCK")
            with self._lock:
                self._is_unlocked = False
                self._unlocked_until = None
                self._last_reason = reason or "Serial LOCK"
            logger.info("[ACTUADOR SERIAL] LOCK -> %s", reply or "(sin respuesta)")
            return reply.upper().startswith("OK:") or reply == ""
        except Exception as exc:
            logger.error("[ACTUADOR SERIAL] Error fail-safe al enviar LOCK: %s", exc)
            with self._lock:
                self._is_unlocked = False
                self._unlocked_until = None
            return False

    def notify_denied(
        self,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        try:
            self._send_command("DENY")
        except Exception as exc:
            logger.warning("[ACTUADOR SERIAL] Error fail-safe al enviar DENY: %s", exc)

    def tick(self, now: Optional[float] = None) -> DoorState:
        current = time.monotonic() if now is None else now
        with self._lock:
            if self._is_unlocked and self._unlocked_until is not None and current >= self._unlocked_until:
                self._is_unlocked = False
                self._unlocked_until = None
                self._last_reason = "Cerradura autocerrada por firmware"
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
            conn = self._conn
            self._conn = None
            self._is_unlocked = False
            self._unlocked_until = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
