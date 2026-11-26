"""Pruebas unitarias para actuadores (Simulado, Serial, Webhook y Fábrica Composite)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from facegate.config import ActuatorConfig
from facegate.infrastructure.actuators.factory import CompositeDoorActuator, create_actuator
from facegate.infrastructure.actuators.serial_actuator import SerialDoorActuator
from facegate.infrastructure.actuators.simulated_door import SimulatedDoorActuator
from facegate.infrastructure.actuators.webhook_actuator import WebhookDoorActuator


class FakeSerialConnection:
    def __init__(self, responses: list[bytes], fail_on_write: bool = False) -> None:
        self.responses = list(responses)
        self.fail_on_write = fail_on_write
        self.written: list[bytes] = []
        self.is_open = True

    def write(self, data: bytes) -> int:
        if self.fail_on_write:
            raise OSError("Puerto desconectado")
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        return self.responses.pop(0) if self.responses else b""

    def close(self) -> None:
        self.is_open = False


class FakeHTTPResponse:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code


class TestActuators(unittest.TestCase):
    def test_simulated_door_auto_relock_and_manual_lock(self) -> None:
        door = SimulatedDoorActuator(beep_on_events=False)
        self.assertFalse(door.get_state(now=100.0).is_unlocked)

        self.assertTrue(door.unlock(duration_seconds=4.0, reason="Test", now=100.0))
        st_open = door.get_state(now=101.5)
        self.assertTrue(st_open.is_unlocked)
        self.assertAlmostEqual(st_open.remaining_seconds, 2.5, places=2)

        # Tras vencer los 4.0s se autocierra automáticamente
        st_closed = door.tick(now=104.1)
        self.assertFalse(st_closed.is_unlocked)
        self.assertEqual(st_closed.remaining_seconds, 0.0)

        # Cierre manual explícito
        door.unlock(duration_seconds=10.0, now=200.0)
        door.lock(reason="Emergencia")
        self.assertFalse(door.get_state(now=201.0).is_unlocked)

    def test_serial_actuator_protocol_and_disconnect_failsafe(self) -> None:
        fake_conn = FakeSerialConnection(
            responses=[b"PONG\n", b"OK:OPEN\n", b"OK:DENY\n", b"OK:LOCK\n"]
        )
        actuator = SerialDoorActuator(
            port="COM9",
            baudrate=115200,
            serial_factory=lambda **kwargs: fake_conn,
        )

        self.assertTrue(actuator.ping())
        self.assertTrue(actuator.unlock(duration_seconds=4.2, reason="Alice", now=10.0))
        actuator.notify_denied(reason="Desconocido")
        self.assertTrue(actuator.lock(reason="Manual"))

        self.assertEqual(fake_conn.written, [b"PING\n", b"OPEN:4\n", b"DENY\n", b"LOCK\n"])

        # Simular desconexión física -> fail-safe retorna False sin explotar
        fake_conn.fail_on_write = True
        self.assertFalse(actuator.unlock(duration_seconds=3.0, now=20.0))
        actuator.close()
        self.assertFalse(fake_conn.is_open)

    def test_serial_actuator_missing_pyserial_gives_actionable_error(self) -> None:
        with patch(
            "facegate.infrastructure.actuators.serial_actuator._load_pyserial",
            side_effect=RuntimeError("Instálela ejecutando: pip install pyserial"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                SerialDoorActuator(port="COM3", auto_connect=True)
            self.assertIn("pip install pyserial", str(ctx.exception))

    def test_webhook_actuator_payload_headers_and_error_failsafe(self) -> None:
        captured: list[dict] = []

        def fake_post(url, json, headers, timeout):
            captured.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
            return FakeHTTPResponse(status_code=200)

        wh = WebhookDoorActuator(
            url="https://hooks.example.local/door",
            token="secret-123",
            timeout=3.5,
            http_post=fake_post,
        )
        ok = wh.unlock(
            duration_seconds=4.0,
            reason="Alice",
            metadata={"person_id": 7, "person_name": "Alice", "confidence": 0.77},
            now=50.0,
        )
        self.assertTrue(ok)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["headers"]["Authorization"], "Bearer secret-123")
        self.assertEqual(captured[0]["json"]["event"], "ACCESS_GRANTED")
        self.assertEqual(captured[0]["json"]["person_name"], "Alice")
        self.assertEqual(captured[0]["json"]["person_id"], 7)
        self.assertEqual(captured[0]["json"]["duration_seconds"], 4.0)

        # Error de red -> fail-safe retorna False
        def failing_post(*args, **kwargs):
            raise ConnectionError("Timeout de red")

        wh_fail = WebhookDoorActuator(url="https://hooks.example.local/door", http_post=failing_post)
        self.assertFalse(wh_fail.unlock(duration_seconds=3.0))

    def test_factory_creates_simulated_composite_and_rejects_invalid(self) -> None:
        sim = create_actuator(ActuatorConfig(type="simulated"))
        self.assertIsInstance(sim, SimulatedDoorActuator)

        comp = create_actuator(ActuatorConfig(type="composite", composite_targets=["simulated"]))
        self.assertIsInstance(comp, CompositeDoorActuator)
        self.assertTrue(comp.unlock(2.0))
        comp.close()

        with self.assertRaises(ValueError):
            create_actuator(ActuatorConfig(type="bluetooth_inexistente"))


if __name__ == "__main__":
    unittest.main()
