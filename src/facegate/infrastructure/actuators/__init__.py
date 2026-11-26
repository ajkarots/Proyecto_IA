"""Adaptadores de actuadores de cerradura (simulado, serial, webhook y compuesto)."""

from facegate.infrastructure.actuators.factory import CompositeDoorActuator, create_actuator
from facegate.infrastructure.actuators.serial_actuator import SerialDoorActuator
from facegate.infrastructure.actuators.simulated_door import SimulatedDoorActuator
from facegate.infrastructure.actuators.webhook_actuator import WebhookDoorActuator

__all__ = [
    "CompositeDoorActuator",
    "SerialDoorActuator",
    "SimulatedDoorActuator",
    "WebhookDoorActuator",
    "create_actuator",
]
