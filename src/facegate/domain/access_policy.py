"""Máquina de estados pura para la política de decisión de acceso."""

from __future__ import annotations

import time
from typing import Optional

from facegate.domain.entities import (
    AccessDecision,
    AccessStatus,
    AuthorizedPerson,
    LivenessResult,
    RecognitionMatch,
)


class AccessPolicyEngine:
    """Evalúa similitud, liveness, consenso multi-frame y cooldown anti-rebote."""

    def __init__(
        self,
        similarity_threshold: float = 0.42,
        required_consecutive_frames: int = 5,
        max_missed_frames: int = 3,
        unlock_duration_seconds: float = 4.0,
        cooldown_seconds: float = 6.0,
        require_liveness: bool = True,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold debe estar entre 0.0 y 1.0")
        if required_consecutive_frames < 1:
            raise ValueError("required_consecutive_frames debe ser >= 1")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames debe ser >= 0")
        if unlock_duration_seconds <= 0:
            raise ValueError("unlock_duration_seconds debe ser > 0")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds debe ser >= 0")

        self.similarity_threshold = similarity_threshold
        self.required_consecutive_frames = required_consecutive_frames
        self.max_missed_frames = max_missed_frames
        self.unlock_duration_seconds = unlock_duration_seconds
        self.cooldown_seconds = cooldown_seconds
        self.require_liveness = require_liveness

        self._candidate_person_id: Optional[int] = None
        self._consecutive_frames: int = 0
        self._missed_frames: int = 0
        self._cooldown_until: float = 0.0
        self._last_granted_person: Optional[AuthorizedPerson] = None
        self._last_granted_confidence: float = 0.0

    @property
    def confirmation_progress(self) -> float:
        """Retorna el progreso de consenso temporal en el rango [0.0, 1.0]."""
        return min(1.0, self._consecutive_frames / float(self.required_consecutive_frames))

    @property
    def consecutive_frames(self) -> int:
        return self._consecutive_frames

    def reset(self) -> None:
        """Reinicia contadores internos y estado de cooldown."""
        self._candidate_person_id = None
        self._consecutive_frames = 0
        self._missed_frames = 0
        self._cooldown_until = 0.0
        self._last_granted_person = None
        self._last_granted_confidence = 0.0

    def _reset_consensus(self) -> None:
        self._candidate_person_id = None
        self._consecutive_frames = 0

    def evaluate(
        self,
        face_detected: bool,
        match: Optional[RecognitionMatch],
        liveness: Optional[LivenessResult],
        now: Optional[float] = None,
    ) -> AccessDecision:
        """Evalúa un frame y produce una decisión determinística de acceso."""
        current_time = time.monotonic() if now is None else now

        # 1. Anti-rebote (cooldown activo tras una apertura concedida)
        if current_time < self._cooldown_until:
            remaining = max(0.0, self._cooldown_until - current_time)
            person_name = self._last_granted_person.name if self._last_granted_person else "Usuario"
            return AccessDecision(
                status=AccessStatus.COOLDOWN,
                message=f"Acceso reciente: {person_name} (espera {remaining:.1f}s)",
                person=self._last_granted_person,
                confidence=self._last_granted_confidence,
                liveness=liveness,
                confirmation_progress=1.0,
                should_unlock=False,
                cooldown_remaining=remaining,
            )

        # 2. Ausencia de rostro con tolerancia de micro-cortes
        if not face_detected:
            self._missed_frames += 1
            if self._missed_frames > self.max_missed_frames:
                self._reset_consensus()
            return AccessDecision(
                status=AccessStatus.NO_FACE,
                message="Esperando rostro frente a la cámara",
                person=None,
                confidence=0.0,
                liveness=None,
                confirmation_progress=self.confirmation_progress,
                should_unlock=False,
            )

        self._missed_frames = 0

        # 3. Compuerta de Liveness / Anti-Spoofing
        if self.require_liveness and liveness is not None and not liveness.passed:
            if liveness.is_warmup:
                prompt = liveness.challenge_prompt or liveness.reason
                return AccessDecision(
                    status=AccessStatus.VERIFYING,
                    message=prompt,
                    person=match.person if match else None,
                    confidence=match.similarity if match else 0.0,
                    liveness=liveness,
                    confirmation_progress=self.confirmation_progress,
                    should_unlock=False,
                )

            self._reset_consensus()
            return AccessDecision(
                status=AccessStatus.SPOOF_SUSPECTED,
                message=f"Posible suplantación: {liveness.reason}",
                person=match.person if match else None,
                confidence=match.similarity if match else 0.0,
                liveness=liveness,
                confirmation_progress=0.0,
                should_unlock=False,
            )

        # 4. Validación de coincidencia biométrica y estado activo
        similarity = match.similarity if match is not None else 0.0
        person = match.person if match is not None else None
        is_authorized = (
            person is not None
            and person.is_active
            and similarity >= self.similarity_threshold
        )

        if not is_authorized:
            self._reset_consensus()
            if person is not None and not person.is_active and similarity >= self.similarity_threshold:
                msg = f"Usuario deshabilitado: {person.name}"
            else:
                msg = "Acceso denegado: rostro no autorizado"
            return AccessDecision(
                status=AccessStatus.DENIED,
                message=msg,
                person=person if similarity >= self.similarity_threshold else None,
                confidence=similarity,
                liveness=liveness,
                confirmation_progress=0.0,
                should_unlock=False,
            )

        # 5. Consenso temporal multi-frame para el mismo person_id
        assert person is not None
        if self._candidate_person_id == person.id:
            self._consecutive_frames += 1
        else:
            self._candidate_person_id = person.id
            self._consecutive_frames = 1

        progress = self.confirmation_progress

        if self._consecutive_frames >= self.required_consecutive_frames:
            self._cooldown_until = current_time + self.cooldown_seconds
            self._last_granted_person = person
            self._last_granted_confidence = similarity
            self._reset_consensus()
            return AccessDecision(
                status=AccessStatus.GRANTED,
                message=f"Acceso concedido: {person.name}",
                person=person,
                confidence=similarity,
                liveness=liveness,
                confirmation_progress=1.0,
                should_unlock=True,
                unlock_duration_seconds=self.unlock_duration_seconds,
            )

        return AccessDecision(
            status=AccessStatus.VERIFYING,
            message=(
                f"Verificando identidad: {person.name} "
                f"({self._consecutive_frames}/{self.required_consecutive_frames})"
            ),
            person=person,
            confidence=similarity,
            liveness=liveness,
            confirmation_progress=progress,
            should_unlock=False,
        )
