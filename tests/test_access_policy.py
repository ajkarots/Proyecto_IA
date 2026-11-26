"""Pruebas unitarias de la máquina de estados AccessPolicyEngine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from facegate.domain.access_policy import AccessPolicyEngine
from facegate.domain.entities import (
    AccessStatus,
    AuthorizedPerson,
    LivenessResult,
    RecognitionMatch,
)


class TestAccessPolicyEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.alice = AuthorizedPerson(id=1, name="Alice", role="Admin", is_active=True)
        self.bob = AuthorizedPerson(id=2, name="Bob", role="Empleado", is_active=True)
        self.inactive_user = AuthorizedPerson(id=3, name="Carlos", role="Invitado", is_active=False)
        self.live_ok = LivenessResult(passed=True, score=0.95, reason="Liveness OK")
        self.live_spoof = LivenessResult(passed=False, score=0.1, reason="Foto estática", is_warmup=False)
        self.live_challenge = LivenessResult(
            passed=False,
            score=0.3,
            reason="Esperando giro",
            challenge_prompt="Gire la cabeza a la IZQUIERDA",
            is_warmup=True,
        )

    def test_grants_after_required_consecutive_frames_and_enters_cooldown(self) -> None:
        policy = AccessPolicyEngine(
            similarity_threshold=0.42,
            required_consecutive_frames=3,
            unlock_duration_seconds=4.0,
            cooldown_seconds=6.0,
        )
        match = RecognitionMatch(person=self.alice, similarity=0.68, is_match=True)

        d1 = policy.evaluate(True, match, self.live_ok, now=10.0)
        self.assertEqual(d1.status, AccessStatus.VERIFYING)
        self.assertAlmostEqual(d1.confirmation_progress, 1.0 / 3.0)
        self.assertFalse(d1.should_unlock)

        d2 = policy.evaluate(True, match, self.live_ok, now=10.1)
        self.assertEqual(d2.status, AccessStatus.VERIFYING)
        self.assertAlmostEqual(d2.confirmation_progress, 2.0 / 3.0)
        self.assertFalse(d2.should_unlock)

        d3 = policy.evaluate(True, match, self.live_ok, now=10.2)
        self.assertEqual(d3.status, AccessStatus.GRANTED)
        self.assertTrue(d3.should_unlock)
        self.assertEqual(d3.unlock_duration_seconds, 4.0)
        self.assertEqual(d3.person.id, self.alice.id)
        self.assertEqual(d3.confirmation_progress, 1.0)

        # Durante los siguientes 6s debe permanecer en COOLDOWN
        d4 = policy.evaluate(True, match, self.live_ok, now=13.0)
        self.assertEqual(d4.status, AccessStatus.COOLDOWN)
        self.assertFalse(d4.should_unlock)
        self.assertGreater(d4.cooldown_remaining, 2.5)

        # Al vencer el cooldown vuelve a iniciar consenso desde 1/3
        d5 = policy.evaluate(True, match, self.live_ok, now=16.5)
        self.assertEqual(d5.status, AccessStatus.VERIFYING)
        self.assertAlmostEqual(d5.confirmation_progress, 1.0 / 3.0)

    def test_denies_below_similarity_threshold_and_resets_consensus(self) -> None:
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=3)
        good = RecognitionMatch(person=self.alice, similarity=0.55, is_match=True)
        bad = RecognitionMatch(person=self.alice, similarity=0.35, is_match=False)

        policy.evaluate(True, good, self.live_ok, now=1.0)
        policy.evaluate(True, good, self.live_ok, now=1.1)
        self.assertEqual(policy.consecutive_frames, 2)

        denied = policy.evaluate(True, bad, self.live_ok, now=1.2)
        self.assertEqual(denied.status, AccessStatus.DENIED)
        self.assertEqual(denied.confirmation_progress, 0.0)
        self.assertEqual(policy.consecutive_frames, 0)

    def test_identity_switch_resets_consecutive_counter(self) -> None:
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=3)
        m_alice = RecognitionMatch(person=self.alice, similarity=0.70, is_match=True)
        m_bob = RecognitionMatch(person=self.bob, similarity=0.72, is_match=True)

        policy.evaluate(True, m_alice, self.live_ok, now=1.0)
        policy.evaluate(True, m_alice, self.live_ok, now=1.1)
        self.assertEqual(policy.consecutive_frames, 2)

        d_bob = policy.evaluate(True, m_bob, self.live_ok, now=1.2)
        self.assertEqual(d_bob.status, AccessStatus.VERIFYING)
        self.assertEqual(d_bob.person.id, self.bob.id)
        self.assertEqual(policy.consecutive_frames, 1)

    def test_missed_frames_tolerance_and_reset_beyond_limit(self) -> None:
        policy = AccessPolicyEngine(
            similarity_threshold=0.42,
            required_consecutive_frames=3,
            max_missed_frames=2,
        )
        m_alice = RecognitionMatch(person=self.alice, similarity=0.70, is_match=True)

        policy.evaluate(True, m_alice, self.live_ok, now=1.0)
        policy.evaluate(True, m_alice, self.live_ok, now=1.1)

        # 2 frames sin rostro dentro de la tolerancia mantienen el progreso
        nf1 = policy.evaluate(False, None, None, now=1.2)
        nf2 = policy.evaluate(False, None, None, now=1.3)
        self.assertEqual(nf1.status, AccessStatus.NO_FACE)
        self.assertEqual(nf2.status, AccessStatus.NO_FACE)
        self.assertEqual(policy.consecutive_frames, 2)

        # Un tercer frame sin rostro excede max_missed_frames y reinicia consenso
        nf3 = policy.evaluate(False, None, None, now=1.4)
        self.assertEqual(nf3.status, AccessStatus.NO_FACE)
        self.assertEqual(policy.consecutive_frames, 0)

    def test_liveness_spoof_blocks_and_resets_while_active_challenge_waits(self) -> None:
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=2, require_liveness=True)
        m_alice = RecognitionMatch(person=self.alice, similarity=0.80, is_match=True)

        # Desafío activo en curso -> VERIFYING con prompt
        d_wait = policy.evaluate(True, m_alice, self.live_challenge, now=1.0)
        self.assertEqual(d_wait.status, AccessStatus.VERIFYING)
        self.assertIn("IZQUIERDA", d_wait.message)
        self.assertFalse(d_wait.should_unlock)

        # Avanza 1 frame válido y luego detecta spoof -> SPOOF_SUSPECTED y reinicia
        policy.evaluate(True, m_alice, self.live_ok, now=1.1)
        self.assertEqual(policy.consecutive_frames, 1)

        d_spoof = policy.evaluate(True, m_alice, self.live_spoof, now=1.2)
        self.assertEqual(d_spoof.status, AccessStatus.SPOOF_SUSPECTED)
        self.assertEqual(policy.consecutive_frames, 0)
        self.assertFalse(d_spoof.should_unlock)

    def test_inactive_user_is_denied(self) -> None:
        policy = AccessPolicyEngine(similarity_threshold=0.42, required_consecutive_frames=1)
        m_inactive = RecognitionMatch(person=self.inactive_user, similarity=0.90, is_match=True)
        decision = policy.evaluate(True, m_inactive, self.live_ok, now=1.0)
        self.assertEqual(decision.status, AccessStatus.DENIED)
        self.assertIn("deshabilitado", decision.message.lower())


if __name__ == "__main__":
    unittest.main()
