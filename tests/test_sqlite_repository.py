"""Pruebas del repositorio SQLite thread-safe (usuarios, embeddings BLOB y auditoría)."""

from __future__ import annotations

import sys
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from facegate.domain.entities import AccessEvent, AccessStatus
from facegate.infrastructure.persistence.sqlite_repository import SQLiteAccessRepository


class TestSQLiteAccessRepository(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = SQLiteAccessRepository(":memory:")

    def tearDown(self) -> None:
        self.repo.close()

    def test_create_get_toggle_and_cascade_delete_person(self) -> None:
        centroid = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
        samples = [
            np.arange(128, dtype=np.float32) / 128.0,
            np.ones(128, dtype=np.float32) * 0.25,
        ]
        created = self.repo.create_person("María Gómez", "Directora", centroid, samples)
        self.assertIsNotNone(created.id)

        loaded = self.repo.get_person(created.id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.name, "María Gómez")
        self.assertEqual(loaded.role, "Directora")
        self.assertTrue(loaded.is_active)
        self.assertTrue(np.allclose(loaded.centroid, centroid))
        self.assertEqual(len(loaded.sample_embeddings), 2)
        self.assertTrue(np.allclose(loaded.sample_embeddings[0], samples[0]))

        # Desactivar y comprobar active_only
        self.assertTrue(self.repo.set_person_active(created.id, False))
        self.assertEqual(len(self.repo.list_persons(active_only=True)), 0)
        self.assertEqual(len(self.repo.list_persons(active_only=False)), 1)

        # Eliminar y comprobar ON DELETE CASCADE en face_embeddings
        self.assertTrue(self.repo.delete_person(created.id))
        self.assertIsNone(self.repo.get_person(created.id))
        cur = self.repo._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM face_embeddings WHERE person_id = ?", (created.id,))
        self.assertEqual(cur.fetchone()[0], 0)

    def test_access_logs_ordering_and_stats(self) -> None:
        events = [
            AccessEvent(datetime.now(timezone.utc), AccessStatus.GRANTED, 1, "Ana", 0.72, True, "OK"),
            AccessEvent(datetime.now(timezone.utc), AccessStatus.DENIED, None, "Desconocido", 0.20, True, "No"),
            AccessEvent(datetime.now(timezone.utc), AccessStatus.SPOOF_SUSPECTED, None, "Desconocido", 0.15, False, "Foto"),
        ]
        for ev in events:
            self.repo.record_event(ev)

        listed = self.repo.list_events(limit=10)
        self.assertEqual(len(listed), 3)
        # Ordenado del más reciente al más antiguo
        self.assertEqual(listed[0].status, AccessStatus.SPOOF_SUSPECTED)
        self.assertEqual(listed[-1].status, AccessStatus.GRANTED)

        stats = self.repo.get_stats()
        self.assertEqual(stats["total_events"], 3)
        self.assertEqual(stats["granted_count"], 1)
        self.assertEqual(stats["denied_count"], 1)
        self.assertEqual(stats["spoof_count"], 1)

    def test_thread_safety_concurrent_writes(self) -> None:
        errors: list[Exception] = []

        def worker(worker_id: int) -> None:
            try:
                for i in range(15):
                    self.repo.record_event(
                        AccessEvent(
                            timestamp=datetime.now(timezone.utc),
                            status=AccessStatus.GRANTED,
                            person_id=worker_id,
                            person_name=f"User-{worker_id}",
                            confidence=0.85,
                            liveness_passed=True,
                            message=f"Iter {i}",
                        )
                    )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(self.repo.get_stats()["total_events"], 60)


if __name__ == "__main__":
    unittest.main()
