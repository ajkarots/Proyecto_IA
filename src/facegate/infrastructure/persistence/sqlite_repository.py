"""Repositorio SQLite thread-safe para usuarios, embeddings biométricos y logs de acceso."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from facegate.domain.entities import AccessEvent, AccessStatus, AuthorizedPerson


def _serialize_vector(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).reshape(-1).tobytes()


def _deserialize_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_datetime(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return datetime.now(timezone.utc)


class SQLiteAccessRepository:
    """Implementa PersonRepositoryPort y AccessLogPort sobre SQLite thread-safe."""

    def __init__(self, db_path: str | Path = "data/facegate.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'Usuario',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    is_centroid INTEGER NOT NULL DEFAULT 0,
                    vector BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS access_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    person_id INTEGER,
                    person_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    liveness_passed INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    snapshot_path TEXT
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_embeddings_person ON face_embeddings(person_id);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON access_logs(timestamp DESC);"
            )
            self._conn.commit()

    def create_person(
        self,
        name: str,
        role: str,
        centroid: np.ndarray,
        sample_embeddings: list[np.ndarray],
    ) -> AuthorizedPerson:
        now_iso = _utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO persons (name, role, is_active, created_at) VALUES (?, ?, 1, ?)",
                (name, role, now_iso),
            )
            person_id = int(cur.lastrowid)

            cur.execute(
                """
                INSERT INTO face_embeddings (person_id, is_centroid, vector, created_at)
                VALUES (?, 1, ?, ?)
                """,
                (person_id, sqlite3.Binary(_serialize_vector(centroid)), now_iso),
            )
            for emb in sample_embeddings:
                cur.execute(
                    """
                    INSERT INTO face_embeddings (person_id, is_centroid, vector, created_at)
                    VALUES (?, 0, ?, ?)
                    """,
                    (person_id, sqlite3.Binary(_serialize_vector(emb)), now_iso),
                )
            self._conn.commit()

        return AuthorizedPerson(
            id=person_id,
            name=name,
            role=role,
            is_active=True,
            created_at=_parse_iso_datetime(now_iso),
            centroid=np.asarray(centroid, dtype=np.float32).copy(),
            sample_embeddings=[np.asarray(e, dtype=np.float32).copy() for e in sample_embeddings],
        )

    def _load_embeddings_for_person_unlocked(
        self, person_id: int
    ) -> tuple[Optional[np.ndarray], list[np.ndarray]]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT is_centroid, vector FROM face_embeddings WHERE person_id = ? ORDER BY id ASC",
            (person_id,),
        )
        centroid: Optional[np.ndarray] = None
        samples: list[np.ndarray] = []
        for row in cur.fetchall():
            vec = _deserialize_vector(row["vector"])
            if int(row["is_centroid"]) == 1:
                centroid = vec
            else:
                samples.append(vec)
        return centroid, samples

    def get_person(self, person_id: int) -> Optional[AuthorizedPerson]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM persons WHERE id = ?", (person_id,))
            row = cur.fetchone()
            if row is None:
                return None
            centroid, samples = self._load_embeddings_for_person_unlocked(person_id)
            return AuthorizedPerson(
                id=int(row["id"]),
                name=str(row["name"]),
                role=str(row["role"]),
                is_active=bool(row["is_active"]),
                created_at=_parse_iso_datetime(str(row["created_at"])),
                centroid=centroid,
                sample_embeddings=samples,
            )

    def list_persons(self, active_only: bool = False) -> list[AuthorizedPerson]:
        with self._lock:
            cur = self._conn.cursor()
            if active_only:
                cur.execute("SELECT * FROM persons WHERE is_active = 1 ORDER BY id ASC")
            else:
                cur.execute("SELECT * FROM persons ORDER BY id ASC")
            rows = cur.fetchall()
            persons: list[AuthorizedPerson] = []
            for row in rows:
                pid = int(row["id"])
                centroid, samples = self._load_embeddings_for_person_unlocked(pid)
                persons.append(
                    AuthorizedPerson(
                        id=pid,
                        name=str(row["name"]),
                        role=str(row["role"]),
                        is_active=bool(row["is_active"]),
                        created_at=_parse_iso_datetime(str(row["created_at"])),
                        centroid=centroid,
                        sample_embeddings=samples,
                    )
                )
            return persons

    def set_person_active(self, person_id: int, is_active: bool) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE persons SET is_active = ? WHERE id = ?",
                (1 if is_active else 0, person_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_person(self, person_id: int) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM persons WHERE id = ?", (person_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def record_event(self, event: AccessEvent) -> int:
        ts_iso = event.timestamp.isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO access_logs (
                    timestamp, person_id, person_name, status,
                    confidence, liveness_passed, message, snapshot_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    event.person_id,
                    event.person_name,
                    event.status.value,
                    float(event.confidence),
                    1 if event.liveness_passed else 0,
                    event.message,
                    event.snapshot_path,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_events(self, limit: int = 50) -> list[AccessEvent]:
        safe_limit = max(1, int(limit))
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM access_logs ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            )
            rows = cur.fetchall()

        events: list[AccessEvent] = []
        for row in rows:
            try:
                status = AccessStatus(str(row["status"]))
            except ValueError:
                status = AccessStatus.DENIED
            events.append(
                AccessEvent(
                    id=int(row["id"]),
                    timestamp=_parse_iso_datetime(str(row["timestamp"])),
                    status=status,
                    person_id=row["person_id"],
                    person_name=str(row["person_name"]),
                    confidence=float(row["confidence"]),
                    liveness_passed=bool(row["liveness_passed"]),
                    message=str(row["message"]),
                    snapshot_path=row["snapshot_path"],
                )
            )
        return events

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN status = 'GRANTED' THEN 1 ELSE 0 END) AS granted_count,
                    SUM(CASE WHEN status = 'DENIED' THEN 1 ELSE 0 END) AS denied_count,
                    SUM(CASE WHEN status = 'SPOOF_SUSPECTED' THEN 1 ELSE 0 END) AS spoof_count
                FROM access_logs
                """
            )
            row = cur.fetchone()
        return {
            "total_events": int(row["total_events"] or 0),
            "granted_count": int(row["granted_count"] or 0),
            "denied_count": int(row["denied_count"] or 0),
            "spoof_count": int(row["spoof_count"] or 0),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteAccessRepository":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
