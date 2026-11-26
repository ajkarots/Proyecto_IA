"""Caso de uso: administración de usuarios autorizados y auditoría de accesos."""

from __future__ import annotations

from typing import Any, Optional

from facegate.domain.entities import AccessEvent, AuthorizedPerson
from facegate.domain.ports import AccessLogPort, PersonRepositoryPort


class UserManagementUseCase:
    """Gestiona usuarios enrolados, historial de eventos y métricas del panel."""

    def __init__(
        self,
        person_repository: PersonRepositoryPort,
        access_log: AccessLogPort,
    ) -> None:
        self.person_repository = person_repository
        self.access_log = access_log

    def list_users(self, active_only: bool = False) -> list[AuthorizedPerson]:
        return self.person_repository.list_persons(active_only=active_only)

    def get_user(self, person_id: int) -> Optional[AuthorizedPerson]:
        return self.person_repository.get_person(person_id)

    def toggle_user(self, person_id: int) -> Optional[AuthorizedPerson]:
        person = self.person_repository.get_person(person_id)
        if person is None:
            return None
        new_state = not person.is_active
        self.person_repository.set_person_active(person_id, new_state)
        return self.person_repository.get_person(person_id)

    def delete_user(self, person_id: int) -> bool:
        return self.person_repository.delete_person(person_id)

    def list_access_logs(self, limit: int = 50) -> list[AccessEvent]:
        return self.access_log.list_events(limit=limit)

    def get_dashboard_summary(self) -> dict[str, Any]:
        users = self.person_repository.list_persons(active_only=False)
        active_users = sum(1 for u in users if u.is_active)
        stats = self.access_log.get_stats()
        return {
            "total_users": len(users),
            "active_users": active_users,
            "inactive_users": len(users) - active_users,
            "total_events": stats.get("total_events", 0),
            "granted_count": stats.get("granted_count", 0),
            "denied_count": stats.get("denied_count", 0),
            "spoof_count": stats.get("spoof_count", 0),
        }
