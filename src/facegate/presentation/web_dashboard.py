"""Dashboard web ligero en Flask para monitoreo, usuarios, auditoría y apertura de emergencia."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request

from facegate.application.enroll_person import EnrollPersonUseCase
from facegate.application.manage_users import UserManagementUseCase
from facegate.domain.entities import AccessEvent, AccessStatus, AuthorizedPerson
from facegate.domain.ports import ActuatorPort

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FaceGate AI — Panel de Control</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: "Segoe UI", system-ui, sans-serif;
      background: var(--bg); color: var(--text); padding: 24px;
    }
    header {
      display: flex; justify-content: space-between; align-items: center;
      flex-wrap: wrap; gap: 16px; margin-bottom: 24px;
      border-bottom: 1px solid var(--border); padding-bottom: 16px;
    }
    h1 { margin: 0; font-size: 1.5rem; color: var(--accent); }
    .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
    .door-controls { display: flex; align-items: center; gap: 12px; }
    .badge {
      padding: 6px 12px; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
      display: inline-block;
    }
    .badge-ok { background: rgba(34,197,94,0.18); color: var(--ok); border: 1px solid var(--ok); }
    .badge-closed { background: rgba(148,163,184,0.15); color: var(--muted); border: 1px solid var(--border); }
    .badge-err { background: rgba(239,68,68,0.18); color: var(--err); border: 1px solid var(--err); }
    .badge-warn { background: rgba(245,158,11,0.18); color: var(--warn); border: 1px solid var(--warn); }
    button {
      cursor: pointer; border: none; border-radius: 8px; padding: 9px 16px;
      font-weight: 600; font-size: 0.9rem; transition: opacity 0.15s;
    }
    button:hover { opacity: 0.88; }
    .btn-emergency { background: var(--warn); color: #0f172a; }
    .btn-primary { background: var(--accent); color: #0f172a; }
    .btn-sm { padding: 5px 10px; font-size: 0.8rem; background: #334155; color: var(--text); }
    .btn-danger { background: rgba(239,68,68,0.2); color: var(--err); border: 1px solid var(--err); }
    .enroll-form {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      margin: 12px 0 16px 0; padding: 12px; background: #0f172a;
      border: 1px solid var(--border); border-radius: 10px;
    }
    .enroll-form input[type="text"], .enroll-form input[type="file"] {
      background: #1e293b; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 8px 10px; font-size: 0.9rem;
    }
    .grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px; margin-bottom: 24px;
    }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 18px;
    }
    .kpi-label { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 2rem; font-weight: 700; margin-top: 6px; }
    .sections { display: grid; grid-template-columns: 1fr; gap: 24px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; margin-top: 12px; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .msg-box { margin-top: 8px; font-size: 0.85rem; color: var(--accent); min-height: 20px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>FaceGate AI — Panel de Control Biométrico</h1>
      <div class="subtitle">Arquitectura Hexagonal · OpenCV YuNet + SFace · Auditoría SQLite</div>
    </div>
    <div class="door-controls">
      <span id="door-badge" class="badge badge-closed">PUERTA CERRADA</span>
      <button class="btn-emergency" onclick="manualUnlock()">Apertura de Emergencia</button>
    </div>
  </header>

  <div class="grid">
    <div class="card"><div class="kpi-label">Usuarios Activos</div><div class="kpi-value" id="kpi-active">0</div></div>
    <div class="card"><div class="kpi-label">Accesos Concedidos</div><div class="kpi-value" style="color:var(--ok)" id="kpi-granted">0</div></div>
    <div class="card"><div class="kpi-label">Accesos Denegados</div><div class="kpi-value" style="color:var(--err)" id="kpi-denied">0</div></div>
    <div class="card"><div class="kpi-label">Alertas Anti-Spoof</div><div class="kpi-value" style="color:var(--warn)" id="kpi-spoof">0</div></div>
  </div>
  <div id="feedback" class="msg-box"></div>

  <div class="sections">
    <section class="card">
      <h2 style="margin:0 0 8px 0; font-size:1.1rem;">Usuarios Registrados</h2>
      <form class="enroll-form" id="enroll-form" onsubmit="enrollUser(event)">
        <input type="text" id="enroll-name" placeholder="Nombre completo" required />
        <input type="text" id="enroll-role" placeholder="Rol (ej. Admin)" value="Usuario" />
        <input type="file" id="enroll-photos" accept="image/*" multiple required />
        <button type="submit" class="btn-primary">+ Registrar Usuario (Fotos)</button>
      </form>
      <table>
        <thead><tr><th>ID</th><th>Nombre</th><th>Rol</th><th>Muestras</th><th>Estado</th><th>Acciones</th></tr></thead>
        <tbody id="users-body"><tr><td colspan="6" style="color:var(--muted)">Cargando...</td></tr></tbody>
      </table>
    </section>

    <section class="card">
      <h2 style="margin:0 0 8px 0; font-size:1.1rem;">Últimos Eventos de Acceso</h2>
      <table>
        <thead><tr><th>Fecha (UTC)</th><th>Persona</th><th>Estado</th><th>Similitud</th><th>Liveness</th><th>Detalle</th></tr></thead>
        <tbody id="logs-body"><tr><td colspan="6" style="color:var(--muted)">Cargando...</td></tr></tbody>
      </table>
    </section>
  </div>

  <script>
    function statusBadge(status) {
      if (status === "GRANTED") return '<span class="badge badge-ok">GRANTED</span>';
      if (status === "SPOOF_SUSPECTED") return '<span class="badge badge-warn">SPOOF</span>';
      return '<span class="badge badge-err">' + status + '</span>';
    }

    async function refreshAll() {
      const [statusRes, usersRes, logsRes] = await Promise.all([
        fetch('/api/status'), fetch('/api/users'), fetch('/api/logs?limit=25')
      ]);
      const st = await statusRes.json();
      const users = await usersRes.json();
      const logs = await logsRes.json();

      document.getElementById('kpi-active').textContent = st.stats.active_users + ' / ' + st.stats.total_users;
      document.getElementById('kpi-granted').textContent = st.stats.granted_count;
      document.getElementById('kpi-denied').textContent = st.stats.denied_count;
      document.getElementById('kpi-spoof').textContent = st.stats.spoof_count;

      const doorBadge = document.getElementById('door-badge');
      if (st.door.is_unlocked) {
        doorBadge.className = 'badge badge-ok';
        doorBadge.textContent = 'PUERTA ABIERTA (' + st.door.remaining_seconds.toFixed(1) + 's)';
      } else {
        doorBadge.className = 'badge badge-closed';
        doorBadge.textContent = 'PUERTA CERRADA';
      }

      const usersBody = document.getElementById('users-body');
      if (!users.users.length) {
        usersBody.innerHTML = '<tr><td colspan="6" style="color:var(--muted)">No hay usuarios enrolados.</td></tr>';
      } else {
        usersBody.innerHTML = users.users.map(u => `
          <tr>
            <td>${u.id}</td>
            <td>${u.name}</td>
            <td>${u.role}</td>
            <td>${u.samples_count}</td>
            <td>${u.is_active ? '<span class="badge badge-ok">Activo</span>' : '<span class="badge badge-closed">Inactivo</span>'}</td>
            <td>
              <button class="btn-sm" onclick="toggleUser(${u.id})">${u.is_active ? 'Desactivar' : 'Activar'}</button>
              <button class="btn-sm btn-danger" onclick="deleteUser(${u.id})">Eliminar</button>
            </td>
          </tr>
        `).join('');
      }

      const logsBody = document.getElementById('logs-body');
      if (!logs.logs.length) {
        logsBody.innerHTML = '<tr><td colspan="6" style="color:var(--muted)">Sin registros de acceso todavía.</td></tr>';
      } else {
        logsBody.innerHTML = logs.logs.map(l => `
          <tr>
            <td>${l.timestamp.replace('T', ' ').slice(0, 19)}</td>
            <td>${l.person_name}</td>
            <td>${statusBadge(l.status)}</td>
            <td>${(l.confidence * 100).toFixed(1)}%</td>
            <td>${l.liveness_passed ? 'OK' : 'NO'}</td>
            <td>${l.message}</td>
          </tr>
        `).join('');
      }
    }

    async function manualUnlock() {
      const res = await fetch('/api/unlock', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({}) });
      const data = await res.json();
      document.getElementById('feedback').textContent = data.message || 'Comando enviado';
      refreshAll();
    }

    async function toggleUser(id) {
      await fetch('/api/users/' + id + '/toggle', { method: 'POST' });
      refreshAll();
    }

    async function deleteUser(id) {
      if (!confirm('¿Eliminar permanentemente al usuario #' + id + '?')) return;
      await fetch('/api/users/' + id, { method: 'DELETE' });
      refreshAll();
    }

    async function enrollUser(event) {
      event.preventDefault();
      const name = document.getElementById('enroll-name').value.trim();
      const role = document.getElementById('enroll-role').value.trim() || 'Usuario';
      const files = document.getElementById('enroll-photos').files;
      if (!name || !files.length) return;

      const formData = new FormData();
      formData.append('name', name);
      formData.append('role', role);
      for (const f of files) {
        formData.append('photos', f);
      }
      const fb = document.getElementById('feedback');
      fb.textContent = 'Procesando rostro(s) con YuNet + SFace...';
      try {
        const res = await fetch('/api/users/enroll', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) {
          fb.textContent = 'Error al registrar: ' + (data.error || 'No se pudo enrolar');
        } else {
          fb.textContent = 'Usuario "' + data.user.name + '" registrado con ' + data.accepted_samples + ' muestra(s).';
          document.getElementById('enroll-form').reset();
          refreshAll();
        }
      } catch (e) {
        fb.textContent = 'Error de red al registrar usuario.';
      }
    }

    refreshAll();
    setInterval(refreshAll, 2500);
  </script>
</body>
</html>
"""


def _serialize_user(user: AuthorizedPerson) -> dict[str, Any]:
    return {
        "id": user.id,
        "name": user.name,
        "role": user.role,
        "is_active": user.is_active,
        "samples_count": len(user.sample_embeddings),
        "created_at": user.created_at.isoformat() if user.created_at else None,
    }


def _serialize_event(event: AccessEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "timestamp": event.timestamp.isoformat(),
        "person_id": event.person_id,
        "person_name": event.person_name,
        "status": event.status.value,
        "confidence": round(float(event.confidence), 4),
        "liveness_passed": event.liveness_passed,
        "message": event.message,
        "snapshot_path": event.snapshot_path,
    }


def create_dashboard_app(
    user_service: UserManagementUseCase,
    actuator: Optional[ActuatorPort] = None,
    unlock_duration: float = 4.0,
    enroller: Optional[EnrollPersonUseCase] = None,
) -> Flask:
    """Construye la aplicación Flask del panel de monitoreo y control."""
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template_string(DASHBOARD_HTML)

    @app.get("/api/status")
    def api_status():
        stats = user_service.get_dashboard_summary()
        if actuator is not None:
            door_state = actuator.get_state()
            door = {
                "is_unlocked": door_state.is_unlocked,
                "remaining_seconds": round(door_state.remaining_seconds, 2),
                "last_reason": door_state.last_reason,
            }
        else:
            door = {"is_unlocked": False, "remaining_seconds": 0.0, "last_reason": "Sin actuador"}
        return jsonify({"stats": stats, "door": door})

    @app.get("/api/users")
    def api_users():
        users = user_service.list_users(active_only=False)
        return jsonify({"users": [_serialize_user(u) for u in users]})

    @app.post("/api/users/enroll")
    def api_enroll_user():
        if enroller is None:
            return jsonify({"error": "Motor de IA no inicializado en este dashboard"}), 503

        name = (request.form.get("name") or "").strip()
        role = (request.form.get("role") or "Usuario").strip() or "Usuario"
        files = request.files.getlist("photos")
        if not name:
            return jsonify({"error": "Debe indicar el nombre del usuario"}), 400
        if not files:
            return jsonify({"error": "Debe subir al menos una fotografía del rostro"}), 400

        embeddings = []
        rejected: list[str] = []
        for uploaded in files:
            raw = uploaded.read()
            if not raw:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                rejected.append(f"{uploaded.filename}: imagen inválida")
                continue
            evaluation = enroller.evaluate_frame(frame)
            if evaluation.accepted and evaluation.embedding is not None:
                embeddings.append(evaluation.embedding)
            else:
                rejected.append(f"{uploaded.filename}: {evaluation.message}")

        if not embeddings:
            detail = "; ".join(rejected) if rejected else "No se detectó un rostro válido"
            return jsonify({"error": f"Ninguna foto fue válida ({detail})"}), 400

        person = enroller.finalize_enrollment(name=name, role=role, embeddings=embeddings)
        return jsonify(
            {
                "ok": True,
                "user": _serialize_user(person),
                "accepted_samples": len(embeddings),
                "rejected": rejected,
            }
        ), 201

    @app.post("/api/users/<int:person_id>/toggle")
    def api_toggle_user(person_id: int):
        updated = user_service.toggle_user(person_id)
        if updated is None:
            return jsonify({"error": "Usuario no encontrado"}), 404
        return jsonify({"user": _serialize_user(updated)})

    @app.delete("/api/users/<int:person_id>")
    def api_delete_user(person_id: int):
        deleted = user_service.delete_user(person_id)
        if not deleted:
            return jsonify({"error": "Usuario no encontrado"}), 404
        return jsonify({"deleted": True, "id": person_id})

    @app.get("/api/logs")
    def api_logs():
        limit = request.args.get("limit", default=50, type=int)
        events = user_service.list_access_logs(limit=max(1, min(limit, 500)))
        return jsonify({"logs": [_serialize_event(e) for e in events]})

    @app.post("/api/unlock")
    def api_unlock():
        body = request.get_json(silent=True) or {}
        duration = float(body.get("duration_seconds", unlock_duration))
        reason = str(body.get("reason", "Apertura manual de emergencia (Dashboard Web)"))

        unlocked_ok = False
        if actuator is not None:
            unlocked_ok = actuator.unlock(
                duration_seconds=duration,
                reason=reason,
                metadata={"person_id": None, "person_name": "Dashboard Web", "confidence": 1.0},
            )
            door_state = actuator.get_state()
            door = {
                "is_unlocked": door_state.is_unlocked,
                "remaining_seconds": round(door_state.remaining_seconds, 2),
                "last_reason": door_state.last_reason,
            }
        else:
            door = {"is_unlocked": False, "remaining_seconds": 0.0, "last_reason": "Actuador no disponible"}

        user_service.access_log.record_event(
            AccessEvent(
                timestamp=datetime.now(timezone.utc),
                status=AccessStatus.GRANTED,
                person_id=None,
                person_name="Dashboard Web",
                confidence=1.0,
                liveness_passed=True,
                message=reason,
            )
        )
        return jsonify({"ok": unlocked_ok, "message": reason, "door": door})

    return app
