"""Interfaz de línea de comandos (CLI) y menú interactivo en español para FaceGate AI."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2

from facegate.application.access_controller import AccessControllerUseCase
from facegate.application.enroll_person import EnrollPersonUseCase
from facegate.application.manage_users import UserManagementUseCase
from facegate.config import AppConfig, load_config
from facegate.domain.access_policy import AccessPolicyEngine
from facegate.infrastructure.actuators.factory import create_actuator
from facegate.infrastructure.ai.liveness_detector import HeuristicLivenessDetector
from facegate.infrastructure.ai.model_downloader import ensure_models, get_model_status
from facegate.infrastructure.ai.yunet_sface_engine import YuNetSFaceEngine
from facegate.infrastructure.camera.opencv_camera import OpenCVCamera
from facegate.infrastructure.persistence.sqlite_repository import SQLiteAccessRepository
from facegate.presentation.hud_renderer import HUDRenderer
from facegate.presentation.web_dashboard import create_dashboard_app

logger = logging.getLogger("facegate")


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_face_engine(config: AppConfig) -> YuNetSFaceEngine:
    return YuNetSFaceEngine(
        yunet_model_path=config.ai.yunet_path,
        sface_model_path=config.ai.sface_path,
        score_threshold=config.ai.detection_score_threshold,
        nms_threshold=config.ai.nms_threshold,
        top_k=config.ai.top_k,
    )


def _cmd_download_models(config: AppConfig, force: bool = False) -> int:
    print(f"Descargando modelos oficiales de OpenCV Zoo en '{config.ai.models_dir}'...")
    last_printed: dict[str, int] = {}

    def _progress(filename: str, downloaded: int, total: Optional[int]) -> None:
        if total and total > 0:
            pct = int((downloaded * 100) / total)
            if pct >= last_printed.get(filename, -10) + 10 or pct == 100:
                last_printed[filename] = pct
                mb_done = downloaded / (1024 * 1024)
                mb_tot = total / (1024 * 1024)
                print(f"  -> {filename}: {pct:3d}% ({mb_done:.2f} / {mb_tot:.2f} MB)")

    paths = ensure_models(config.ai.models_dir, force=force, progress_callback=_progress)
    for key, path in paths.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"[OK] {key.upper()}: {path} ({size_kb:.1f} KB)")
    return 0


def _parse_camera_source(value: str) -> int | str:
    cleaned = value.strip()
    return int(cleaned) if cleaned.isdigit() else cleaned


def _cmd_enroll_webcam(
    config: AppConfig,
    name: str,
    role: str = "Usuario",
    samples: Optional[int] = None,
    camera_index: Optional[int | str] = None,
) -> int:
    target_samples = samples if samples is not None else config.ui.enroll_target_samples
    cam_idx = camera_index if camera_index is not None else config.camera.index

    engine = _build_face_engine(config)
    hud = HUDRenderer(show_landmarks=config.ui.show_landmarks, show_fps=False)

    with SQLiteAccessRepository(config.storage.db_path) as repo:
        enroller = EnrollPersonUseCase(
            face_engine=engine,
            person_repository=repo,
            target_samples=target_samples,
            min_face_size_px=config.ai.min_face_size_px,
            min_sharpness=config.ai.min_sharpness_laplacian,
            min_detection_score=config.ai.detection_score_threshold,
        )

        collected = []
        last_capture_ts = 0.0
        window = f"FaceGate AI - Enrolamiento ({name})"
        print(f"Iniciando enrolamiento por cámara para '{name}' ({target_samples} muestras)...")
        print("Mantenga buena iluminación y mueva suavemente la cabeza. Pulse [Q] para cancelar.")

        with OpenCVCamera(
            index=cam_idx,
            width=config.camera.width,
            height=config.camera.height,
            fps=config.camera.fps,
            use_dshow_windows=config.camera.use_dshow_windows,
            flip_horizontal=config.camera.flip_horizontal,
        ) as cam:
            while len(collected) < target_samples:
                ok, frame = cam.read()
                if not ok or frame is None:
                    print("[ERROR] No se pudo leer un frame de la cámara.")
                    break

                evaluation = enroller.evaluate_frame(frame)
                now = time.monotonic()
                if evaluation.accepted and evaluation.embedding is not None and (now - last_capture_ts) >= 0.45:
                    collected.append(evaluation.embedding)
                    last_capture_ts = now
                    print(f"  [+] Muestra {len(collected)}/{target_samples} capturada (nitidez {evaluation.sharpness:.1f})")

                rendered = hud.render_enrollment_hud(
                    frame=frame,
                    evaluation=evaluation,
                    collected=len(collected),
                    target=target_samples,
                    person_name=name,
                )
                cv2.imshow(window, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("Enrolamiento cancelado por el usuario.")
                    cv2.destroyWindow(window)
                    return 1

        cv2.destroyAllWindows()

        if len(collected) < target_samples:
            print(f"[AVISO] Solo se capturaron {len(collected)}/{target_samples} muestras; no se guardó el usuario.")
            return 1

        person = enroller.finalize_enrollment(name=name, role=role, embeddings=collected)
        print(f"[OK] Usuario enrolado: ID={person.id}, Nombre='{person.name}', Rol='{person.role}', Muestras={len(collected)}")
        return 0


def _cmd_enroll_images(config: AppConfig, name: str, folder: str, role: str = "Usuario") -> int:
    engine = _build_face_engine(config)
    with SQLiteAccessRepository(config.storage.db_path) as repo:
        enroller = EnrollPersonUseCase(
            face_engine=engine,
            person_repository=repo,
            target_samples=config.ui.enroll_target_samples,
            min_face_size_px=config.ai.min_face_size_px,
            min_sharpness=config.ai.min_sharpness_laplacian,
            min_detection_score=config.ai.detection_score_threshold,
        )
        person, report = enroller.enroll_from_directory(name=name, role=role, folder_path=folder)
        print(
            f"[OK] Usuario enrolado desde carpeta: ID={person.id}, Nombre='{person.name}', "
            f"Aceptadas={report['accepted_samples']}/{report['total_images']}"
        )
        if report["rejected_details"]:
            print("  Imágenes descartadas por filtro de calidad:")
            for item in report["rejected_details"]:
                print(f"   - {item['file']}: {item['reason']}")
        return 0


def _cmd_run(
    config: AppConfig,
    camera_index: Optional[int | str] = None,
    actuator_type: Optional[str] = None,
    active_liveness: bool = False,
    no_gui: bool = False,
) -> int:
    if actuator_type:
        config.actuator.type = actuator_type
    if active_liveness:
        config.liveness.enabled = True
        config.liveness.active_challenge = True

    cam_idx = camera_index if camera_index is not None else config.camera.index
    engine = _build_face_engine(config)
    actuator = create_actuator(config.actuator)
    liveness = HeuristicLivenessDetector(
        enabled=config.liveness.enabled,
        active_challenge=config.liveness.active_challenge,
        min_sharpness=config.liveness.min_sharpness,
        motion_window_frames=config.liveness.motion_window_frames,
        min_motion_std=config.liveness.min_motion_std,
        warmup_frames=config.liveness.warmup_frames,
        yaw_threshold=config.liveness.yaw_threshold,
    )
    policy = AccessPolicyEngine(
        similarity_threshold=config.policy.similarity_threshold,
        required_consecutive_frames=config.policy.required_consecutive_frames,
        max_missed_frames=config.policy.max_missed_frames,
        unlock_duration_seconds=config.policy.unlock_duration_seconds,
        cooldown_seconds=config.policy.cooldown_seconds,
        require_liveness=config.liveness.enabled,
    )
    hud = HUDRenderer(show_landmarks=config.ui.show_landmarks, show_fps=config.ui.show_fps)

    try:
        with SQLiteAccessRepository(config.storage.db_path) as repo:
            controller = AccessControllerUseCase(
                face_engine=engine,
                liveness_detector=liveness,
                person_repository=repo,
                access_log=repo,
                actuator=actuator,
                policy=policy,
                denied_log_cooldown_seconds=config.policy.denied_log_cooldown_seconds,
                save_snapshots=config.storage.save_snapshots,
                snapshots_dir=config.storage.snapshots_dir,
            )
            users_count = controller.reload_authorized_persons()
            print(
                f"FaceGate AI activo | Usuarios autorizados: {users_count} | "
                f"Actuador: {config.actuator.type} | Liveness activo: {config.liveness.active_challenge}"
            )
            if users_count == 0:
                print("[AVISO] No hay usuarios autorizados en la BD. Todo rostro será denegado hasta enrolar.")

            prev_ts = time.monotonic()
            fps = 0.0
            with OpenCVCamera(
                index=cam_idx,
                width=config.camera.width,
                height=config.camera.height,
                fps=config.camera.fps,
                use_dshow_windows=config.camera.use_dshow_windows,
                flip_horizontal=config.camera.flip_horizontal,
            ) as cam:
                while True:
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        print("[ERROR] Se perdió la señal de video.")
                        break

                    now = time.monotonic()
                    dt = max(1e-6, now - prev_ts)
                    fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                    prev_ts = now

                    result = controller.process_frame(frame, now=now)

                    if no_gui:
                        if result.decision.status.value in ("GRANTED", "DENIED", "SPOOF_SUSPECTED"):
                            print(
                                f"[{result.decision.status.value}] {result.decision.message} "
                                f"(sim={result.decision.confidence * 100:.1f}%)"
                            )
                        continue

                    rendered = hud.render_access_hud(frame=frame, result=result, fps=fps)
                    cv2.imshow(config.ui.window_name, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key in (ord("e"), ord("E")):
                        print("\n=== Registro rápido de usuario (en vivo) ===")
                        new_name = input("Nombre completo (vacío para cancelar): ").strip()
                        if new_name:
                            new_role = input("Rol [Usuario]: ").strip() or "Usuario"
                            target_samples = config.ui.enroll_target_samples
                            enroller = EnrollPersonUseCase(
                                face_engine=engine,
                                person_repository=repo,
                                target_samples=target_samples,
                                min_face_size_px=config.ai.min_face_size_px,
                                min_sharpness=config.ai.min_sharpness_laplacian,
                                min_detection_score=config.ai.detection_score_threshold,
                            )
                            collected = []
                            last_cap_ts = 0.0
                            print(f"Capturando {target_samples} muestras para '{new_name}'. Mirá a la cámara (ESC para cancelar)...")
                            while len(collected) < target_samples:
                                ok_e, frame_e = cam.read()
                                if not ok_e or frame_e is None:
                                    break
                                ev = enroller.evaluate_frame(frame_e)
                                now_e = time.monotonic()
                                if ev.accepted and ev.embedding is not None and (now_e - last_cap_ts) >= 0.45:
                                    collected.append(ev.embedding)
                                    last_cap_ts = now_e
                                    print(f"  [+] Muestra {len(collected)}/{target_samples}")
                                hud_e = hud.render_enrollment_hud(
                                    frame=frame_e,
                                    evaluation=ev,
                                    collected=len(collected),
                                    target=target_samples,
                                    person_name=new_name,
                                )
                                cv2.imshow(config.ui.window_name, hud_e)
                                if (cv2.waitKey(1) & 0xFF) == 27:
                                    print("[INFO] Registro cancelado.")
                                    break
                            if len(collected) >= target_samples:
                                person = enroller.finalize_enrollment(
                                    name=new_name, role=new_role, embeddings=collected
                                )
                                controller.reload_authorized_persons()
                                controller.reset()
                                print(f"[OK] Usuario '{person.name}' (ID={person.id}) registrado y activo.")
                            else:
                                print("[AVISO] Registro incompleto; volviendo al modo normal.")
                    if key in (ord("m"), ord("M")):
                        controller.manual_unlock()
                    if key in (ord("r"), ord("R")):
                        controller.reset()
                        controller.reload_authorized_persons()
                        print("[INFO] Estado reiniciado y usuarios recargados.")
    except KeyboardInterrupt:
        print("\nDeteniendo FaceGate AI...")
    finally:
        if not no_gui:
            cv2.destroyAllWindows()
        actuator.close()

    return 0


def _cmd_users(config: AppConfig, action: str, user_id: Optional[int] = None) -> int:
    with SQLiteAccessRepository(config.storage.db_path) as repo:
        service = UserManagementUseCase(repo, repo)
        if action == "list":
            users = service.list_users(active_only=False)
            if not users:
                print("No hay usuarios registrados en la base de datos.")
                return 0
            print(f"{'ID':<4} {'Nombre':<24} {'Rol':<16} {'Estado':<10} {'Muestras':<8}")
            print("-" * 68)
            for u in users:
                estado = "ACTIVO" if u.is_active else "INACTIVO"
                print(f"{u.id:<4} {u.name:<24} {u.role:<16} {estado:<10} {len(u.sample_embeddings):<8}")
            return 0

        if action == "toggle":
            assert user_id is not None
            updated = service.toggle_user(user_id)
            if updated is None:
                print(f"[ERROR] No existe el usuario con ID {user_id}.")
                return 1
            estado = "ACTIVO" if updated.is_active else "INACTIVO"
            print(f"[OK] Usuario #{updated.id} ({updated.name}) ahora está {estado}.")
            return 0

        if action == "delete":
            assert user_id is not None
            if not service.delete_user(user_id):
                print(f"[ERROR] No existe el usuario con ID {user_id}.")
                return 1
            print(f"[OK] Usuario #{user_id} eliminado junto con sus embeddings.")
            return 0

    return 1


def _cmd_logs(config: AppConfig, limit: int = 20) -> int:
    with SQLiteAccessRepository(config.storage.db_path) as repo:
        service = UserManagementUseCase(repo, repo)
        events = service.list_access_logs(limit=limit)
        if not events:
            print("No hay eventos registrados en el historial de accesos.")
            return 0
        print(f"{'ID':<5} {'Fecha (UTC)':<20} {'Estado':<16} {'Sim':<7} {'Persona':<20} {'Mensaje'}")
        print("-" * 98)
        for ev in events:
            ts = ev.timestamp.strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"{(ev.id or 0):<5} {ts:<20} {ev.status.value:<16} "
                f"{ev.confidence * 100:5.1f}%  {ev.person_name:<20} {ev.message}"
            )
    return 0


def _cmd_dashboard(config: AppConfig, host: Optional[str] = None, port: Optional[int] = None) -> int:
    bind_host = host or config.dashboard.host
    bind_port = port if port is not None else config.dashboard.port

    actuator = create_actuator(config.actuator)
    engine = None
    try:
        engine = _build_face_engine(config)
    except Exception as exc:
        logger.warning("Motor IA no disponible en dashboard web (solo lectura de usuarios): %s", exc)
    try:
        with SQLiteAccessRepository(config.storage.db_path) as repo:
            service = UserManagementUseCase(repo, repo)
            enroller = (
                EnrollPersonUseCase(
                    face_engine=engine,
                    person_repository=repo,
                    target_samples=1,
                    min_face_size_px=config.ai.min_face_size_px,
                    min_sharpness=config.ai.min_sharpness_laplacian,
                    min_detection_score=config.ai.detection_score_threshold,
                )
                if engine is not None
                else None
            )
            app = create_dashboard_app(
                user_service=service,
                actuator=actuator,
                unlock_duration=config.policy.unlock_duration_seconds,
                enroller=enroller,
            )
            print(f"Dashboard Web FaceGate AI disponible en http://{bind_host}:{bind_port}")
            app.run(host=bind_host, port=bind_port, debug=config.dashboard.debug, use_reloader=False)
    finally:
        actuator.close()
    return 0


def _cmd_doctor(config: AppConfig) -> int:
    print("=== FaceGate AI — Diagnóstico del Sistema (doctor) ===")
    all_ok = True

    # 1. Python
    print(f"[OK] Python: {sys.version.split()[0]} ({sys.executable})")

    # 2. OpenCV + YuNet/SFace
    has_yunet = hasattr(cv2, "FaceDetectorYN")
    has_sface = hasattr(cv2, "FaceRecognizerSF")
    if has_yunet and has_sface:
        print(f"[OK] OpenCV: {cv2.__version__} (FaceDetectorYN y FaceRecognizerSF disponibles)")
    else:
        print(f"[FAIL] OpenCV: {cv2.__version__} — Faltan FaceDetectorYN/FaceRecognizerSF")
        all_ok = False

    # 3. Modelos ONNX
    model_status = get_model_status(config.ai.models_dir)
    for key, info in model_status.items():
        if info["valid"]:
            size_mb = info["size_bytes"] / (1024 * 1024)
            print(f"[OK] Modelo {key.upper()}: {info['path']} ({size_mb:.2f} MB)")
        else:
            print(
                f"[FAIL] Modelo {key.upper()} faltante o incompleto: {info['path']} "
                "(ejecute: python main.py download-models)"
            )
            all_ok = False

    # 4. SQLite DB
    try:
        with SQLiteAccessRepository(config.storage.db_path) as repo:
            users_n = len(repo.list_persons(active_only=False))
            stats = repo.get_stats()
        print(
            f"[OK] Base de datos SQLite: {config.storage.db_path} "
            f"(usuarios={users_n}, eventos={stats['total_events']})"
        )
    except Exception as exc:
        print(f"[FAIL] Base de datos SQLite ({config.storage.db_path}): {exc}")
        all_ok = False

    # 5. Actuador configurado
    try:
        actuator = create_actuator(config.actuator)
        state = actuator.get_state()
        actuator.close()
        print(f"[OK] Actuador '{config.actuator.type}' inicializado (unlocked={state.is_unlocked})")
    except Exception as exc:
        print(f"[FAIL] Actuador '{config.actuator.type}': {exc}")
        all_ok = False

    # 6. Dependencia opcional pyserial
    pyserial_installed = importlib.util.find_spec("serial") is not None
    if pyserial_installed:
        print("[OK] pyserial: instalado (soporte Arduino/ESP32 listo)")
    else:
        print("[INFO] pyserial: no instalado (opcional; solo necesario para actuador 'serial')")

    # 7. Disponibilidad de cámara (informativo, no bloquea en entornos headless)
    try:
        cam = OpenCVCamera(
            index=config.camera.index,
            width=config.camera.width,
            height=config.camera.height,
            fps=config.camera.fps,
            use_dshow_windows=config.camera.use_dshow_windows,
        )
        cam.open()
        cam.release()
        print(f"[OK] Cámara índice {config.camera.index}: disponible")
    except Exception as exc:
        print(f"[WARN] Cámara índice {config.camera.index}: no disponible ({exc})")

    print("======================================================")
    print("Resultado general:", "LISTO" if all_ok else "CON OBSERVACIONES")
    return 0 if all_ok else 1


def _interactive_menu(config: AppConfig) -> int:
    while True:
        print("\n==============================================")
        print("      FaceGate AI — Control de Acceso         ")
        print("==============================================")
        print("1. Iniciar reconocimiento facial en vivo")
        print("2. Enrolar persona con cámara web")
        print("3. Enrolar persona desde carpeta de fotos")
        print("4. Listar usuarios autorizados")
        print("5. Ver historial de accesos")
        print("6. Abrir Dashboard Web (Flask)")
        print("7. Descargar modelos ONNX (YuNet + SFace)")
        print("8. Ejecutar diagnóstico del sistema (doctor)")
        print("0. Salir")
        choice = input("\nSeleccione una opción: ").strip()

        try:
            if choice == "1":
                _cmd_run(config)
            elif choice == "2":
                name = input("Nombre completo: ").strip()
                role = input("Rol [Usuario]: ").strip() or "Usuario"
                _cmd_enroll_webcam(config, name=name, role=role)
            elif choice == "3":
                name = input("Nombre completo: ").strip()
                role = input("Rol [Usuario]: ").strip() or "Usuario"
                folder = input("Ruta de la carpeta de imágenes: ").strip()
                _cmd_enroll_images(config, name=name, folder=folder, role=role)
            elif choice == "4":
                _cmd_users(config, action="list")
            elif choice == "5":
                _cmd_logs(config, limit=20)
            elif choice == "6":
                _cmd_dashboard(config)
            elif choice == "7":
                _cmd_download_models(config)
            elif choice == "8":
                _cmd_doctor(config)
            elif choice == "0":
                print("Hasta luego.")
                return 0
            else:
                print("Opción inválida.")
        except Exception as exc:
            print(f"[ERROR] {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facegate",
        description="FaceGate AI — Sistema de control de acceso biométrico con OpenCV YuNet + SFace",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Ruta al archivo de configuración YAML (por defecto: config.yaml)",
    )
    parser.add_argument("--verbose", action="store_true", help="Activar logs detallados")

    subparsers = parser.add_subparsers(dest="command")

    # enroll
    p_enroll = subparsers.add_parser("enroll", help="Enrolar una persona usando la cámara web")
    p_enroll.add_argument("--name", required=True, help="Nombre completo de la persona")
    p_enroll.add_argument("--role", default="Usuario", help="Rol o cargo (por defecto: Usuario)")
    p_enroll.add_argument("--samples", type=int, default=None, help="Número de muestras a capturar")
    p_enroll.add_argument(
        "--camera",
        type=_parse_camera_source,
        default=None,
        help="Índice de cámara (0, 1) o URL de stream (ej. http://192.168.4.1:81/stream)",
    )

    # enroll-images
    p_enroll_img = subparsers.add_parser(
        "enroll-images", help="Enrolar una persona desde una carpeta de imágenes"
    )
    p_enroll_img.add_argument("--name", required=True, help="Nombre completo de la persona")
    p_enroll_img.add_argument("--folder", required=True, help="Carpeta con fotos de la persona")
    p_enroll_img.add_argument("--role", default="Usuario", help="Rol o cargo (por defecto: Usuario)")

    # run
    p_run = subparsers.add_parser("run", help="Ejecutar el control de acceso facial en tiempo real")
    p_run.add_argument(
        "--camera",
        type=_parse_camera_source,
        default=None,
        help="Índice de cámara (0, 1) o URL de stream (ej. http://192.168.4.1:81/stream)",
    )
    p_run.add_argument(
        "--actuator",
        choices=["simulated", "serial", "webhook", "composite"],
        default=None,
        help="Sobrescribir el tipo de actuador",
    )
    p_run.add_argument(
        "--active-liveness",
        action="store_true",
        help="Activar desafío de giro de cabeza (prueba de vida activa)",
    )
    p_run.add_argument("--no-gui", action="store_true", help="Ejecutar sin ventana gráfica OpenCV")

    # users
    p_users = subparsers.add_parser("users", help="Administrar usuarios autorizados")
    users_sub = p_users.add_subparsers(dest="users_action", required=True)
    users_sub.add_parser("list", help="Listar todos los usuarios registrados")
    p_toggle = users_sub.add_parser("toggle", help="Activar o desactivar un usuario")
    p_toggle.add_argument("id", type=int, help="ID del usuario")
    p_delete = users_sub.add_parser("delete", help="Eliminar permanentemente un usuario")
    p_delete.add_argument("id", type=int, help="ID del usuario")

    # logs
    p_logs = subparsers.add_parser("logs", help="Mostrar historial de eventos de acceso")
    p_logs.add_argument("--limit", type=int, default=20, help="Cantidad de eventos recientes")

    # dashboard
    p_dash = subparsers.add_parser("dashboard", help="Iniciar el panel web de administración (Flask)")
    p_dash.add_argument("--host", default=None, help="Dirección IP de escucha")
    p_dash.add_argument("--port", type=int, default=None, help="Puerto HTTP (por defecto: 5000)")

    # download-models
    p_dl = subparsers.add_parser(
        "download-models", help="Descargar modelos ONNX oficiales de OpenCV Zoo"
    )
    p_dl.add_argument("--force", action="store_true", help="Forzar re-descarga aunque existan")

    # doctor
    subparsers.add_parser("doctor", help="Diagnosticar entorno, modelos, BD, cámara y actuador")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)
    config = load_config(args.config)

    if args.command is None:
        return _interactive_menu(config)
    if args.command == "download-models":
        return _cmd_download_models(config, force=args.force)
    if args.command == "enroll":
        return _cmd_enroll_webcam(
            config,
            name=args.name,
            role=args.role,
            samples=args.samples,
            camera_index=args.camera,
        )
    if args.command == "enroll-images":
        return _cmd_enroll_images(config, name=args.name, folder=args.folder, role=args.role)
    if args.command == "run":
        return _cmd_run(
            config,
            camera_index=args.camera,
            actuator_type=args.actuator,
            active_liveness=args.active_liveness,
            no_gui=args.no_gui,
        )
    if args.command == "users":
        user_id = getattr(args, "id", None)
        return _cmd_users(config, action=args.users_action, user_id=user_id)
    if args.command == "logs":
        return _cmd_logs(config, limit=args.limit)
    if args.command == "dashboard":
        return _cmd_dashboard(config, host=args.host, port=args.port)
    if args.command == "doctor":
        return _cmd_doctor(config)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
