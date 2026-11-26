# FaceGate AI — Sistema Inteligente de Control de Acceso Biométrico Facial

**FaceGate AI** es un sistema de control de acceso biométrico facial en tiempo real desarrollado en Python bajo **Arquitectura Hexagonal (Puertos y Adaptadores)** y **Screaming Architecture**. Utiliza modelos profundos en formato **ONNX** ejecutados directamente con **OpenCV DNN** (**YuNet** para detección + 5 landmarks y **SFace** para embeddings faciales de 128 dimensiones), evitando compilaciones complejas de C++/CMake (`dlib`) y funcionando de forma nativa en Windows, Linux y macOS.

Para consultar el análisis teórico, formulación matemática, comparativa tecnológica, diagramas de arquitectura, diseño electrónico y consideraciones éticas, revisá el documento académico completo en [INFORME_TECNICO.md](INFORME_TECNICO.md).

---

## Características Principales

- **Motor de IA moderno sin fricción de compilación**: OpenCV (`cv2.FaceDetectorYN` + `cv2.FaceRecognizerSF`) con los modelos oficiales `face_detection_yunet_2023mar.onnx` y `face_recognition_sface_2021dec.onnx`.
- **Política de Acceso Robusta (*Fail-Closed*)**:
  - Confirmación temporal multi-frame ($N$ cuadros consecutivos antes de habilitar apertura).
  - Comparación por **Similitud Coseno** (umbral configurable, por defecto `0.42`).
  - **Cooldown anti-rebote** (`6.0s` por defecto) para evitar aperturas repetitivas.
- **Anti-Spoofing / Detección de Vida (PAD)**:
  - **Modo Pasivo**: análisis de nitidez mediante varianza del Laplaciano y micro-movimiento temporal de los 5 landmarks faciales.
  - **Modo Activo (opcional)**: desafío geométrico de guiñada (*head-yaw*) usando los landmarks de YuNet.
- **Registro Multi-Muestra con Filtro de Calidad**: captura múltiples muestras válidas (filtrando cuadros borrosos), calcula el **centroide L2-normalizado** y almacena también los embeddings individuales en SQLite.
- **Persistencia Local en SQLite**: tablas `persons`, `face_embeddings` y `access_logs` con auditoría completa de eventos.
- **Actuadores Intercambiables**: `simulated` (consola/HUD), `serial` (Arduino/ESP32 a 115200 baud), `webhook` (HTTP POST JSON para relés IoT/ESP32 Wi-Fi/Home Assistant) y `composite` (ejecución simultánea).
- **Interfaz Dual**: HUD biométrico en tiempo real con OpenCV + menú CLI interactivo + **Panel Web local en Flask** con API REST.

---

## Requisitos del Sistema

- **Python**: 3.10 o superior (compatible con Python 3.14 y OpenCV 4.13).
- **Cámara**: webcam USB integrada/externa o stream RTSP.
- **Hardware opcional**: placa Arduino (Uno/Nano/Mega) o ESP32 + módulo relé optoacoplado 5V + cerradura eléctrica 12V, o actuador IoT con endpoint HTTP.

---

## Instalación Rápida

1. **Clonar o ubicarse en el directorio del proyecto** y crear un entorno virtual:

```bash
python -m venv .venv
```

2. **Activar el entorno virtual**:

- En **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- En **Linux / macOS**:
  ```bash
  source .venv/bin/activate
  ```

3. **Instalar dependencias**:

```bash
pip install -r requirements.txt
```

4. **Descargar los modelos ONNX (YuNet + SFace)**:

```bash
python main.py download-models
```

5. **Ejecutar el diagnóstico del sistema**:

```bash
python main.py doctor
```

El comando `doctor` verifica la versión de OpenCV, la presencia de los archivos `.onnx`, la base de datos SQLite, la configuración de `config.yaml` y la disponibilidad de la cámara.

---

## Configuración (`config.yaml`)

Toda la configuración del sistema se centraliza en `config.yaml` y se carga mediante un esquema tipado en `src/facegate/config.py`. Los bloques principales incluyen:

- **Cámara**: índice de cámara (`0`, `1`, ...) o URL RTSP, resolución y fallback a DirectShow (`CAP_DSHOW`) en Windows.
- **Motor IA**: rutas de modelos YuNet/SFace, umbral de confianza de detección y umbral de similitud coseno (`0.42` por defecto).
- **Política de Acceso**: cantidad de frames consecutivos requeridos (`required_consecutive_frames: 5`), duración de apertura (`unlock_duration_seconds: 4.0`) y tiempo de enfriamiento anti-rebote (`cooldown_seconds: 6.0`).
- **Liveness (Anti-Spoofing)**: activación pasiva/activa, umbral mínimo de nitidez Laplaciana y umbral de movimiento de landmarks.
- **Actuadores**: tipo activo (`simulated`, `serial`, `webhook`, `composite`), puerto COM/baudrate (`115200`), URL de webhook y token Bearer opcional.
- **Base de Datos y Panel Web**: ruta de SQLite y host/puerto del servidor Flask (`5000` por defecto).

---

## Guía de Uso (CLI)

### Menú Interactivo

Ejecutando sin argumentos se abre el menú interactivo paso a paso:

```bash
python main.py
```

### Comandos Directos

| Acción | Comando |
| --- | --- |
| Descargar modelos ONNX | `python main.py download-models` |
| Verificar diagnóstico del entorno | `python main.py doctor` |
| Registrar rostro con cámara web | `python main.py enroll --name "Jonathan" --role "Admin" --samples 8` |
| Registrar rostro desde carpeta de fotos | `python main.py enroll-images --name "Jonathan" --folder "./fotos"` |
| Iniciar control de acceso en vivo | `python main.py run` |
| Control de acceso con opciones | `python main.py run --camera 0 --actuator simulated --active-liveness` |
| Listar usuarios registrados | `python main.py users list` |
| Habilitar / deshabilitar usuario | `python main.py users toggle 1` |
| Eliminar usuario y sus embeddings | `python main.py users delete 1` |
| Consultar historial de accesos | `python main.py logs --limit 20` |
| Levantar panel web Flask | `python main.py dashboard --port 5000` |

> **Consejo para un registro confiable (`enroll`)**: procurá buena iluminación frontal sin contraluz fuerte y girá levemente el rostro entre muestras (frente, leve izquierda, leve derecha) para obtener un centroide facial más representativo.

---

## Panel Web y API REST (Flask)

Al ejecutar `python main.py dashboard --port 5000` se habilita el monitor local en `http://127.0.0.1:5000` junto con los siguientes endpoints JSON:

- `GET /api/status` — Estado general del sistema, actuador configurado y métricas recientes.
- `GET /api/logs` — Historial de eventos de acceso registrados en SQLite.
- `GET /api/users` — Listado de usuarios registrados, rol y estado activo/inactivo.
- `POST /api/unlock` — Apertura manual remota del actuador configurado (con registro de auditoría).

---

## Integración con Hardware Real

### Opción 1: Arduino / ESP32 por Puerto Serial (`--actuator serial`)

El repositorio incluye el firmware listo para cargar en `firmware/arduino_door_controller.ino`:

1. Abrí `firmware/arduino_door_controller.ino` en **Arduino IDE** o **PlatformIO**.
2. Revisá la constante `RELAY_ACTIVE_LOW` (`true` para la mayoría de los módulos relé optoacoplados de 5V) y los pines asignados (`D7` relé, `D8` LED verde, `D9` LED rojo, `D10` buzzer, `D4` botón físico de salida).
3. Cargá el firmware en la placa y verificá el puerto asignado (por ejemplo `COM3` en Windows o `/dev/ttyUSB0` en Linux).
4. Configurá el puerto en `config.yaml` y ejecutá:

```bash
python main.py run --actuator serial
```

**Protocolo Serial (115200 baud, terminador `\n`)**:

| Host → Microcontrolador | Microcontrolador → Host | Descripción |
| --- | --- | --- |
| `OPEN:<segundos>\n` | `OK:OPEN\n` | Abre el relé por `1..30` segundos (clampeado en firmware) |
| `LOCK\n` | `OK:LOCK\n` | Cierra el relé inmediatamente |
| `DENY\n` | `OK:DENY\n` | Dispara alerta visual/sonora de acceso denegado |
| `PING\n` | `PONG\n` | Comprobación de salud del enlace serial |
| *(inválido)* | `ERR:<motivo>\n` | Error de sintaxis, duración o desbordamiento de buffer |

> **Seguridad eléctrica**: alimentá siempre la cerradura de 12V desde una fuente dedicada externa y colocá un **diodo flyback 1N4007** en antiparalelo sobre la bobina de la cerradura. El diagrama completo está en el encabezado de [firmware/arduino_door_controller.ino](firmware/arduino_door_controller.ino) y en la Sección 7 de [INFORME_TECNICO.md](INFORME_TECNICO.md).

### Opción 2: Actuador IoT vía Webhook HTTP (`--actuator webhook`)

Compatible con ESP32 Wi-Fi, relés Shelly, Home Assistant, Node-RED o un microservicio propio. Ante cada evento, FaceGate AI envía un `HTTP POST` con cabecera opcional `Authorization: Bearer <token>` y cuerpo JSON:

```json
{
  "event": "ACCESS_GRANTED",
  "person_name": "Jonathan",
  "person_id": 1,
  "confidence": 0.62,
  "duration_seconds": 5,
  "timestamp": "2026-11-21T23:30:00Z"
}
```

Eventos soportados: `"ACCESS_GRANTED"`, `"ACCESS_DENIED"` y `"DOOR_LOCKED"`.

### Opción 3: Modo Compuesto (`--actuator composite`)

Permite accionar varios adaptadores al mismo tiempo (por ejemplo, abrir el relé físico por `serial` y notificar simultáneamente a un servidor corporativo o bot vía `webhook`).

---

## Ejecución de Pruebas

El proyecto utiliza la biblioteca estándar `unittest` y aprovecha la Arquitectura Hexagonal para probar la lógica de negocio, persistencia y actuadores mediante *Test Doubles* sin necesidad de cámara ni hardware conectado:

```bash
python -m unittest discover -s tests -v
```

---

## Estructura del Proyecto

```text
.
├── main.py                                           # Punto de entrada CLI e interactivo
├── config.yaml                                       # Configuración centralizada
├── requirements.txt                                  # Dependencias Python
├── README.md                                         # Guía de uso e instalación
├── INFORME_TECNICO.md                                # Informe académico completo (IA)
├── firmware/
│   └── arduino_door_controller.ino                   # Firmware Arduino / ESP32 (115200 baud)
├── src/
│   └── facegate/
│       ├── config.py                                 # Carga tipada de config.yaml
│       ├── domain/
│       │   ├── entities.py                           # Entidades y objetos de valor
│       │   ├── ports.py                              # Puertos (interfaces abstractas)
│       │   └── access_policy.py                      # Política multi-frame, liveness y cooldown
│       ├── application/
│       │   ├── enroll_person.py                      # Enrolamiento multi-muestra + centroide L2
│       │   ├── access_controller.py                  # Orquestador del pipeline por frame
│       │   └── manage_users.py                       # Casos de uso de administración y logs
│       ├── infrastructure/
│       │   ├── ai/
│       │   │   ├── model_downloader.py               # Descarga y verificación de modelos ONNX
│       │   │   ├── yunet_sface_engine.py             # YuNet + SFace (OpenCV DNN 128-D)
│       │   │   └── liveness_detector.py              # PAD pasivo (Laplaciano/landmarks) y activo (yaw)
│       │   ├── camera/
│       │   │   └── opencv_camera.py                  # Captura Webcam / RTSP (fallback DirectShow)
│       │   ├── persistence/
│       │   │   └── sqlite_repository.py              # Repositorio SQLite (persons, face_embeddings, access_logs)
│       │   └── actuators/
│       │       ├── simulated_door.py                 # Actuador simulado
│       │       ├── serial_actuator.py                # Actuador Serial (Arduino / ESP32)
│       │       ├── webhook_actuator.py               # Actuador HTTP POST JSON
│       │       └── factory.py                        # Fábrica (simulated, serial, webhook, composite)
│       └── presentation/
│           ├── hud_renderer.py                       # HUD biométrico en tiempo real (OpenCV)
│           ├── cli_app.py                            # Menú interactivo y CLI argparse
│           └── web_dashboard.py                      # Monitor web Flask y API REST
└── tests/                                            # Suite de pruebas unitarias e integración
```
