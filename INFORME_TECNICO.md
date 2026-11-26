# INFORME TÉCNICO ACADÉMICO

## FaceGate AI: Sistema Inteligente de Control de Acceso Biométrico Facial con Visión por Computadora e Integración Embebida ESP32-CAM

---

## Portada y Ficha Técnica del Proyecto

| Campo | Detalle |
| --- | --- |
| **Nombre del Proyecto** | **FaceGate AI** — Sistema Inteligente de Control de Acceso Biométrico Facial |
| **Estudiante** | `[Nombre del Estudiante]` |
| **Docente** | `[Nombre del Docente]` |
| **Institución** | `[Nombre de la Universidad / Facultad]` |
| **Asignatura** | Inteligencia Artificial |
| **Ciudad y Fecha** | Ambato, Ecuador — Noviembre 2026 |
| **Dominio Tecnológico** | Visión por Computadora, Aprendizaje Profundo (*Deep Metric Learning*), Sistemas Embebidos IoT e Ingeniería de Software |
| **Arquitectura de Software** | Arquitectura Hexagonal (Puertos y Adaptadores) + *Clean / Screaming Architecture* |
| **Stack de Inteligencia Artificial** | Python 3.14, OpenCV 4.13 DNN (`cv2.FaceDetectorYN` + `cv2.FaceRecognizerSF`), modelos ONNX **YuNet** (2023) y **SFace** (2021) |
| **Anti-Spoofing (PAD)** | Detección pasiva (Varianza del Laplaciano + micro-movimiento de 5 landmarks) y desafío activo de guiñada (*head-yaw*) |
| **Persistencia e Interfaces** | SQLite 3 (`persons`, `face_embeddings`, `access_logs`), HUD biométrico OpenCV (con enrolamiento en vivo `[E]`), CLI y Panel Web Flask |
| **Prototipo Físico Implementado** | **AI-Thinker ESP32-CAM** (cámara OV2640 + Hotspot Wi-Fi `FaceGate-CAM` + doble servidor HTTP puertos 80/81 + LEDs Verde/Azul en protoboard) escalable 1:1 a cerradura 12V |

---

## Resumen Ejecutivo

El presente informe técnico documenta el diseño teórico, la fundamentación matemática de Inteligencia Artificial, la arquitectura de software y la implementación física real de **FaceGate AI**, un sistema completo de control de acceso biométrico facial en tiempo real desarrollado en Python e integrado con un nodo embebido **AI-Thinker ESP32-CAM**.

Frente a los mecanismos tradicionales de control de acceso basados en llaves físicas, tarjetas RFID o códigos PIN —susceptibles a extravío, duplicación o préstamo no autorizado—, la biometría facial habilita una autenticación sin contacto, rápida y auditable. Sin embargo, construir una solución técnicamente sólida demanda resolver cinco retos clave: (1) inferencia neuronal precisa y veloz en CPU estándar sin dependencias C++ frágiles, (2) mitigación de falsos positivos y ataques de presentación (*spoofing* con fotos o pantallas), (3) desacoplamiento arquitectónico que permita evolucionar modelos de IA y actuadores sin reescribir las reglas críticas de seguridad, (4) adquisición de video inalámbrico de baja latencia e integración embebida confiable en redes reales, y (5) seguridad eléctrica y física para escalar a cerraduras electromecánicas de 12V.

**FaceGate AI** resuelve estos desafíos mediante un pipeline moderno en formato **ONNX** sobre el motor DNN de OpenCV (**YuNet** para detección + localización de 5 landmarks y **SFace** para extracción de *embeddings* normalizados en $\mathbb{R}^{128}$), gobernado por un motor determinístico de políticas con diseño ***Fail-Closed*** (confirmación temporal de 5 frames consecutivos, validación anti-spoofing y *cooldown* anti-rebote). Toda la arquitectura sigue el patrón **Hexagonal (Puertos y Adaptadores)**, verificada mediante una suite de **26 pruebas automatizadas (26/26 OK)**, y materializada en un prototipo físico operativo con **ESP32-CAM** (Hotspot Wi-Fi `FaceGate-CAM`, servidor dual HTTP en puertos `80` y `81`, lector MJPEG puro en Python sin retardo de FFmpeg, y señalización por hardware mediante LED Verde en `GPIO 12` y LED Azul en `GPIO 13`), directamente escalable a una cerradura eléctrica real de 12V con relé optoacoplado y diodo *flyback* `1N4007` sin modificar una sola línea del núcleo en Python.

---

## 1. Planteamiento del Problema y Objetivos

### 1.1 Planteamiento del Problema

En laboratorios académicos, oficinas, depósitos técnicos y viviendas inteligentes, el control de acceso físico continúa apoyándose mayoritariamente en factores de posesión (llaves metálicas, tarjetas RFID/NFC) o factores de conocimiento (claves numéricas). Dichos mecanismos presentan brechas estructurales: las credenciales pueden compartirse, clonarse o perderse, y no garantizan la identidad real de la persona que solicita el ingreso.

Por otra parte, muchos prototipos académicos de reconocimiento facial presentan cinco deficiencias críticas que impiden su transición hacia entornos reales:

1. **Algoritmos obsoletos o frágiles**: empleo de *Haar Cascades* y LBPH, con elevada sensibilidad a cambios de iluminación, rotación facial y oclusiones parciales.
2. **Acoplamiento monolítico**: mezcla directa de captura de cámara, inferencia neuronal, consultas SQL y comandos de hardware en un único archivo, impidiendo pruebas automatizadas y mantenimiento evolutivo.
3. **Decisiones en un solo cuadro (*single-frame*)**: un falso positivo esporádico en un único fotograma dispara la apertura inmediata de la puerta.
4. **Ausencia de protección anti-spoofing (PAD)**: una fotografía impresa o mostrada en la pantalla de un teléfono basta para vulnerar el acceso.
5. **Integración de hardware frágil y riesgos eléctricos**: dependencia de redes Wi-Fi corporativas con firewalls restrictivos o routers de 5 GHz incompatibles con microcontroladores de 2.4 GHz, bloqueos entre transmisión de video y comandos de control, y ausencia de aislamiento galvánico o protección contra picos inductivos en cerraduras de 12V.

### 1.2 Objetivo General

Diseñar, fundamentar, implementar y validar un sistema integral de control de acceso biométrico facial en tiempo real (**FaceGate AI**) basado en redes neuronales convolucionales livianas en formato ONNX, estructurado bajo Arquitectura Hexagonal e integrado con un prototipo físico embebido **AI-Thinker ESP32-CAM** escalable a cerraduras electromecánicas reales de 12V.

### 1.3 Objetivos Específicos

1. **Implementar un pipeline biométrico facial moderno** basado en detección + alineación afín por 5 landmarks (**YuNet**) y extracción de representaciones latentes de 128 dimensiones (**SFace**) ejecutable en tiempo real sobre CPU estándar.
2. **Formular y aplicar políticas determinísticas de decisión de acceso** con consenso temporal multi-frame ($N = 5$), umbral calibrable de similitud coseno ($\tau = 0.42$), validación de prueba de vida y *cooldown* anti-rebote bajo principio *Fail-Closed*.
3. **Incorporar mecanismos de Detección de Vida (PAD)** pasivos (Varianza del Laplaciano y micro-movimiento de landmarks) y activos (desafío geométrico de guiñada *head-yaw*), documentando honestamente los alcances y límites de una cámara RGB 2D.
4. **Aplicar Arquitectura Hexagonal (Puertos y Adaptadores)** para desacoplar completamente el dominio biométrico de los adaptadores de cámara (webcam local y stream HTTP MJPEG de baja latencia), inferencia ONNX, persistencia SQLite, interfaces de usuario y actuadores de hardware.
5. **Construir y validar el prototipo embebido real en AI-Thinker ESP32-CAM** con doble servidor HTTP independiente (puertos `80` y `81`), Hotspot Wi-Fi propio (`FaceGate-CAM`), respaldo USB Serial, circuito verificado en protoboard (`GPIO 12` / `GPIO 13`) y guía de escalamiento seguro a cerradura eléctrica de 12V (relé optoacoplado + diodo `1N4007`).
6. **Garantizar trazabilidad, usabilidad y verificación automatizada** mediante base de datos SQLite, 4 canales de enrolamiento de usuarios, HUD biométrico en tiempo real, panel web Flask y suite automatizada de pruebas unitarias e integración.

---

## 2. Marco Teórico de Inteligencia Artificial y Biometría

### 2.1 Pipeline Canónico de Biometría Facial

Un sistema contemporáneo de reconocimiento facial no compara píxeles crudos —los cuales varían drásticamente ante cambios leves de luz o postura—, sino que transforma cada rostro en un punto dentro de un **espacio vectorial métrico** donde las distancias geométricas reflejan identidad semántica. El pipeline de **FaceGate AI** consta de cinco etapas secuenciales:

```mermaid
flowchart LR
    A["1. Captura RGB (ESP32-CAM MJPEG / Webcam)"] --> B["2. Detección + 5 Landmarks (YuNet ONNX)"]
    B --> C["3. Alineación Afín (112x112 px)"]
    C --> D["4. Extracción Embedding (SFace 128-D)"]
    D --> E["5. Métrica + Política (Coseno >= 0.42 + PAD + 5-Frames)"]
    E --> F["6. Actuación y Auditoría (POST /door + SQLite)"]
```

1. **Detección facial**: localiza el rectángulo delimitador (*bounding box*) y cinco puntos fiduciales (*landmarks*): ojo derecho, ojo izquierdo, punta nasal, comisura labial derecha y comisura labial izquierda.
2. **Alineación geométrica afín**: mediante `cv2.FaceRecognizerSF.alignCrop`, estima una transformación de similitud (rotación, escala y traslación) que proyecta los 5 landmarks hacia una plantilla canónica de $112 \times 112$ píxeles, eliminando variaciones de inclinación en el plano (*roll*) y escala antes de inferir identidad.
3. **Extracción de *embeddings* (*Deep Metric Learning*)**: una red convolucional profunda proyecta el rostro alineado hacia un vector denso $\mathbf{e} \in \mathbb{R}^{128}$.
4. **Comparación en el espacio latente**: se calcula la similitud coseno contra los centroides L2-normalizados y las muestras enroladas en SQLite.
5. **Decisión con política temporal y PAD**: se exige consistencia temporal durante $N = 5$ fotogramas consecutivos y aprobación anti-spoofing antes de despachar la orden de apertura.

### 2.2 Detección Facial: YuNet frente a Haar Cascades (Viola-Jones)

El método clásico de **Viola y Jones (2001)** emplea características rectangulares tipo Haar evaluadas sobre una imagen integral con clasificadores en cascada AdaBoost. Si bien fue histórico para la detección en tiempo real, resulta inadecuado en biometría moderna: carece de representaciones semánticas profundas, falla frente a sombras direccionales, gafas o rotaciones parciales, produce abundantes falsos positivos en fondos estructurados y **no predice landmarks faciales**, obligando a encadenar un segundo modelo para la alineación.

**YuNet** (*Wu et al., 2023*; `face_detection_yunet_2023mar.onnx`, integrado nativamente en OpenCV mediante `cv2.FaceDetectorYN`) es una arquitectura CNN ultraliviana de **0.22 MB (232,589 bytes)** concebida para inferencia en CPU y dispositivos de borde:

- **Backbone eficiente**: utiliza convoluciones separables en profundidad (*depthwise separable convolutions*) que reducen drásticamente los FLOPs sin sacrificar capacidad de detección.
- **Pirámide de características (*Tiny FPN*)**: fusiona mapas multiescala para detectar rostros a distintas distancias en una sola pasada (*single-shot*).
- **Predicción multitarea unificada**: produce simultáneamente la caja $(x, y, w, h)$, la confianza $s \in [0, 1]$ y los **5 landmarks faciales** en una única inferencia. En **FaceGate AI**, estos 5 landmarks alimentan tanto la alineación afín de SFace como el módulo anti-spoofing (`liveness_detector.py`).

### 2.3 Reconocimiento Facial: SFace y Aprendizaje Métrico Profundo

Los clasificadores entrenados únicamente con *Cross-Entropy / Softmax* separan clases cerradas presentes durante el entrenamiento, pero el control de acceso es un problema de **conjunto abierto (*open-set*)**: el sistema debe reconocer usuarios nuevos enrolados en producción sin reentrenar los pesos neuronales.

**SFace** (*Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition*, Zhong et al., 2021; `face_recognition_sface_2021dec.onnx`, **36.90 MB**) emplea un backbone tipo ResNet entrenado para proyectar rostros sobre la **hiperesfera unitaria** en $\mathbb{R}^{128}$:

$$
\mathbb{S}^{127} = \left\{ \mathbf{x} \in \mathbb{R}^{128} \;\middle|\; \|\mathbf{x}\|_2 = 1 \right\}
$$

Al introducir una función sigmoidea sobre el gradiente angular en lugar de un margen rígido fijo, SFace regula automáticamente la atracción intra-clase y la repulsión inter-clase, logrando elevada robustez ante ruido de etiquetado, variaciones de luz y expresiones moderadas, con ejecución optimizada nativa en `cv2.FaceRecognizerSF`.

### 2.4 Formulación Matemática del Espacio de Embeddings

Sea $\mathbf{e} \in \mathbb{R}^{128}$ el vector emitido por SFace para un rostro alineado:

1. **Normalización L2**:

$$
\hat{\mathbf{e}} = \frac{\mathbf{e}}{\|\mathbf{e}\|_2} = \frac{\mathbf{e}}{\sqrt{\sum_{j=1}^{128} e_j^2}}
$$

2. **Similitud Coseno**: mide el coseno del ángulo $\theta$ entre dos vectores biométricos $\mathbf{u}, \mathbf{v} \in \mathbb{R}^{128}$:

$$
\text{sim}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} = \hat{\mathbf{u}} \cdot \hat{\mathbf{v}} = \sum_{j=1}^{128} \hat{u}_j \hat{v}_j \in [-1, 1]
$$

3. **Equivalencia Exacta con Distancia Euclidiana L2**: sobre la hiperesfera unitaria ($\|\hat{\mathbf{u}}\|_2 = \|\hat{\mathbf{v}}\|_2 = 1$):

$$
d_{L2}(\hat{\mathbf{u}}, \hat{\mathbf{v}}) = \|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|_2 = \sqrt{2\bigl(1 - \text{sim}(\mathbf{u}, \mathbf{v})\bigr)}
$$

   Ordenar candidatos por máxima similitud coseno equivale matemáticamente a ordenarlos por mínima distancia Euclidiana en $\mathbb{S}^{127}$, con el costo mínimo de un producto punto.

4. **Centroide L2-Normalizado de Múltiples Muestras**: durante el enrolamiento ($M = 8$ muestras válidas filtradas por calidad en `enroll_person.py`), el sistema construye el centroide normalizado $\mathbf{c}_p$ de la persona $p$:

$$
\bar{\mathbf{e}}_p = \frac{1}{M} \sum_{i=1}^{M} \hat{\mathbf{e}}_{p,i}, \qquad \mathbf{c}_p = \frac{\bar{\mathbf{e}}_p}{\|\bar{\mathbf{e}}_p\|_2}
$$

   Promediar y re-normalizar en la esfera cancela ruido aleatorio de pose e iluminación y preserva los rasgos invariantes de identidad. SQLite almacena tanto el centroide $\mathbf{c}_p$ como las muestras individuales.

5. **Regla de Decisión con Umbral $\tau$**: para el conjunto de usuarios activos $\mathcal{U}$, se selecciona $p^* = \arg\max_{p \in \mathcal{U}} S(\hat{\mathbf{q}}, p)$ con puntuación $s^* = S(\hat{\mathbf{q}}, p^*)$. Frente al umbral general de OpenCV Zoo ($\tau \approx 0.363$), **FaceGate AI** fija por defecto **$\tau = 0.42$** para priorizar seguridad física y reducir falsas aceptaciones.

### 2.5 Evaluación Biométrica: FAR, FRR, EER y Curva ROC

- **FAR (*False Acceptance Rate*)**: tasa de impostores aceptados erróneamente (riesgo de seguridad): $\text{FAR}(\tau) = \frac{\text{FP}(\tau)}{\text{FP}(\tau) + \text{TN}(\tau)}$.
- **FRR (*False Rejection Rate*)**: tasa de usuarios legítimos rechazados erróneamente (fricción de uso): $\text{FRR}(\tau) = \frac{\text{FN}(\tau)}{\text{FN}(\tau) + \text{TP}(\tau)}$.
- **TAR (*True Acceptance Rate*)**: $\text{TAR}(\tau) = 1 - \text{FRR}(\tau)$.
- **EER (*Equal Error Rate*)**: punto de cruce $\tau_{\text{EER}}$ donde $\text{FAR} = \text{FRR}$; a menor EER, mayor poder discriminativo.
- **Curva ROC**: grafica $\text{TAR}(\tau)$ frente a $\text{FAR}(\tau)$ al variar $\tau \in [-1, 1]$.

Elevar $\tau$ (p. ej. $0.48 - 0.55$) minimiza el FAR a costa de mayor FRR; reducirlo ($0.36 - 0.40$) facilita la apertura elevando el riesgo. El compromiso de **FaceGate AI** ($\tau = 0.42$ junto con consenso temporal de $N = 5$ frames consecutivos) reduce drásticamente los falsos positivos transitorios sin degradar la experiencia del usuario legítimo.

### 2.6 Detección de Vida (Anti-Spoofing / PAD)

De acuerdo con **ISO/IEC 30107**, un ataque de presentación (*Presentation Attack*) busca suplantar identidad mediante fotografías impresas 2D, pantallas de teléfonos (*replay attack*) o máscaras 3D. El módulo `liveness_detector.py` aplica dos capas de defensa:

1. **Capa 1 — Análisis Pasivo (cero fricción)**:
   - **Varianza del Laplaciano ($\sigma^2_{\text{Lap}} = \text{Var}(\nabla^2 I)$)**: cuantifica energía de alta frecuencia y micro-textura en la región facial en escala de grises, descartando fotografías desenfocadas o recapturas de baja nitidez (también usada como filtro de calidad en enrolamiento).
   - **Micro-movimiento temporal de landmarks**: mide la desviación estándar normalizada por distancia interocular sobre una ventana deslizante de 12 frames (`min_motion_std = 0.003`), detectando fotografías completamente estáticas.
2. **Capa 2 — Desafío Activo de Guiñada (*Head-Yaw Challenge*)**: activable mediante `--active-liveness`, exige un giro lateral deliberado medido geométricamente con los landmarks de YuNet:

$$
r_{\text{yaw}} = \frac{x_N - x_R}{x_L - x_R} - 0.5
$$

**Limitaciones honestas de una cámara RGB 2D**: ningún método puramente RGB 2D garantiza inmunidad total frente a ataques avanzados (p. ej. video HD en pantalla OLED antirreflejo o máscaras 3D de silicona). En entornos de alta criticidad (banca, centros de datos), el PAD robusto exige sensores físicos dedicados como **infrarrojo cercano (NIR)**, **luz estructurada 3D** o **Tiempo de Vuelo (ToF)**.

---

## 3. Análisis Comparativo de Alternativas y Tradeoffs

### 3.1 Comparativa de Motores de Detección y Reconocimiento Facial

| Criterio | **OpenCV YuNet + SFace (ONNX)** *(Elegido)* | **dlib / `face_recognition`** | **Haar Cascade + LBPH** | **DeepFace (ArcFace / Facenet512)** | **InsightFace (RetinaFace + ArcFace)** |
| --- | --- | --- | --- | --- | --- |
| **Precisión (LFW / uso real)** | Alta (~99.6% LFW en SFace; robusta a luz/pose moderada) | Alta (~99.38% LFW, ResNet-34 de 2017) | Baja en condiciones reales; muy frágil a sombras y giro | Muy alta (~99.6%–99.8%) | Muy alta (estado del arte *open-set*) |
| **Latencia en CPU estándar** | **Muy baja** (~15–35 ms/frame) | Media-alta con HOG; lenta con CNN (~100–350 ms) | Mínima (<10 ms), precisión insuficiente | Alta (~150–500 ms/frame, carga TF/PyTorch) | Media (~40–120 ms/frame) |
| **Peso y dependencias** | ~37.1 MB ONNX + solo `opencv-python` | ~100 MB + compilación C++ (`dlib`) | <2 MB (`opencv-contrib`) | 500 MB – 1.5 GB (TensorFlow/Keras) | 170–300 MB + `onnxruntime` + Cython |
| **Instalación en Windows / Python 3.14** | **Inmediata (`pip install`)**, cero compilador C++ | **Problemática**: requiere Visual Studio C++ + CMake; falla en Python 3.14 | Inmediata, pero obsoleta | Pesada; conflictos de TensorFlow en Python 3.14 | Moderada; errores de compilación en Windows |
| **Landmarks nativos** | Sí (5 puntos en YuNet) | Sí (predictor 68 puntos aparte) | No | Depende del detector | Sí (5 puntos en RetinaFace) |
| **Idoneidad para FaceGate AI** | **Óptima**: precisión industrial, tiempo real en CPU y portabilidad total | Descartada por fricción de compilación | Descartada por inseguridad | Descartada por alto consumo de RAM/latencia | Candidata futura en servidor con GPU |

### 3.2 Comparativa de Actuadores y Plataformas de Hardware

| Plataforma / Actuador | Ventajas | Desventajas / Tradeoffs | Escenario de Uso Ideal |
| --- | --- | --- | --- |
| **ESP32-CAM Wi-Fi (`webhook` + MJPEG)** *(Prototipo real implementado)* | Integra cámara OV2640 + microcontrolador Wi-Fi en un solo módulo (~$8–10 USD); Hotspot propio `FaceGate-CAM` elimina routers 5 GHz y firewalls; HTTP autenticado con Bearer Token | Alimentación sensible a caídas de corriente (requiere 5V estables); resolución óptima 640×480 VGA con PSRAM | Prototipo inalámbrico integral (cámara + actuador en puerta) y despliegues IoT desacoplados |
| **Arduino / ESP32 USB Serial (`serial`)** | Latencia determinística (<10 ms), independencia de Wi-Fi, temporizador hardware (`arduino_door_controller.ino`) y botón físico de salida | Exige cable USB físico entre el host de IA y el microcontrolador | Instalaciones cableadas donde PC/mini-PC se ubica junto a la puerta |
| **Relé Comercial Wi-Fi (Shelly / Home Assistant)** | Certificado eléctricamente para cargas reales, carcasa aislada y montaje en riel DIN | Mayor costo y sin cámara integrada; requiere cámara IP/RTSP separada | Producción comercial rápida con infraestructura de red dedicada |
| **Raspberry Pi + GPIO Directo** | Nodo autónomo sin PC externa | Alto costo total; si el SO Linux se congela, el pin GPIO puede quedar colgado sin watchdog hardware | Sistemas *edge* autónomos con watchdog externo |
| **Simulado (`simulated`) / Compuesto (`composite`)** | Cero hardware para desarrollo/tests (`simulated`) o disparo paralelo físico + alertas remotas (`composite`) | `simulated` no acciona carga física; `composite` exige manejo de fallos parciales | Desarrollo, CI/CD y auditoría combinada |

---

## 4. Arquitectura de Software

### 4.1 Arquitectura Hexagonal (Puertos y Adaptadores) y Clean Architecture

Para evitar el acoplamiento monolítico típico de proyectos académicos de visión por computadora, **FaceGate AI** separa estrictamente el negocio biométrico de los detalles técnicos siguiendo **Arquitectura Hexagonal** (Cockburn, 2005) y **Clean Architecture** (Martin, 2017):

- **Dominio (`src/facegate/domain/`)**: entidades inmutables (`entities.py`), contratos abstractos o **Puertos** (`ports.py`) y la máquina de estados *Fail-Closed* (`access_policy.py`). **Cero importaciones de OpenCV, Flask, SQLite o PySerial**.
- **Aplicación (`src/facegate/application/`)**: casos de uso (`enroll_person.py`, `access_controller.py`, `manage_users.py`) acoplados únicamente a puertos mediante inyección de dependencias.
- **Infraestructura (`src/facegate/infrastructure/`)**: adaptadores secundarios (*driven*) — `yunet_sface_engine.py`, `liveness_detector.py`, `opencv_camera.py`, `sqlite_repository.py`, actuadores (`simulated_door.py`, `serial_actuator.py`, `webhook_actuator.py`, `factory.py`) y `model_downloader.py`.
- **Presentación (`src/facegate/presentation/`)**: adaptadores primarios (*driving*) — `cli_app.py`, `hud_renderer.py` y `web_dashboard.py` (Flask + API REST).

### 4.2 Adquisición de Video de Baja Latencia (`_HttpMjpegStream`)

Durante las pruebas de campo con la **ESP32-CAM**, se verificó que abrir streams HTTP MJPEG mediante el backend FFmpeg estándar de `cv2.VideoCapture` introducía retardos de sondeo (*probing lag*) y colas de búfer obsoletas. Para eliminarlo, `src/facegate/infrastructure/camera/opencv_camera.py` incorpora un lector **puro en Python (`_HttpMjpegStream`)** que consume el flujo HTTP en un hilo dedicado, identifica los delimitadores binarios JPEG (`0xFFD8` inicio de imagen y `0xFFD9` fin de imagen) y decodifica cada cuadro con `cv2.imdecode`, reteniendo siempre el fotograma más reciente con latencia mínima. Al mismo tiempo, la misma clase mantiene compatibilidad transparente con webcams locales (`index: 0`, con fallback DirectShow en Windows).

### 4.3 Esquema Relacional SQLite (`data/facegate.db`)

Con integridad referencial activa (`PRAGMA foreign_keys = ON`):

1. **`persons`**: `id`, `name`, `role`, `is_active`, `created_at` (permite revocación temporal mediante `toggle` sin destruir auditoría).
2. **`face_embeddings`**: `id`, `person_id` (`ON DELETE CASCADE`), `embedding` (vector 128-D), `is_centroid` (diferencia centroide L2-normalizado de muestras individuales).
3. **`access_logs`**: `id`, `timestamp`, `person_id`, `person_name`, `status`, `confidence`, `liveness_passed`, `message`, `snapshot_path`.

### 4.4 Cuatro Canales de Enrolamiento de Usuarios

**FaceGate AI** provee cuatro vías totalmente integradas sobre el mismo caso de uso `EnrollPersonUseCase` (aplicando filtro de rostro único, nitidez Laplaciana y construcción del centroide L2-normalizado):

1. **Tecla rápida en vivo `[E]` dentro del HUD (`python main.py run`)**: implementada en `cli_app.py` + `hud_renderer.py`, permite registrar a una persona directamente frente a la cámara activa sin cerrar el sistema de vigilancia.
2. **Formulario web con carga de fotografía (`POST /api/users/enroll`)**: disponible en el Panel Web Flask (`web_dashboard.py`), ideal para administración remota sin consola.
3. **Menú CLI interactivo (`python main.py`)**: flujo guiado paso a paso para operadores no técnicos.
4. **Subcomandos CLI directos (`python main.py enroll` y `python main.py enroll-images`)**: orientados a automatización, scripts y carga masiva desde carpetas de imágenes.

---

## 5. Implementación del Prototipo Físico con ESP32-CAM

### 5.1 Firmware Embebido y Arquitectura Dual HTTP (Puertos 80 y 81)

El prototipo físico fue construido y validado sobre una placa **AI-Thinker ESP32-CAM** con cámara integrada **OV2640**, ejecutando el firmware dedicado [`firmware/esp32_cam_led_controller.ino`](firmware/esp32_cam_led_controller.ino) (sin dependencias externas, usando únicamente `<WiFi.h>`, `"esp_camera.h"` y `"esp_http_server.h"` del core oficial de Espressif). El proyecto incluye además `firmware/arduino_door_controller.ino` (control cableado 12V por Serial) y `firmware/esp32_wifi_led_strips.ino` (escalamiento a tiras LED / iluminación de acceso).

Para evitar que el envío continuo de video bloquee la recepción de órdenes de apertura, el firmware instancia **dos servidores `esp_http_server` independientes** en puertos y `ctrl_port` distintos:

- **Puerto `81` (`GET /stream`, `ctrl_port = 32769`)**: transmite el flujo MJPEG en vivo de la cámara OV2640 en resolución **640×480 (VGA)** aprovechando la PSRAM (`CAMERA_FB_IN_PSRAM`, doble *framebuffer*, `CAMERA_GRAB_LATEST`), con respaldo automático a **320×240 (QVGA)** en DRAM si la placa carece de PSRAM.
- **Puerto `80` (`ctrl_port = 32768`)**: atiende los endpoints de control y diagnóstico sin latencia:
  - `GET /`: página web embebida de diagnóstico con vista previa en vivo y botones de prueba.
  - `GET /health`: estado JSON (`camera_ready`, `psram`, `state`, `ip`, `stream_url`).
  - `GET /capture`: fotografía JPEG instantánea.
  - `GET /test/green` y `GET /test/blue`: pruebas manuales de 3 segundos sobre cada LED.
  - `POST /door`: recibe decisiones JSON de FaceGate AI (`ACCESS_GRANTED`, `ACCESS_DENIED`, `DOOR_LOCKED`) autenticadas mediante cabecera `Authorization: Bearer <token>` (rechazando peticiones sin token válido con HTTP `401 Unauthorized`).

### 5.2 Conectividad Red Resiliente: Hotspot `FaceGate-CAM`, Modo STA y Respaldo Serial

Para eliminar el problema recurrente en aulas y laboratorios universitarios (routers corporativos de 5 GHz incompatibles con ESP32, aislamiento de clientes Wi-Fi o firewalls institucionales), el firmware arranca por defecto en modo **Soft-AP (`USE_AP_MODE = true`)**, creando su propia red Wi-Fi dedicada de 2.4 GHz:

- **SSID**: `FaceGate-CAM` | **IP fija**: `192.168.4.1`
- **Video**: `http://192.168.4.1:81/stream` | **Webhook**: `http://192.168.4.1/door`

Opcionalmente, cambiando `USE_AP_MODE = false`, la placa opera en modo estación (**STA**) sobre un router 2.4 GHz convencional. Asimismo, mantiene un **respaldo completo por USB Serial** (`COM4`, `115200 baud`, abriendo el puerto desde Python con `dtr=False` y `rts=False` para evitar reinicios indeseados de la ESP32-CAM) aceptando los comandos `OPEN:<seg>`, `DENY`, `LOCK` y `PING`.

### 5.3 Cableado Físico Verificado en Protoboard (Mitad Izquierda)

El siguiente mapeo corresponde al prototipo físico armado y verificado en protoboard:

| Fila Protoboard | Pin ESP32-CAM | Cable / Componente | Destino en Protoboard | Función Eléctrica y Lógica |
| --- | --- | --- | --- | --- |
| **Fila 58** | `GND` | Cable **Rojo** | → **Fila 45** (Tierra común) | Referencia común `0V` (`GND`) para ambos LEDs |
| **Fila 57** | `GPIO 12` | Cable **Morado** | → **Fila 43** (`LED Verde +`) → **Fila 44** (`LED Verde -`) ↔ Resistencia → **Fila 45** (`GND`) | **Acceso Autorizado** (*Active-HIGH*, encendido durante `duration_seconds`) |
| **Fila 56** | `GPIO 13` | Cable **Gris** | → **Fila 40** (`LED Azul +`) → **Fila 41** (`LED Azul -`) ↔ Resistencia → **Fila 45** (`GND`) | **Acceso Denegado** (*Active-HIGH*, encendido durante 3 segundos) |

> **Nota técnica de ingeniería embebida (`GPIO 12`, `GPIO 13` y pines OV2640)**: En la placa AI-Thinker ESP32-CAM, el bus paralelo de la cámara OV2640 ocupa `GPIO 0, 5, 18, 19, 21, 22, 23, 25, 26, 27, 32, 34, 35, 36 y 39`. Los pines **`GPIO 12`** y **`GPIO 13`** están completamente libres de conflicto con la cámara. Adicionalmente, aunque `GPIO 12` actúa como pin de *boot strapping* (`MTDI`, que define la tensión de la memoria flash interna), al estar conectado mediante el LED Verde + resistencia limitadora hacia `GND`, permanece de forma segura en estado **`LOW`** durante el arranque, garantizando un booteo limpio a 3.3V sin bloqueos.

### 5.4 Escalamiento 1:1 a Cerradura Eléctrica Real de 12V y Seguridad Eléctrica

Gracias al diseño de los adaptadores y del firmware, pasar del prototipo con LEDs en protoboard a una **cerradura electromecánica real de 12V** (pestillo eléctrico, solenoide o electroimán) **no requiere modificar una sola línea de Python ni del dominio biométrico**. Basta reemplazar el LED Verde en `GPIO 12` por una etapa de potencia aislada:

1. **Módulo Relé Optoacoplado (3.3V/5V)**: aísla galvánicamente el pin digital del microcontrolador (20–40 mA) de la bobina de la cerradura (500 mA – 1.5 A a 12V DC).
2. **Fuente Externa Dedicada de 12V DC ($\ge$ 2A)**: alimenta exclusivamente la cerradura, nunca compartida con la línea de 5V de la ESP32-CAM.
3. **Diodo *Flyback* `1N4007` en antiparalelo sobre la cerradura**: al abrir el relé sobre una carga inductiva $L$, el cambio brusco de corriente genera un pico inverso $V_L = -L \frac{di}{dt}$ capaz de reiniciar el microcontrolador o soldar contactos. El diodo `1N4007` (cátodo a `+12V`, ánodo a `-12V`) recircula de forma segura la energía magnética.
4. **Topología Fail-Safe vs. Fail-Secure y botón de egreso**:
   - **Fail-Safe (contacto NC + electroimán 12V)**: ante corte eléctrico la puerta queda **desbloqueada**; obligatorio en rutas de evacuación y normativa contra incendios.
   - **Fail-Secure (contacto NO + pestillo/solenoide 12V)**: ante corte eléctrico permanece **bloqueada** desde el exterior; apto para depósitos o laboratorios, acompañado siempre de un medio físico autónomo de salida interior (botón `D4` en `arduino_door_controller.ino` o manija antipánico).

---

## 6. Pruebas, Validación y Resultados Experimentales

La Arquitectura Hexagonal permitió estructurar una pirámide de pruebas determinísticas con *Test Doubles* para el dominio y pruebas de integración reales sobre ONNX, SQLite, HTTP MJPEG y hardware ESP32-CAM.

### 6.1 Matriz de Resultados Verificados

| Prueba / Componente | Método de Verificación | Resultado Obtenido |
| --- | --- | --- |
| **Suite automatizada (`unittest`)** | `python -m unittest discover -s tests -v` (6 módulos de prueba) | **26/26 tests aprobados (`OK`, 0 fallos, 0 errores)** en `0.313 s` |
| **Política de acceso (`AccessPolicyEngine`)** | Umbral $\tau=0.42$, consenso de 5 frames, reinicio *Fail-Closed*, fallo de *liveness* y *cooldown* 6.0 s | **Verificado** — cero aperturas espurias ante 1–4 frames o spoof |
| **Modelos ONNX reales (YuNet + SFace)** | Carga real desde `models/` e inferencia sobre OpenCV 4.13 DNN | **Verificado** — YuNet (`0.22 MB`) + SFace (`36.90 MB`), embedding 128-D L2-normalizado con autosimilitud $= 1.0$ |
| **Decodificador HTTP MJPEG (`_HttpMjpegStream`)** | Lectura directa de trama JPEG `0xFFD8..0xFFD9` sin FFmpeg | **Verificado** — decodificación correcta de matriz RGB (`120x160x3` en prueba sintética y `640x480` VGA en ESP32-CAM) |
| **Persistencia SQLite (`data/facegate.db`)** | Alta, lectura de centroides/muestras, `toggle`, borrado en cascada y `access_logs` | **Verificado** — integridad referencial activa |
| **Prototipo físico ESP32-CAM + LEDs** | Conexión al Hotspot `FaceGate-CAM` (`192.168.4.1`), stream puerto `81`, `POST /door` puerto `80` con Bearer Token | **Verificado en vivo** — LED Verde (`GPIO 12`) encendido en acceso autorizado; LED Azul (`GPIO 13`) encendido en acceso denegado |
| **Diagnóstico integral (`python main.py doctor`)** | Verificación automática de entorno Python 3.14.4, OpenCV, ONNX, SQLite y actuador | **Estado general: `LISTO`** |

---

## 7. Consideraciones Éticas, Privacidad Biométrica y Seguridad

### 7.1 Privacidad por Diseño (*Privacy by Design*)

Los datos biométricos faciales constituyen datos personales sensibles de categoría especial: a diferencia de una contraseña, una persona no puede revocar su rostro si su plantilla se filtra. **FaceGate AI** implementa:

- **Procesamiento 100% local (*On-Premise / Edge*)**: ningún fotograma ni vector facial se transmite a servicios externos en la nube.
- **Minimización de datos**: SQLite almacena únicamente vectores numéricos de 128 dimensiones (`face_embeddings`) y no requiere conservar fotografías crudas de los usuarios.
- **Revocación y supresión inmediata**: `users toggle <id>` suspende el acceso y `users delete <id>` elimina en cascada al usuario y todos sus embeddings.
- **Advertencia sobre inversión de embeddings**: dado que la literatura demuestra reconstrucciones aproximadas a partir de vectores faciales (*model inversion*), un despliegue productivo exige cifrado en reposo de la base de datos (SQLCipher / cifrado de disco), permisos estrictos del SO y transporte HTTPS/TLS en el Webhook y Dashboard.

### 7.2 Sesgo Demográfico y Mitigación

Los informes **NIST FRVT (Part 3: Demographic Effects)** evidencian tasas diferenciales de error según tono de piel, edad y condiciones lumínicas. Para mitigar este sesgo en operación: (1) iluminación frontal uniforme para evitar subexposición en pieles oscuras, (2) enrolamiento multi-muestra diverso ($M=8$), (3) auditoría continua de puntuaciones `confidence` en `access_logs` para detectar fricciones anómalas, y (4) supervisión humana (*Human-in-the-Loop*) con apertura manual administrativa (`/api/unlock`) y salida física autónoma.

---

## 8. Conclusiones, Limitaciones y Trabajo Futuro

### 8.1 Conclusiones

**FaceGate AI** demuestra que es completamente viable construir un sistema biométrico facial moderno, auditable y físicamente operativo sobre hardware económico y CPU estándar sin depender de la nube ni de compilaciones C++ frágiles. La dupla **YuNet + SFace en ONNX** provee inferencia en tiempo real con excelente separabilidad angular en $\mathbb{R}^{128}$; la **Arquitectura Hexagonal** permitió alcanzar **26/26 pruebas exitosas** y desacoplar el núcleo de seguridad; y la implementación real sobre **AI-Thinker ESP32-CAM** con Hotspot propio, servidor dual HTTP (`80`/`81`) y lector MJPEG puro cerró la brecha completa entre la Inteligencia Artificial en software y el prototipo electrónico funcional escalable a cerraduras de 12V.

### 8.2 Limitaciones Reconocidas

- **Sensor RGB 2D**: vulnerable teóricamente ante ataques avanzados con pantallas OLED de muy alta definición o máscaras 3D realistas.
- **Iluminación extrema**: oscuridad total o contraluz severo degradan tanto la detección de YuNet como la estabilidad del embedding SFace.
- **Escalado multicámara en CPU**: óptimo para 1–2 flujos simultáneos; múltiples cámaras RTSP concurrentes requieren aceleración por GPU/NPU.

### 8.3 Trabajo Futuro

1. **Anti-Spoofing neuronal profundo**: integrar modelos ONNX dedicados como **MiniFASNet** implementando `LivenessDetectorPort`.
2. **Sensores NIR / 3D ToF**: combinar RGB con infrarrojo activo para operar en oscuridad y bloquear físicamente ataques 2D.
3. **Aceleración ONNX Runtime (CUDA / DirectML / OpenVINO)** para monitoreo simultáneo de múltiples accesos.
4. **Autenticación Multifactor (MFA)**: combinar biometría facial con RFID/NFC o PIN (verificación 1:1 en entornos de alta seguridad).
5. **Endurecimiento productivo del Dashboard y Webhook**: RBAC para operadores, HTTPS/TLS y cifrado en reposo de `facegate.db`.

---

## 9. Referencias Bibliográficas

1. **Viola, P., & Jones, M. (2001).** *Rapid Object Detection using a Boosted Cascade of Simple Features.* Proceedings of the 2001 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR 2001), Vol. 1, pp. I-511–I-518.
2. **Schroff, F., Kalenichenko, D., & Philbin, J. (2015).** *FaceNet: A Unified Embedding for Face Recognition and Clustering.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR 2015), pp. 815–823.
3. **Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019).** *ArcFace: Additive Angular Margin Loss for Deep Face Recognition.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2019), pp. 4690–4699.
4. **Zhong, Y., Deng, W., Hu, J., Zhao, D., Li, X., & Wen, D. (2021).** *SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition.* IEEE Transactions on Image Processing (TIP), Vol. 30, pp. 2587–2598.
5. **Wu, W., Peng, H., & Yu, S. (2023).** *YuNet: A Tiny Millisecond-level Face Detector.* Machine Intelligence Research (MIR), Vol. 20, pp. 656–665.
6. **ISO/IEC 30107-1:2023 & ISO/IEC 30107-3:2023.** *Information technology — Biometric presentation attack detection — Part 1: Framework; Part 3: Testing and reporting.* International Organization for Standardization (ISO).
7. **Cockburn, A. (2005).** *Hexagonal Architecture (Ports and Adapters).* Disponible en: https://alistair.cockburn.us/hexagonal-architecture/
8. **Martin, R. C. (2017).** *Clean Architecture: A Craftsman's Guide to Software Structure and Design.* Prentice Hall.
9. **OpenCV Team & OpenCV Model Zoo.** *Face Detection (YuNet) & Face Recognition (SFace) Documentation (`cv::FaceDetectorYN`, `cv::FaceRecognizerSF`).* Disponible en: https://github.com/opencv/opencv_zoo
10. **Grother, P., Ngan, M., & Hanaoka, K. (2019–2024).** *Face Recognition Vendor Test (FRVT) Part 3: Demographic Effects.* National Institute of Standards and Technology (NIST), NISTIR 8280.
