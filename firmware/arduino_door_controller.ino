/*
 * ============================================================================
 *  FaceGate AI — Controlador Electromecánico de Puerta (Arduino / ESP32)
 * ============================================================================
 *  Archivo:   firmware/arduino_door_controller.ino
 *  Proyecto:  FaceGate AI — Sistema Inteligente de Control de Acceso Biométrico
 *  Velocidad: 115200 baud (8N1, terminador de línea '\n')
 *
 *  DESCRIPCIÓN:
 *  Firmware de grado producción, 100% no bloqueante (basado en millis()),
 *  para controlar una cerradura eléctrica de 12V mediante un módulo relé
 *  optoacoplado de 5V, con retroalimentación visual/auditiva, temporizador
 *  de auto-cierre por hardware, tope máximo de apertura de seguridad y botón
 *  físico de salida de emergencia (manual override).
 *
 *  PROTOCOLO SERIAL (115200 baud, líneas terminadas en '\n'):
 *  ----------------------------------------------------------------------------
 *  Host -> MCU               | MCU -> Host       | Acción
 *  ----------------------------------------------------------------------------
 *  OPEN:<segundos>\n         | OK:OPEN\n         | Abre puerta (clamp 1..30s)
 *  LOCK\n                    | OK:LOCK\n         | Cierra puerta de inmediato
 *  DENY\n                    | OK:DENY\n         | Señal visual/sonora denegado
 *  PING\n                    | PONG\n            | Verificación de enlace vivo
 *  <comando inválido>\n      | ERR:<motivo>\n    | Reporte de error controlado
 *  ----------------------------------------------------------------------------
 *
 *  DIAGRAMA DE CABLEADO (ASCII):
 *  ============================================================================
 *
 *   [PC / Raspberry Pi]
 *     (FaceGate AI)
 *          |  USB Serial (115200 baud)
 *          v
 *   +---------------------+
 *   |   ARDUINO UNO/NANO  | (Para ESP32, reasignar pines GPIO seguros)
 *   |                     |
 *   |  5V  ---------------+---> VCC (Módulo Relé Optoacoplado 5V)
 *   |  GND ---------------+---> GND (Módulo Relé, LEDs, Buzzer, Botón)
 *   |                     |
 *   |  D7  (PIN_RELAY) ---+---> IN  (Señal de disparo del Módulo Relé)
 *   |  D8  (LED_GREEN) ---+---[220 Ω]---> (+) LED Verde  (-) ---> GND
 *   |  D9  (LED_RED)   ---+---[220 Ω]---> (+) LED Rojo   (-) ---> GND
 *   |  D10 (BUZZER)    ---+-------------> (+) Buzzer     (-) ---> GND
 *   |  D4  (EXIT_BTN)  ---+---[Botón NA]------------------------> GND
 *   +---------------------+    (Usa resistencia interna INPUT_PULLUP)
 *
 *   ETAPA DE POTENCIA (AISLADA GALVÁNICAMENTE POR EL RELÉ):
 *   (!) NUNCA alimentar la cerradura de 12V desde el pin 5V/VIN del Arduino.
 *
 *   [Fuente Externa 12V DC (>= 2A)]
 *      (+) 12V -------------------------------+---> [COM] Módulo Relé
 *                                             |
 *                                             |     [NO]* ---> (+) Cerradura 12V
 *                                             |                 (Solenoide)
 *                                             |                      |
 *                                       [1N4007]                     |
 *                                    (Diodo Flyback                  |
 *                                    cátodo [|] a +12V,              |
 *                                    ánodo a retorno)                |
 *                                             ^                      |
 *                                             |                      |
 *      (-) GND 12V ---------------------------+----------------------+
 *
 *   * NOTA DE CONEXIÓN DE CONTACTO DEL RELÉ Y DIODO FLYBACK:
 *     - El diodo 1N4007 va en ANTIPARALELO directo sobre los dos terminales
 *       de la bobina de la cerradura: cátodo (banda plateada) al terminal
 *       positivo (+) de la bobina y ánodo al terminal negativo (-).
 *       Al desenergizar la bobina inductiva, absorbe el pico de fuerza
 *       contraelectromotriz (V = L * di/dt) protegiendo contactos y MCU.
 *     - Cerradura Solenoide (Fail-Secure): usar terminales COM y NO
 *       (Normalmente Abierto). Sin energía permanece cerrada.
 *     - Electroimán (Fail-Safe / Salida de emergencia): usar COM y NC
 *       (Normalmente Cerrado). Al energizar el relé se corta el imán y abre;
 *       ante un corte eléctrico se libera automáticamente.
 *
 * ============================================================================
 */

#include <Arduino.h>

// ============================================================================
//  1. CONFIGURACIÓN DE HARDWARE Y SEGURIDAD
// ============================================================================

// Asignación de pines (Arduino Uno / Nano / Mega)
// En ESP32 se recomienda mapear por ejemplo: 26, 25, 33, 32, 27
const uint8_t PIN_RELAY       = 7;   // Salida al módulo relé optoacoplado 5V
const uint8_t PIN_LED_GREEN   = 8;   // LED indicador de acceso concedido / abierto
const uint8_t PIN_LED_RED     = 9;   // LED indicador de cerrado / acceso denegado
const uint8_t PIN_BUZZER      = 10;  // Buzzer de retroalimentación acústica
const uint8_t PIN_EXIT_BUTTON = 4;   // Botón físico interior de salida (NA a GND)

// Polaridad del módulo relé:
// - true:  módulos relé optoacoplados estándar de 5V (activan con LOW)
// - false: relés o módulos MOSFET que activan con HIGH
const bool RELAY_ACTIVE_LOW = true;

// Tipo de buzzer:
// - true:  buzzer pasivo (genera frecuencias distintas con tone())
// - false: buzzer activo (se enciende/apaga con digitalWrite())
const bool PASSIVE_BUZZER = true;

// Parámetros de comunicación y seguridad por hardware
const unsigned long SERIAL_BAUD_RATE       = 115200UL;
const uint16_t      MIN_OPEN_SECONDS       = 1U;
const uint16_t      MAX_OPEN_SECONDS       = 30U;   // Tope rígido anti-bloqueo
const uint16_t      EXIT_BTN_OPEN_SECONDS  = 5U;    // Tiempo al pulsar botón interno
const unsigned long BUTTON_DEBOUNCE_MS     = 50UL;  // Antirrebote del botón físico
const unsigned long DENY_FEEDBACK_MS       = 1200UL;// Duración alerta visual denegado
const unsigned long DENY_BLINK_INTERVAL_MS = 150UL; // Frecuencia parpadeo LED rojo

// Buffer de recepción serial (sin usar la clase String para evitar fragmentación)
const size_t CMD_BUFFER_SIZE = 64U;

// ============================================================================
//  2. TIPOS DE ESTADO Y ESTRUCTURAS NO BLOQUEANTES
// ============================================================================

enum DoorState : uint8_t {
  DOOR_LOCKED = 0,
  DOOR_UNLOCKED = 1
};

enum BuzzerPattern : uint8_t {
  BUZZ_NONE = 0,
  BUZZ_GRANTED = 1,
  BUZZ_DENIED = 2,
  BUZZ_EXIT_BUTTON = 3
};

struct BuzzerStep {
  uint16_t freqHz;       // 0 = silencio
  uint16_t durationMs;
};

// Secuencias acústicas no bloqueantes
const BuzzerStep PATTERN_GRANTED[] = {
  { 1800, 90 },
  { 0,    50 },
  { 2400, 140 }
};

const BuzzerStep PATTERN_DENIED[] = {
  { 420, 180 },
  { 0,   80 },
  { 420, 180 },
  { 0,   80 },
  { 320, 260 }
};

const BuzzerStep PATTERN_EXIT_BTN[] = {
  { 2000, 120 }
};

// ============================================================================
//  3. VARIABLES GLOBALES DE ESTADO
// ============================================================================

// Estado principal de la puerta
DoorState     currentDoorState   = DOOR_LOCKED;
unsigned long unlockStartMs      = 0UL;
unsigned long unlockDurationMs   = 0UL;

// Estado de alerta visual por acceso denegado (parpadeo LED rojo)
bool          denyAlertActive    = false;
unsigned long denyAlertStartMs   = 0UL;
unsigned long denyLastBlinkMs    = 0UL;
bool          denyLedToggle      = true;

// Estado del reproductor acústico no bloqueante
BuzzerPattern activeBuzzPattern  = BUZZ_NONE;
uint8_t       buzzStepIndex      = 0U;
unsigned long buzzStepStartMs    = 0UL;

// Estado del botón físico de salida (con antirrebote no bloqueante)
bool          lastBtnReading     = HIGH;
bool          stableBtnState     = HIGH;
unsigned long lastBtnDebounceMs  = 0UL;

// Buffer de recepción de línea serial
char          cmdBuffer[CMD_BUFFER_SIZE];
size_t        cmdLength          = 0U;
bool          cmdOverflow        = false;

// ============================================================================
//  4. FUNCIONES DE CONTROL DE HARDWARE (BAJO NIVEL)
// ============================================================================

void setRelayEnergized(bool energized) {
  if (RELAY_ACTIVE_LOW) {
    digitalWrite(PIN_RELAY, energized ? LOW : HIGH);
  } else {
    digitalWrite(PIN_RELAY, energized ? HIGH : LOW);
  }
}

void setBuzzerOutput(uint16_t freqHz) {
  if (freqHz == 0U) {
    if (PASSIVE_BUZZER) {
      noTone(PIN_BUZZER);
    }
    digitalWrite(PIN_BUZZER, LOW);
    return;
  }

  if (PASSIVE_BUZZER) {
    tone(PIN_BUZZER, freqHz);
  } else {
    digitalWrite(PIN_BUZZER, HIGH);
  }
}

void startBuzzerPattern(BuzzerPattern pattern) {
  activeBuzzPattern = pattern;
  buzzStepIndex     = 0U;
  buzzStepStartMs   = millis();

  const BuzzerStep* steps = nullptr;
  if (pattern == BUZZ_GRANTED) {
    steps = PATTERN_GRANTED;
  } else if (pattern == BUZZ_DENIED) {
    steps = PATTERN_DENIED;
  } else if (pattern == BUZZ_EXIT_BUTTON) {
    steps = PATTERN_EXIT_BTN;
  }

  if (steps != nullptr) {
    setBuzzerOutput(steps[0].freqHz);
  } else {
    setBuzzerOutput(0U);
  }
}

void updateBuzzer(unsigned long now) {
  if (activeBuzzPattern == BUZZ_NONE) {
    return;
  }

  const BuzzerStep* steps = nullptr;
  uint8_t totalSteps = 0U;

  switch (activeBuzzPattern) {
    case BUZZ_GRANTED:
      steps = PATTERN_GRANTED;
      totalSteps = sizeof(PATTERN_GRANTED) / sizeof(PATTERN_GRANTED[0]);
      break;
    case BUZZ_DENIED:
      steps = PATTERN_DENIED;
      totalSteps = sizeof(PATTERN_DENIED) / sizeof(PATTERN_DENIED[0]);
      break;
    case BUZZ_EXIT_BUTTON:
      steps = PATTERN_EXIT_BTN;
      totalSteps = sizeof(PATTERN_EXIT_BTN) / sizeof(PATTERN_EXIT_BTN[0]);
      break;
    default:
      activeBuzzPattern = BUZZ_NONE;
      setBuzzerOutput(0U);
      return;
  }

  // Resta sin signo segura frente al desbordamiento de millis() (~49.7 días)
  if ((now - buzzStepStartMs) >= static_cast<unsigned long>(steps[buzzStepIndex].durationMs)) {
    buzzStepIndex++;
    if (buzzStepIndex >= totalSteps) {
      activeBuzzPattern = BUZZ_NONE;
      setBuzzerOutput(0U);
    } else {
      buzzStepStartMs = now;
      setBuzzerOutput(steps[buzzStepIndex].freqHz);
    }
  }
}

// ============================================================================
//  5. LÓGICA DE CONTROL DE PUERTA (ESTADOS Y TEMPORIZADORES)
// ============================================================================

void lockDoor() {
  currentDoorState = DOOR_LOCKED;
  unlockDurationMs = 0UL;
  setRelayEnergized(false);

  digitalWrite(PIN_LED_GREEN, LOW);
  digitalWrite(PIN_LED_RED, HIGH);
}

void unlockDoor(uint16_t seconds, BuzzerPattern pattern) {
  // Clampea la duración al rango de seguridad de hardware [1..30] segundos
  if (seconds < MIN_OPEN_SECONDS) {
    seconds = MIN_OPEN_SECONDS;
  } else if (seconds > MAX_OPEN_SECONDS) {
    seconds = MAX_OPEN_SECONDS;
  }

  denyAlertActive  = false;
  currentDoorState = DOOR_UNLOCKED;
  unlockStartMs    = millis();
  unlockDurationMs = static_cast<unsigned long>(seconds) * 1000UL;

  setRelayEnergized(true);
  digitalWrite(PIN_LED_GREEN, HIGH);
  digitalWrite(PIN_LED_RED, LOW);

  startBuzzerPattern(pattern);
}

void triggerDenyFeedback() {
  // En estado denegado se mantiene la seguridad (cerrado) y se dispara alerta
  if (currentDoorState == DOOR_UNLOCKED) {
    lockDoor();
  }

  denyAlertActive  = true;
  denyAlertStartMs = millis();
  denyLastBlinkMs  = denyAlertStartMs;
  denyLedToggle    = false;

  digitalWrite(PIN_LED_GREEN, LOW);
  digitalWrite(PIN_LED_RED, LOW);

  startBuzzerPattern(BUZZ_DENIED);
}

void updateDoorTimers(unsigned long now) {
  // Auto-cierre por hardware una vez cumplido el tiempo de apertura
  if (currentDoorState == DOOR_UNLOCKED) {
    if ((now - unlockStartMs) >= unlockDurationMs) {
      lockDoor();
    }
  }

  // Parpadeo no bloqueante del LED rojo durante alerta de acceso denegado
  if (denyAlertActive) {
    if ((now - denyAlertStartMs) >= DENY_FEEDBACK_MS) {
      denyAlertActive = false;
      if (currentDoorState == DOOR_LOCKED) {
        digitalWrite(PIN_LED_RED, HIGH);
      }
    } else if ((now - denyLastBlinkMs) >= DENY_BLINK_INTERVAL_MS) {
      denyLastBlinkMs = now;
      denyLedToggle   = !denyLedToggle;
      digitalWrite(PIN_LED_RED, denyLedToggle ? HIGH : LOW);
    }
  }
}

// ============================================================================
//  6. BOTÓN FÍSICO DE SALIDA MANUAL (MANUAL OVERRIDE)
// ============================================================================

void pollExitButton(unsigned long now) {
  bool reading = digitalRead(PIN_EXIT_BUTTON);

  if (reading != lastBtnReading) {
    lastBtnDebounceMs = now;
    lastBtnReading    = reading;
  }

  if ((now - lastBtnDebounceMs) >= BUTTON_DEBOUNCE_MS) {
    if (reading != stableBtnState) {
      stableBtnState = reading;
      // Flanco descendente (INPUT_PULLUP: LOW = botón presionado)
      if (stableBtnState == LOW) {
        unlockDoor(EXIT_BTN_OPEN_SECONDS, BUZZ_EXIT_BUTTON);
      }
    }
  }
}

// ============================================================================
//  7. PARSER DE COMANDOS SERIALES (PROTOCOLO FACEGATE AI)
// ============================================================================

bool parsePositiveUInt(const char* text, uint16_t* outValue) {
  if (text == nullptr || *text == '\0') {
    return false;
  }

  unsigned long accum = 0UL;
  const char* p = text;

  while (*p != '\0') {
    if (*p < '0' || *p > '9') {
      return false;
    }
    accum = (accum * 10UL) + static_cast<unsigned long>(*p - '0');
    if (accum > 65535UL) {
      accum = 65535UL;
    }
    p++;
  }

  if (accum == 0UL) {
    return false;
  }

  *outValue = static_cast<uint16_t>(accum);
  return true;
}

void processSerialCommand(char* line) {
  // Recortar espacios iniciales y finales
  while (*line == ' ' || *line == '\t') {
    line++;
  }
  size_t len = strlen(line);
  while (len > 0U && (line[len - 1U] == ' ' || line[len - 1U] == '\t')) {
    line[len - 1U] = '\0';
    len--;
  }

  if (len == 0U) {
    return;
  }

  // Comando: PING
  if (strcmp(line, "PING") == 0) {
    Serial.println(F("PONG"));
    return;
  }

  // Comando: LOCK
  if (strcmp(line, "LOCK") == 0) {
    denyAlertActive = false;
    lockDoor();
    Serial.println(F("OK:LOCK"));
    return;
  }

  // Comando: DENY
  if (strcmp(line, "DENY") == 0) {
    triggerDenyFeedback();
    Serial.println(F("OK:DENY"));
    return;
  }

  // Comando: OPEN:<segundos>
  if (strncmp(line, "OPEN:", 5) == 0) {
    const char* arg = line + 5;
    uint16_t requestedSeconds = 0U;
    if (!parsePositiveUInt(arg, &requestedSeconds)) {
      Serial.println(F("ERR:INVALID_DURATION"));
      return;
    }

    unlockDoor(requestedSeconds, BUZZ_GRANTED);
    Serial.println(F("OK:OPEN"));
    return;
  }

  // Cualquier otro comando no reconocido
  Serial.println(F("ERR:UNKNOWN_CMD"));
}

void pollSerialCommands() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());

    // Ignorar retorno de carro '\r' (compatibilidad CRLF de Windows)
    if (c == '\r') {
      continue;
    }

    if (c == '\n') {
      if (cmdOverflow) {
        cmdOverflow = false;
        cmdLength   = 0U;
        Serial.println(F("ERR:BUFFER_OVERFLOW"));
      } else {
        cmdBuffer[cmdLength] = '\0';
        processSerialCommand(cmdBuffer);
        cmdLength = 0U;
      }
      continue;
    }

    if (cmdLength < (CMD_BUFFER_SIZE - 1U)) {
      cmdBuffer[cmdLength++] = c;
    } else {
      cmdOverflow = true;
    }
  }
}

// ============================================================================
//  8. INICIALIZACIÓN (FAILSAFE) Y BUCLE PRINCIPAL NO BLOQUEANTE
// ============================================================================

void setup() {
  // PRE-CONFIGURAR el nivel seguro del pin del relé ANTES de pasarlo a OUTPUT
  // para evitar un disparo espurio ("glitch") al energizar el microcontrolador.
  setRelayEnergized(false);
  pinMode(PIN_RELAY, OUTPUT);

  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_EXIT_BUTTON, INPUT_PULLUP);

  // Arranque Failsafe garantizado: puerta cerrada, LED rojo encendido
  setBuzzerOutput(0U);
  lockDoor();

  Serial.begin(SERIAL_BAUD_RATE);
}

void loop() {
  unsigned long now = millis();

  pollSerialCommands();
  pollExitButton(now);
  updateDoorTimers(now);
  updateBuzzer(now);
}
