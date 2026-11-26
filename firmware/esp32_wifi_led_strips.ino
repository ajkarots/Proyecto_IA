/*
 * ============================================================================
 *  FaceGate AI — Controlador Wi-Fi de 2 Tiras LED 12V (ESP32 + Relé 2 Canales)
 * ============================================================================
 *  Archivo:   firmware/esp32_wifi_led_strips.ino
 *  Proyecto:  FaceGate AI — Sistema Inteligente de Control de Acceso Biométrico
 *  Placa:     ESP32 DevKit V1 (30 o 38 pines)
 *  Librerías: SOLO nativas del core ESP32 en Arduino IDE (WiFi.h, WebServer.h)
 *
 *  DESCRIPCIÓN:
 *  Recibe eventos HTTP POST JSON enviados por FaceGate AI (webhook_actuator.py)
 *  a través de Wi-Fi local y acciona un módulo relé de 2 canales:
 *    - Canal 1 (GPIO 26): Tira LED VERDE 12V -> Se enciende si está AUTORIZADO
 *      (equivalente eléctrico exacto al disparo de una cerradura real de 12V).
 *    - Canal 2 (GPIO 27): Tira LED ROJA  12V -> Se enciende si NO está autorizado
 *      (ACCESS_DENIED / intento no reconocido o spoof).
 *
 *  ENDPOINTS HTTP:
 *    - POST /door   -> Recibe JSON de WebhookDoorActuator con Header:
 *                      Authorization: Bearer <API_TOKEN>
 *                      Eventos: ACCESS_GRANTED | ACCESS_DENIED | DOOR_LOCKED
 *    - GET  /health -> Verificación rápida desde el navegador (sin token)
 *
 *  DIAGRAMA DE CABLEADO (ASCII):
 *  ============================================================================
 *
 *   [Cargador USB 5V] ---> Puerto USB del ESP32
 *   (Opcional: usar regulador Buck LM2596 de 12V a 5V al pin VIN y GND)
 *
 *   +-----------------------+             +----------------------------+
 *   |     ESP32 DevKit      |             | MÓDULO RELÉ 2 CANALES (5V) |
 *   |                       |             | (optoacoplado H/L trigger) |
 *   |  VIN (5V del USB) ----+------------>| VCC                        |
 *   |  GND -----------------+------------>| GND                        |
 *   |  GPIO 26 -------------+------------>| IN1 (Canal 1 - Tira VERDE) |
 *   |  GPIO 27 -------------+------------>| IN2 (Canal 2 - Tira ROJA)  |
 *   +-----------------------+             +----------------------------+
 *
 *   ETAPA DE POTENCIA 12V (AISLADA DEL ESP32 POR LOS RELÉS):
 *   (!) NUNCA conectar tiras LED de 12V directo a los pines GPIO del ESP32.
 *
 *   [Fuente Externa 12V DC (>= 2A)]
 *      (+) 12V ──┬──► [COM1] Relé Canal 1 ──► [NO1] ──► (+) Tira LED VERDE 12V
 *                │                                          (-) Tira VERDE ──┐
 *                │                                                           │
 *                └──► [COM2] Relé Canal 2 ──► [NO2] ──► (+) Tira LED ROJA  12V
 *                                                           (-) Tira ROJA  ──┤
 *      (-) GND 12V ◄─────────────────────────────────────────────────────────┘
 *
 *   NOTA:
 *   El día de mañana podés desconectar la Tira LED VERDE de [NO1] y conectar
 *   exactamente ahí una cerradura eléctrica de 12V (con su diodo 1N4007)
 *   sin cambiar UNA SOLA LÍNEA de este firmware ni del código Python.
 * ============================================================================
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>

// ============================================================================
//  1. CONFIGURACIÓN DE RED Y SEGURIDAD (EDITAR CON TUS DATOS)
// ============================================================================

const char* WIFI_SSID     = "TU_RED_WIFI";
const char* WIFI_PASSWORD = "TU_PASSWORD_WIFI";

// Debe coincidir exactamente con `actuator.webhook_token` en config.yaml
const char* API_TOKEN     = "mi-clave-secreta-2026";

// Opcional: activar IP fija para que el router no cambie la dirección del ESP32
const bool USE_STATIC_IP = false;
IPAddress LOCAL_IP(192, 168, 1, 50);
IPAddress GATEWAY(192, 168, 1, 1);
IPAddress SUBNET(255, 255, 255, 0);

const uint16_t HTTP_PORT = 80;

// ============================================================================
//  2. CONFIGURACIÓN DE PINES Y COMPORTAMIENTO DE LAS TIRAS LED
// ============================================================================

// Pines seguros del ESP32 (no son strapping pins ni interfieren con el boot)
const uint8_t PIN_RELAY_GREEN = 26;   // Canal 1 -> Tira LED VERDE (Autorizado)
const uint8_t PIN_RELAY_RED   = 27;   // Canal 2 -> Tira LED ROJA  (No autorizado)

// Polaridad del módulo relé:
// - true:  módulos relé optoacoplados estándar (se encienden con LOW)
// - false: módulos configurados con jumper en HIGH trigger o MOSFETs
const bool RELAY_ACTIVE_LOW = true;

// Modo visual de la tira ROJA en reposo:
// - false: ambas tiras apagadas en espera; verde al autorizar, roja al denegar
// - true:  tira roja encendida permanentemente mientras esté "cerrado/en espera"
const bool RED_ON_IDLE = false;

// Tiempos de seguridad (no bloqueantes con millis())
const uint32_t DEFAULT_GRANTED_MS = 4000UL;   // 4 s por defecto si no llega duración
const uint32_t MAX_GRANTED_MS     = 30000UL;  // Tope máximo de seguridad: 30 s
const uint32_t DENIED_DURATION_MS = 3000UL;   // 3 s encendida la tira roja al denegar

// ============================================================================
//  3. ESTADO INTERNO
// ============================================================================

WebServer server(HTTP_PORT);

enum StripState {
  STATE_IDLE,
  STATE_GRANTED,
  STATE_DENIED
};

StripState currentState = STATE_IDLE;
unsigned long stateStartMs = 0;
unsigned long stateDurationMs = 0;

// ============================================================================
//  4. FUNCIONES AUXILIARES DE HARDWARE
// ============================================================================

void setRelay(uint8_t pin, bool turnOn) {
  if (RELAY_ACTIVE_LOW) {
    digitalWrite(pin, turnOn ? LOW : HIGH);
  } else {
    digitalWrite(pin, turnOn ? HIGH : LOW);
  }
}

void applyIdleState() {
  currentState = STATE_IDLE;
  stateDurationMs = 0;
  setRelay(PIN_RELAY_GREEN, false);
  setRelay(PIN_RELAY_RED, RED_ON_IDLE);
  Serial.println("[LED] Estado -> REPOSO");
}

void activateGranted(uint32_t durationMs) {
  if (durationMs < 1000UL) durationMs = 1000UL;
  if (durationMs > MAX_GRANTED_MS) durationMs = MAX_GRANTED_MS;

  currentState = STATE_GRANTED;
  stateStartMs = millis();
  stateDurationMs = durationMs;

  setRelay(PIN_RELAY_RED, false);
  setRelay(PIN_RELAY_GREEN, true);
  Serial.printf("[LED] AUTORIZADO -> Tira VERDE encendida por %lu ms\n", durationMs);
}

void activateDenied() {
  currentState = STATE_DENIED;
  stateStartMs = millis();
  stateDurationMs = DENIED_DURATION_MS;

  setRelay(PIN_RELAY_GREEN, false);
  setRelay(PIN_RELAY_RED, true);
  Serial.printf("[LED] DENEGADO -> Tira ROJA encendida por %lu ms\n", DENIED_DURATION_MS);
}

// ============================================================================
//  5. PARSEO LIVIANO DE JSON Y AUTENTICACIÓN BEARER (SIN LIBRERÍAS EXTRA)
// ============================================================================

bool isAuthorizedRequest() {
  if (strlen(API_TOKEN) == 0) {
    return true;
  }
  if (!server.hasHeader("Authorization")) {
    return false;
  }
  String authHeader = server.header("Authorization");
  String expected = String("Bearer ") + String(API_TOKEN);
  return authHeader == expected;
}

float extractJsonNumber(const String& body, const char* key, float fallback) {
  String pattern = String("\"") + key + "\"";
  int keyPos = body.indexOf(pattern);
  if (keyPos < 0) return fallback;

  int colonPos = body.indexOf(':', keyPos + pattern.length());
  if (colonPos < 0) return fallback;

  int start = colonPos + 1;
  while (start < (int)body.length() && (body[start] == ' ' || body[start] == '\t')) {
    start++;
  }
  int end = start;
  while (end < (int)body.length() &&
         (isDigit(body[end]) || body[end] == '.' || body[end] == '-')) {
    end++;
  }
  if (end <= start) return fallback;
  return body.substring(start, end).toFloat();
}

// ============================================================================
//  6. HANDLERS HTTP
// ============================================================================

void handleHealth() {
  String stateName = (currentState == STATE_GRANTED) ? "GRANTED"
                   : (currentState == STATE_DENIED)  ? "DENIED"
                                                     : "IDLE";
  String json = "{";
  json += "\"status\":\"ok\",";
  json += "\"state\":\"" + stateName + "\",";
  json += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"uptime_seconds\":" + String(millis() / 1000UL);
  json += "}";
  server.send(200, "application/json", json);
}

void handleDoorEvent() {
  if (!isAuthorizedRequest()) {
    Serial.println("[HTTP] Rechazado (401): Token Bearer inválido o ausente.");
    server.send(401, "application/json", "{\"error\":\"unauthorized\"}");
    return;
  }

  String body = server.arg("plain");
  Serial.println("[HTTP] Payload recibido: " + body);

  if (body.indexOf("\"ACCESS_GRANTED\"") >= 0) {
    float secs = extractJsonNumber(body, "duration_seconds", DEFAULT_GRANTED_MS / 1000.0f);
    uint32_t ms = (uint32_t)(secs * 1000.0f);
    if (ms == 0) ms = DEFAULT_GRANTED_MS;
    activateGranted(ms);
    server.send(200, "application/json", "{\"ok\":true,\"action\":\"GREEN_ON\"}");
    return;
  }

  if (body.indexOf("\"ACCESS_DENIED\"") >= 0) {
    activateDenied();
    server.send(200, "application/json", "{\"ok\":true,\"action\":\"RED_ON\"}");
    return;
  }

  if (body.indexOf("\"DOOR_LOCKED\"") >= 0) {
    applyIdleState();
    server.send(200, "application/json", "{\"ok\":true,\"action\":\"IDLE\"}");
    return;
  }

  server.send(400, "application/json", "{\"error\":\"unknown_event\"}");
}

// ============================================================================
//  7. SETUP Y LOOP NO BLOQUEANTE
// ============================================================================

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  if (USE_STATIC_IP) {
    WiFi.config(LOCAL_IP, GATEWAY, SUBNET);
  }
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("[WIFI] Conectando a %s", WIFI_SSID);

  unsigned long startAttempt = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - startAttempt) < 15000UL) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("[WIFI] Conectado!");
    Serial.print("[WIFI] URL para config.yaml -> http://");
    Serial.print(WiFi.localIP());
    Serial.println("/door");
  } else {
    Serial.println("[WIFI] No se pudo conectar aún; reintentará en loop().");
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);

  // Pre-configurar estado APAGADO antes de pinMode(OUTPUT) para evitar glitches
  setRelay(PIN_RELAY_GREEN, false);
  setRelay(PIN_RELAY_RED, RED_ON_IDLE);
  pinMode(PIN_RELAY_GREEN, OUTPUT);
  pinMode(PIN_RELAY_RED, OUTPUT);
  applyIdleState();

  connectWiFi();

  // Indicar al WebServer que capture el header Authorization
  const char* headerKeys[] = {"Authorization"};
  server.collectHeaders(headerKeys, 1);

  server.on("/health", HTTP_GET, handleHealth);
  server.on("/door", HTTP_POST, handleDoorEvent);
  server.begin();

  Serial.println("[HTTP] Servidor FaceGate ESP32 listo en puerto 80.");
}

void loop() {
  server.handleClient();

  // Auto-apagado no bloqueante de la tira activa
  if (currentState != STATE_IDLE && stateDurationMs > 0) {
    if ((unsigned long)(millis() - stateStartMs) >= stateDurationMs) {
      applyIdleState();
    }
  }

  // Reconexión automática si el Wi-Fi se cae
  static unsigned long lastReconnectCheck = 0;
  if (WiFi.status() != WL_CONNECTED && (millis() - lastReconnectCheck) >= 10000UL) {
    lastReconnectCheck = millis();
    Serial.println("[WIFI] Desconectado. Reintentando...");
    WiFi.reconnect();
  }
}
