/*
 * ============================================================================
 *  FaceGate AI — Nodo Completo ESP32-CAM (Cámara OV2640 + LEDs Verde/Azul)
 * ============================================================================
 *  Archivo:   firmware/esp32_cam_led_controller.ino
 *  Placa IDE: AI Thinker ESP32-CAM
 *  Librerías: SOLO nativas del core ESP32 (<WiFi.h>, "esp_camera.h",
 *             "esp_http_server.h") — cero librerías externas.
 *
 *  QUÉ HACE ESTE FIRMWARE (TODO EN UNO):
 *  1. Transmite video en vivo desde la cámara OV2640 de la ESP32-CAM por Wi-Fi
 *     (stream MJPEG en puerto 81: http://192.168.4.1:81/stream) para que
 *     FaceGate AI use LA CÁMARA DE LA ESP32-CAM en vez de la webcam de tu PC.
 *  2. Recibe decisiones de acceso por HTTP (puerto 80: POST /door) Y también
 *     acepta respaldo por USB Serial (OPEN:<seg>, DENY, LOCK, PING).
 *  3. Controla tus dos LEDs de la protoboard (sin conflictos con pines de cámara):
 *     - GPIO 12 (Cable Morado) -> LED VERDE (Acceso AUTORIZADO)
 *     - GPIO 13 (Cable Gris)   -> LED AZUL  (Acceso DENEGADO)
 *
 *  MODO WI-FI POR DEFECTO (HOTSPOT PROPIO — CERO ROUTER, CERO PROBLEMA 5 GHz):
 *  - `USE_AP_MODE = true`: la ESP32-CAM crea su propia red Wi-Fi 2.4 GHz:
 *      Red:   FaceGate-CAM
 *      Clave: 12345678
 *      IP:    192.168.4.1 (SIEMPRE fija)
 *    Solo conectás tu PC a "FaceGate-CAM" y listo (funciona en cualquier aula).
 *  - Si preferís conectarla a tu router Wi-Fi 2.4 GHz, poné `USE_AP_MODE = false`
 *    y completá `WIFI_SSID` y `WIFI_PASSWORD`.
 *
 *  ENDPOINTS HTTP:
 *    - http://192.168.4.1:81/stream  -> Video en vivo MJPEG para OpenCV/navegador
 *    - http://192.168.4.1/health     -> Estado JSON de cámara y LEDs
 *    - http://192.168.4.1/capture    -> Foto JPEG instantánea
 *    - http://192.168.4.1/test/green -> Prueba manual LED Verde (3s)
 *    - http://192.168.4.1/test/blue  -> Prueba manual LED Azul  (3s)
 *    - POST http://192.168.4.1/door  -> Webhook FaceGate AI (Bearer Token)
 *
 * ============================================================================
 */

#include <Arduino.h>
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"

// ============================================================================
//  1. CONFIGURACIÓN WI-FI Y TOKEN
// ============================================================================

// true  = La ESP32-CAM crea su propio Wi-Fi "FaceGate-CAM" (IP fija 192.168.4.1)
// false = Se conecta a un router Wi-Fi 2.4 GHz existente
const bool  USE_AP_MODE   = true;

// Credenciales del Hotspot propio (cuando USE_AP_MODE = true)

const char* AP_SSID       = "FaceGate-CAM";
const char* AP_PASSWORD   = "12345678";

// Credenciales de tu router 2.4 GHz (solo si USE_AP_MODE = false)
const char* WIFI_SSID     = "TU_RED_WIFI_2_4GHZ";
const char* WIFI_PASSWORD = "TU_CLAVE_WIFI";

// Debe coincidir con `actuator.webhook_token` en config.yaml
// (Dejalo vacío "" si no querés exigir token en pruebas locales)
const char* API_TOKEN     = "mi-clave-secreta-2026";

// ============================================================================
//  2. PINES DE TU PROTOBOARD Y DE LA CÁMARA AI-THINKER ESP32-CAM
// ============================================================================

// Tus LEDs en protoboard (NINGUNO choca con la cámara OV2640)
const uint8_t PIN_LED_GREEN  = 12;  // Fila 57 -> Cable Morado -> LED Verde (+)
const uint8_t PIN_LED_BLUE   = 13;  // Fila 56 -> Cable Gris   -> LED Azul  (+)
const uint8_t PIN_LED_STATUS = 33;  // LED rojo trasero integrado (activo LOW)
const uint8_t PIN_FLASH_LED  = 4;   // Flash blanco integrado (apagado)

// Pines internos de la cámara OV2640 en placa AI-Thinker ESP32-CAM
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// Comportamiento de LEDs
const bool BLUE_ALWAYS_ON_IN_IDLE = false;
const bool RUN_STARTUP_LED_TEST   = true;

const uint16_t      MIN_GRANTED_SECONDS     = 1U;
const uint16_t      MAX_GRANTED_SECONDS     = 30U;
const uint16_t      DEFAULT_GRANTED_SEC     = 4U;
const unsigned long DENIED_DURATION_MS      = 3000UL;
const unsigned long WIFI_CONNECT_TIMEOUT_MS = 12000UL;

// ============================================================================
//  3. ESTADO COMPARTIDO ENTRE TAREAS HTTP Y LOOP
// ============================================================================

enum AccessVisualState : uint8_t {
  STATE_IDLE = 0,
  STATE_GRANTED,
  STATE_DENIED
};

volatile AccessVisualState currentState = STATE_IDLE;
volatile unsigned long stateStartedAtMs = 0UL;
volatile unsigned long stateDurationMs  = 0UL;
bool cameraReady                        = false;
esp_err_t lastCameraErr                 = ESP_OK;
String deviceIpStr                      = "0.0.0.0";

httpd_handle_t controlHttpd = nullptr;
httpd_handle_t streamHttpd  = nullptr;

char serialBuf[64];
size_t serialLen = 0;

// ============================================================================
//  4. CONTROL DE LEDS
// ============================================================================

static inline void setGreenLed(bool on) {
  digitalWrite(PIN_LED_GREEN, on ? HIGH : LOW);
}

static inline void setBlueLed(bool on) {
  digitalWrite(PIN_LED_BLUE, on ? HIGH : LOW);
}

static inline void setStatusLed(bool on) {
  digitalWrite(PIN_LED_STATUS, on ? LOW : HIGH);
}

void applyIdleState() {
  currentState    = STATE_IDLE;
  stateDurationMs = 0UL;
  setGreenLed(false);
  setBlueLed(BLUE_ALWAYS_ON_IN_IDLE);
}

void applyGrantedState(uint16_t durationSec, const String& person) {
  uint16_t safeSec = durationSec;
  if (safeSec < MIN_GRANTED_SECONDS) safeSec = MIN_GRANTED_SECONDS;
  if (safeSec > MAX_GRANTED_SECONDS) safeSec = MAX_GRANTED_SECONDS;

  currentState     = STATE_GRANTED;
  stateStartedAtMs = millis();
  stateDurationMs  = static_cast<unsigned long>(safeSec) * 1000UL;

  setBlueLed(false);
  setGreenLed(true);

  Serial.print("[AUTORIZADO] LED VERDE ON por ");
  Serial.print(safeSec);
  Serial.print("s | Persona: ");
  Serial.println(person);
}

void applyDeniedState(const String& person) {
  currentState     = STATE_DENIED;
  stateStartedAtMs = millis();
  stateDurationMs  = DENIED_DURATION_MS;

  setGreenLed(false);
  setBlueLed(true);

  Serial.print("[DENEGADO] LED AZUL ON por ");
  Serial.print(DENIED_DURATION_MS / 1000UL);
  Serial.print("s | Persona: ");
  Serial.println(person);
}

const char* stateToString(AccessVisualState s) {
  switch (s) {
    case STATE_GRANTED: return "GRANTED";
    case STATE_DENIED:  return "DENIED";
    default:            return "IDLE";
  }
}

// ============================================================================
//  5. INICIALIZACIÓN DE CÁMARA OV2640
// ============================================================================

bool initCamera() {
  // CRITICO: inicializar en cero (= {}) para evitar basura de stack en fb_location / grab_mode
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;  // 640x480 ideal para YuNet + SFace
    config.jpeg_quality = 12;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.grab_mode    = CAMERA_GRAB_LATEST;
  } else {
    config.frame_size   = FRAMESIZE_QVGA; // 320x240 respaldo sin PSRAM
    config.jpeg_quality = 14;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }

  lastCameraErr = esp_camera_init(&config);
  if (lastCameraErr != ESP_OK) {
    Serial.printf("[ERROR CAMARA] esp_camera_init fallo con codigo 0x%x\n", lastCameraErr);
    Serial.println("Revisá: 1) Cable flex de cámara firme  2) En Arduino IDE: PSRAM Enabled.");
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_brightness(s, 1);
    s->set_contrast(s, 1);
  }
  Serial.println("[OK] Cámara OV2640 inicializada correctamente.");
  return true;
}

// ============================================================================
//  6. PARSEO JSON LIVIANO Y VALIDACIÓN BEARER TOKEN
// ============================================================================

bool checkBearerToken(httpd_req_t* req) {
  if (strlen(API_TOKEN) == 0) {
    return true;
  }
  size_t hdrLen = httpd_req_get_hdr_value_len(req, "Authorization");
  if (hdrLen == 0 || hdrLen > 160) {
    return false;
  }
  char hdrBuf[164];
  if (httpd_req_get_hdr_value_str(req, "Authorization", hdrBuf, sizeof(hdrBuf)) != ESP_OK) {
    return false;
  }
  String expected = String("Bearer ") + API_TOKEN;
  return expected.equals(String(hdrBuf));
}

String extractJsonString(const String& body, const String& key, const String& fallback) {
  String pattern = "\"" + key + "\"";
  int keyPos = body.indexOf(pattern);
  if (keyPos < 0) return fallback;
  int colonPos = body.indexOf(':', keyPos + pattern.length());
  if (colonPos < 0) return fallback;
  int firstQuote = body.indexOf('"', colonPos + 1);
  if (firstQuote < 0) return fallback;
  int secondQuote = body.indexOf('"', firstQuote + 1);
  if (secondQuote < 0) return fallback;
  return body.substring(firstQuote + 1, secondQuote);
}

uint16_t extractJsonDuration(const String& body, uint16_t fallback) {
  String pattern = "\"duration_seconds\"";
  int keyPos = body.indexOf(pattern);
  if (keyPos < 0) return fallback;
  int colonPos = body.indexOf(':', keyPos + pattern.length());
  if (colonPos < 0) return fallback;
  int start = colonPos + 1;
  while (start < static_cast<int>(body.length()) &&
         (body[start] == ' ' || body[start] == '\t' || body[start] == '"')) {
    start++;
  }
  float parsed = body.substring(start).toFloat();
  if (parsed <= 0.0f) return fallback;
  return static_cast<uint16_t>(parsed + 0.5f);
}

// ============================================================================
//  7. SERVIDOR HTTP DE CONTROL (PUERTO 80) Y STREAM MJPEG (PUERTO 81)
// ============================================================================

static esp_err_t rootHandler(httpd_req_t* req) {
  char errHex[16];
  snprintf(errHex, sizeof(errHex), "0x%x", static_cast<unsigned int>(lastCameraErr));
  String html = "<!DOCTYPE html><html><head><meta charset='utf-8'><title>FaceGate ESP32-CAM</title>"
                "<style>body{font-family:sans-serif;background:#111;color:#eee;text-align:center;padding:20px}"
                "img{max-width:90%;border:2px solid #444;border-radius:8px;margin:12px 0}"
                "a{display:inline-block;margin:6px;padding:10px 18px;border-radius:6px;color:#fff;text-decoration:none;font-weight:bold}"
                ".g{background:#16a34a}.b{background:#2563eb}.s{background:#475569}</style></head><body>"
                "<h2>FaceGate AI — Nodo ESP32-CAM</h2>"
                "<p>Cámara: <b>" + String(cameraReady ? "LISTA" : "ERROR (" + String(errHex) + ")") + "</b> | "
                "PSRAM: <b>" + String(psramFound() ? "SI" : "NO") + "</b></p>";
  if (cameraReady) {
    html += "<img src='http://" + deviceIpStr + ":81/stream' alt='Stream ESP32-CAM'/><br>";
  }
  html += "<a class='g' href='/test/green'>Probar LED Verde</a>"
          "<a class='b' href='/test/blue'>Probar LED Azul</a>"
          "<a class='s' href='/health'>Ver /health JSON</a>"
          "</body></html>";
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html.c_str(), html.length());
}

static esp_err_t healthHandler(httpd_req_t* req) {
  char errHex[16];
  snprintf(errHex, sizeof(errHex), "0x%x", static_cast<unsigned int>(lastCameraErr));
  String json = "{";
  json += "\"status\":\"ok\",";
  json += "\"board\":\"ESP32-CAM\",";
  json += "\"psram\":" + String(psramFound() ? "true" : "false") + ",";
  json += "\"camera_ready\":" + String(cameraReady ? "true" : "false") + ",";
  json += "\"camera_error\":\"" + String(errHex) + "\",";
  json += "\"state\":\"" + String(stateToString(currentState)) + "\",";
  json += "\"ip\":\"" + deviceIpStr + "\",";
  json += "\"stream_url\":\"http://" + deviceIpStr + ":81/stream\"";
  json += "}";
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, json.c_str(), json.length());
}

static esp_err_t captureHandler(httpd_req_t* req) {
  if (!cameraReady) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  esp_err_t res = httpd_resp_send(req, reinterpret_cast<const char*>(fb->buf), fb->len);
  esp_camera_fb_return(fb);
  return res;
}

static esp_err_t testGreenHandler(httpd_req_t* req) {
  applyGrantedState(3, "Prueba Manual Web");
  httpd_resp_set_type(req, "application/json");
  const char* resp = "{\"ok\":true,\"led\":\"GREEN_ON_3S\"}";
  return httpd_resp_send(req, resp, strlen(resp));
}

static esp_err_t testBlueHandler(httpd_req_t* req) {
  applyDeniedState("Prueba Manual Web");
  httpd_resp_set_type(req, "application/json");
  const char* resp = "{\"ok\":true,\"led\":\"BLUE_ON_3S\"}";
  return httpd_resp_send(req, resp, strlen(resp));
}

static esp_err_t doorPostHandler(httpd_req_t* req) {
  if (!checkBearerToken(req)) {
    Serial.println("[SEGURIDAD] HTTP 401: Bearer Token invalido.");
    httpd_resp_set_status(req, "401 Unauthorized");
    httpd_resp_set_type(req, "application/json");
    const char* err = "{\"error\":\"unauthorized\"}";
    return httpd_resp_send(req, err, strlen(err));
  }

  int totalLen = req->content_len;
  if (totalLen <= 0 || totalLen > 512) {
    httpd_resp_set_status(req, "400 Bad Request");
    httpd_resp_set_type(req, "application/json");
    const char* err = "{\"error\":\"invalid_body\"}";
    return httpd_resp_send(req, err, strlen(err));
  }

  char buf[520];
  int received = 0;
  while (received < totalLen) {
    int ret = httpd_req_recv(req, buf + received, totalLen - received);
    if (ret <= 0) {
      if (ret == HTTPD_SOCK_ERR_TIMEOUT) continue;
      return ESP_FAIL;
    }
    received += ret;
  }
  buf[received] = '\0';

  String body(buf);
  String eventName = extractJsonString(body, "event", "");
  String person    = extractJsonString(body, "person_name", "Desconocido");

  httpd_resp_set_type(req, "application/json");
  if (eventName == "ACCESS_GRANTED") {
    uint16_t duration = extractJsonDuration(body, DEFAULT_GRANTED_SEC);
    applyGrantedState(duration, person);
    const char* ok = "{\"ok\":true,\"led\":\"GREEN_ON\"}";
    return httpd_resp_send(req, ok, strlen(ok));
  }
  if (eventName == "ACCESS_DENIED") {
    applyDeniedState(person);
    const char* ok = "{\"ok\":true,\"led\":\"BLUE_ON\"}";
    return httpd_resp_send(req, ok, strlen(ok));
  }
  if (eventName == "DOOR_LOCKED") {
    applyIdleState();
    const char* ok = "{\"ok\":true,\"led\":\"IDLE\"}";
    return httpd_resp_send(req, ok, strlen(ok));
  }

  httpd_resp_set_status(req, "400 Bad Request");
  const char* err = "{\"error\":\"unknown_event\"}";
  return httpd_resp_send(req, err, strlen(err));
}

// Stream MJPEG dedicado en puerto 81 (formato oficial Espressif CameraWebServer)
#define STREAM_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" STREAM_BOUNDARY;
static const char* STREAM_BOUNDARY_STR = "\r\n--" STREAM_BOUNDARY "\r\n";
static const char* STREAM_PART_HEADER  = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t streamHandler(httpd_req_t* req) {
  if (!cameraReady) {
    httpd_resp_set_status(req, "500 Internal Server Error");
    const char* msg = "Camera init failed — check /health for camera_error";
    httpd_resp_send(req, msg, strlen(msg));
    return ESP_FAIL;
  }
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char partBuf[64];
  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      delay(20);
      continue;
    }
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY_STR, strlen(STREAM_BOUNDARY_STR));
    if (res == ESP_OK) {
      int hlen = snprintf(partBuf, sizeof(partBuf), STREAM_PART_HEADER, static_cast<unsigned int>(fb->len));
      res = httpd_resp_send_chunk(req, partBuf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, reinterpret_cast<const char*>(fb->buf), fb->len);
    }
    esp_camera_fb_return(fb);
    if (res != ESP_OK) {
      break;
    }
  }
  return res;
}

void startHttpServers() {
  // 1) Servidor de control en puerto 80
  httpd_config_t ctrlCfg   = HTTPD_DEFAULT_CONFIG();
  ctrlCfg.server_port      = 80;
  ctrlCfg.ctrl_port        = 32768;
  ctrlCfg.max_uri_handlers = 8;

  if (httpd_start(&controlHttpd, &ctrlCfg) == ESP_OK) {
    httpd_uri_t uriRoot   = { "/",           HTTP_GET,  rootHandler,      nullptr };
    httpd_uri_t uriHealth = { "/health",     HTTP_GET,  healthHandler,    nullptr };
    httpd_uri_t uriCap    = { "/capture",    HTTP_GET,  captureHandler,   nullptr };
    httpd_uri_t uriGreen  = { "/test/green", HTTP_GET,  testGreenHandler, nullptr };
    httpd_uri_t uriBlue   = { "/test/blue",  HTTP_GET,  testBlueHandler,  nullptr };
    httpd_uri_t uriDoor   = { "/door",       HTTP_POST, doorPostHandler,  nullptr };
    httpd_register_uri_handler(controlHttpd, &uriRoot);
    httpd_register_uri_handler(controlHttpd, &uriHealth);
    httpd_register_uri_handler(controlHttpd, &uriCap);
    httpd_register_uri_handler(controlHttpd, &uriGreen);
    httpd_register_uri_handler(controlHttpd, &uriBlue);
    httpd_register_uri_handler(controlHttpd, &uriDoor);
  }

  // 2) Servidor independiente de video MJPEG en puerto 81 (ctrl_port distinto!)
  httpd_config_t streamCfg = HTTPD_DEFAULT_CONFIG();
  streamCfg.server_port    = 81;
  streamCfg.ctrl_port      = 32769;

  if (httpd_start(&streamHttpd, &streamCfg) == ESP_OK) {
    httpd_uri_t uriStream = { "/stream", HTTP_GET, streamHandler, nullptr };
    httpd_register_uri_handler(streamHttpd, &uriStream);
  }
}

// ============================================================================
//  8. RESPALDO SERIAL (COM4 / 115200 BAUD)
// ============================================================================

void processSerialCommand(const char* rawCmd) {
  String cmd(rawCmd);
  cmd.trim();
  cmd.toUpperCase();
  if (cmd.length() == 0) return;

  if (cmd == "PING") {
    Serial.println("PONG");
    return;
  }
  if (cmd == "LOCK") {
    applyIdleState();
    Serial.println("OK:LOCK");
    return;
  }
  if (cmd == "DENY") {
    applyDeniedState("Serial DENY");
    Serial.println("OK:DENY");
    return;
  }
  if (cmd.startsWith("OPEN:")) {
    int sec = cmd.substring(5).toInt();
    if (sec <= 0) {
      Serial.println("ERR:INVALID_DURATION");
      return;
    }
    applyGrantedState(static_cast<uint16_t>(sec), "Serial OPEN");
    Serial.println("OK:OPEN");
    return;
  }
  Serial.println("ERR:UNKNOWN_CMD");
}

void pollSerialFallback() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      serialBuf[serialLen] = '\0';
      processSerialCommand(serialBuf);
      serialLen = 0;
    } else if (serialLen < sizeof(serialBuf) - 1) {
      serialBuf[serialLen++] = c;
    } else {
      serialLen = 0;
      Serial.println("ERR:BUFFER_OVERFLOW");
    }
  }
}

// ============================================================================
//  9. RED WI-FI (AP PROPIO O ROUTER STA) + SETUP / LOOP
// ============================================================================

bool setupNetwork() {
  if (USE_AP_MODE) {
    WiFi.mode(WIFI_AP);
    bool ok = WiFi.softAP(AP_SSID, AP_PASSWORD);
    if (!ok) {
      Serial.println("[ERROR] No se pudo iniciar el punto de acceso Wi-Fi.");
      return false;
    }
    deviceIpStr = WiFi.softAPIP().toString();
    setStatusLed(true);
    Serial.println("============================================================");
    Serial.println("MODO HOTSPOT ACTIVO — Conectá tu PC a esta red Wi-Fi:");
    Serial.print("  Red Wi-Fi (SSID): "); Serial.println(AP_SSID);
    Serial.print("  Clave:            "); Serial.println(AP_PASSWORD);
    Serial.print("  Video ESP32-CAM:  http://"); Serial.print(deviceIpStr); Serial.println(":81/stream");
    Serial.print("  Webhook LEDs:     http://"); Serial.print(deviceIpStr); Serial.println("/door");
    Serial.print("  Prueba Verde:     http://"); Serial.print(deviceIpStr); Serial.println("/test/green");
    Serial.print("  Prueba Azul:      http://"); Serial.print(deviceIpStr); Serial.println("/test/blue");
    Serial.println("============================================================");
    return true;
  }

  WiFi.mode(WIFI_STA);
  Serial.print("Conectando a router 2.4 GHz: ");
  Serial.println(WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long startMs = millis();
  bool blink = false;
  while (WiFi.status() != WL_CONNECTED && (millis() - startMs) < WIFI_CONNECT_TIMEOUT_MS) {
    pollSerialFallback();
    blink = !blink;
    setStatusLed(blink);
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    deviceIpStr = WiFi.localIP().toString();
    setStatusLed(true);
    Serial.println("============================================================");
    Serial.print("ESP32-CAM conectado! Video: http://"); Serial.print(deviceIpStr); Serial.println(":81/stream");
    Serial.print("Webhook LEDs:               http://"); Serial.print(deviceIpStr); Serial.println("/door");
    Serial.println("============================================================");
    return true;
  }

  setStatusLed(false);
  Serial.println("[AVISO] No conectó al router. Probá poner USE_AP_MODE = true.");
  return false;
}

void setup() {
  Serial.begin(115200);
  delay(200);

  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_BLUE, OUTPUT);
  pinMode(PIN_LED_STATUS, OUTPUT);
  pinMode(PIN_FLASH_LED, OUTPUT);

  setGreenLed(false);
  setBlueLed(false);
  setStatusLed(false);
  digitalWrite(PIN_FLASH_LED, LOW);

  if (RUN_STARTUP_LED_TEST) {
    setGreenLed(true);
    delay(400);
    setGreenLed(false);
    setBlueLed(true);
    delay(400);
    setBlueLed(false);
  }

  applyIdleState();
  cameraReady = initCamera();

  if (setupNetwork()) {
    startHttpServers();
    Serial.println("[LISTO] Servidores HTTP activos: Puerto 81 (/stream) + Puerto 80 (/door).");
  }
}

void loop() {
  pollSerialFallback();

  if (currentState != STATE_IDLE && stateDurationMs > 0UL) {
    if (millis() - stateStartedAtMs >= stateDurationMs) {
      applyIdleState();
    }
  }
  delay(5);
}
