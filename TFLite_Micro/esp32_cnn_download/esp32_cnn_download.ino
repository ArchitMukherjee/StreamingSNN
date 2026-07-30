/**********************************************************************
 * ESP32 LittleFS Log Downloader
 * - Hosts Wi-Fi web server
 * - Download inference_log.txt from LittleFS
 * - Uses FileSys class from filesystem.h
 **********************************************************************/

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <LittleFS.h>
#include "filesystem.h"

// 🛜 Configure your Wi-Fi
const char* ssid = "NuwanSri @Huawei nova 3i";
const char* password = "e34c89b68b52";

WebServer server(80);
FileSys fileSystem;   // ✅ use FileSys class (avoid name conflict with namespace fs)

// -------------------------------------------------------------------
// HTTP Handlers
// -------------------------------------------------------------------
void handleRoot() {
  server.send(200, "text/html",
              "<h2>ESP32 Inference Log Server</h2>"
              "<a href=\"/download\">Download inference_log.txt</a>");
}

void handleDownload() {
  if (!fileSystem.logExists()) {
    server.send(404, "text/plain", "Log file not found.");
    return;
  }

  File file = fileSystem.openLog();
  if (!file) {
    server.send(500, "text/plain", "Failed to open log file.");
    return;
  }

  server.streamFile(file, "text/plain");
  file.close();
}

// -------------------------------------------------------------------
// Setup
// -------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n[ESP32] Log Download Server");

  // Mount LittleFS
  fileSystem.Connect();

  if (!fileSystem.logExists()) {
    Serial.println("⚠️  No log file found in LittleFS.");
  }

  // Connect to Wi-Fi
  WiFi.begin(ssid, password);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.printf("\n✅ Connected! IP: %s\n", WiFi.localIP().toString().c_str());

  // Start web server
  server.on("/", handleRoot);
  server.on("/download", handleDownload);
  server.begin();
  Serial.println("🌐 HTTP server running — open /download to get log file");
}

// -------------------------------------------------------------------
// Loop
// -------------------------------------------------------------------
void loop() {
  server.handleClient();
}
