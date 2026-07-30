// #ifndef FILESYSTEM_H_
// #define FILESYSTEM_H_

// #include <Arduino.h>
// #include <LittleFS.h>

// const char* LOG_FILE = "/inference_log.txt";

// inline bool initFS() {
//   if (!LittleFS.begin(true)) {  // true => format if mount fails
//     return false;
//   }
//   return true;
// }

// inline void clearLogFile() {
//   if (LittleFS.exists(LOG_FILE)) {
//     LittleFS.remove(LOG_FILE);
//   }
// }

// inline void appendLog(const String& line) {
//   File file = LittleFS.open(LOG_FILE, FILE_APPEND);
//   if (!file) return;
//   file.println(line);
//   file.close();
// }

// inline bool logFileExists() {
//   return LittleFS.exists(LOG_FILE);
// }

// inline File openLogFile() {
//   return LittleFS.open(LOG_FILE, "r");
// }

// #endif  // FILESYSTEM_H_

#ifndef FILESYS_H
#define FILESYS_H

#include <Arduino.h>
#include <LittleFS.h>

class FileSys {
  private:
    bool initialized;

  public:
    FileSys() : initialized(false) {}

    // Initialize (mount) LittleFS
    void Connect() {
      if (!initialized) {
        if (!LittleFS.begin(true)) { // true = format on fail
          Serial.println("❌ LittleFS mount failed");
        } else {
          initialized = true;
          Serial.println("✅ LittleFS mounted");
        }
      }
    }

    // Remove a file
    bool rmFile(const char *fname) {
      if (!LittleFS.exists(fname)) return false;
      return LittleFS.remove(fname);
    }

    // List all files in a directory (for debugging)
    void listDir(const char *dir) {
      File root = LittleFS.open(dir);
      if (!root || !root.isDirectory()) {
        Serial.println("⚠️ Directory not found");
        return;
      }

      File file = root.openNextFile();
      while (file) {
        Serial.printf("FILE: %s (%u bytes)\n", file.name(), file.size());
        file = root.openNextFile();
      }
    }

    // Write or append a line to the inference log
    bool writeFile(const String &line) {
      File file = LittleFS.open("/inference_log.txt", FILE_APPEND);
      if (!file) {
        Serial.println("⚠️ Failed to open log file");
        return false;
      }

      if (file.println(line)) {
        file.close();
        return true;
      } else {
        file.close();
        return false;
      }
    }

    // Clear old log file
    void clearLog() {
      rmFile("/inference_log.txt");
    }

    // Check if log file exists
    bool logExists() {
      return LittleFS.exists("/inference_log.txt");
    }

    // Open file for reading (used by web server)
    File openLog() {
      return LittleFS.open("/inference_log.txt", "r");
    }
};

#endif
