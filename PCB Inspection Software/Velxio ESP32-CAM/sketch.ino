#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// AI-Thinker ESP32-CAM. Use the exposed microSD pins with no card inserted.
constexpr int button = 0, sda = 13, scl = 14, buzzer = 16;
constexpr unsigned lightHoldMs = 1400;
constexpr int lights[] = {4, 12, 2};
const char* bands[] = {"WHITE", "UV", "NIR"};
Adafruit_SSD1306 oled(128, 64, &Wire, -1);

struct Sample {
  const char* joint;
  const char* defect;
  int score;
  float flux;
  const char* verdict;
};
#include "sample_results.h"

bool screenReady = false;
unsigned sampleIndex = 0;

void display(const char* first, const char* second = "", const char* third = "") {
  if (!screenReady) return;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);
  oled.println(first);
  oled.println(second);
  oled.println(third);
  oled.display();
}

void alert(unsigned frequency, unsigned duration, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    tone(buzzer, frequency);
    delay(duration);
    noTone(buzzer);
    if (i + 1 < count) delay(160);
  }
}

void scanBand(unsigned i, const char* joint) {
  display("SIMULATED CAPTURE", bands[i], joint);
  digitalWrite(lights[i], HIGH);
  delay(lightHoldMs);
  digitalWrite(lights[i], LOW);
  Serial.printf("[SIM CAPTURE] %s %s (saved sample)\n", joint, bands[i]);
}

void scan() {
  const Sample& result = samples[sampleIndex];
  Serial.printf("\n[SCAN] %s\n", result.joint);
  for (unsigned i = 0; i < 3; ++i) scanBand(i, result.joint);
  char summary[32];
  snprintf(summary, sizeof(summary), "%s / score %d", result.verdict, result.score);
  display("SAMPLE REPLAY", result.defect, summary);
  Serial.printf("[LAPTOP RESULT REPLAY] %s %s class=%s score=%d flux=%.1f%%\n",
                result.joint, result.verdict, result.defect, result.score, result.flux);
  if (strcmp(result.verdict, "PASS") == 0) alert(1600, 180, 1);
  else alert(850, 220, 2);
  sampleIndex = (sampleIndex + 1) % (sizeof(samples) / sizeof(samples[0]));
}

void setup() {
  // Move UART0 RX away from GPIO3, which drives the simulated NIR transistor.
  Serial.begin(115200, SERIAL_8N1, 34, 1);
  pinMode(buzzer, OUTPUT);
  pinMode(button, INPUT_PULLUP);
  for (int pin : lights) {
    pinMode(pin, OUTPUT);
    digitalWrite(pin, LOW);
  }
  Wire.begin(sda, scl);
  screenReady = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C, true, false);
  display("PCB INSPECTOR", "Press SCAN", "SAMPLE REPLAY");
  Serial.println("Sample replay. Press SCAN.");
}

void loop() {
  if (digitalRead(button) == LOW) {
    delay(25);
    if (digitalRead(button) == LOW) {
      scan();
      while (digitalRead(button) == LOW) delay(15);
    }
  }
  delay(15);
}
