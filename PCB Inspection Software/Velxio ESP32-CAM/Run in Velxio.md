# Demonstrating the ESP32-CAM inspection circuit

1. Open https://velxio.dev/editor/ and import **PCB Inspector - Velxio.zip** through **Open Project**. Run in Arduino C++. If prompted, add Adafruit GFX Library, Adafruit SSD1306 and Adafruit BusIO.
2. Leave **Camera** off. Decline camera access if prompted. Open Serial Monitor at 115200 baud and enable simulator audio if it is muted.
3. Press **SCAN**. White and UV switch through separate SPDT relays, representing the two channels of the planned relay module. Each relay coil has a transistor driver and an integrated flyback diode. The near-IR indicator uses a separate 2N2222 low-side switch. Each source stays on for 1.4 seconds.
4. Read the OLED and listen for one short beep for a pass or two short beeps for a fail. The result is a replay from the laptop INT8 model on the same synthetic joint ID. Repeat for B009_J2, B009_J1 and B009_J3, then use those IDs in the laptop app to show live inference and SQLite logging.


| Signal | Simulator pin |
|---|---|
| Scan button | GPIO0 |
| White and UV relay drivers | GPIO4 and GPIO12 |
| NIR transistor | GPIO3 (RX header) |
| OLED SDA and SCL | GPIO13 and GPIO14 |
| Buzzer | GPIO16 |

The LEDs indicate the selected light source. The OLED replays results on saved synthetic images.

This is the simulator pin map. It reuses the UART RX pin, GPIO16 and boot-strapping pins while the camera and microSD are inactive. The physical board needs a pin and power review, including PSRAM, the relay module trigger polarity, and the buzzer type. The passive simulated buzzer uses PWM. Verify the real buzzer's voltage and current before selecting its driver.

## Use a different joint

In the laptop app, select a joint and scan it. Click **Download Velxio project for [joint ID]**, then import that ZIP in Velxio. The new project replays that one saved scan result. To use another joint, scan and import a fresh export.

## Screenshot layout

Open **PCB Inspector - Presentation Layout.vlx** to load the circuit with the OLED and scan button side by side and their leads routed around the controls. The ZIP has the same part positions. Velxio's ZIP importer can redraw the wires, so use the native project when taking screenshots.

For another joint, keep the native project open and replace only sample_results.h with the header from that joint's downloaded ZIP.
