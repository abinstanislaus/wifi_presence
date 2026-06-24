#pragma once

// ── WiFi credentials ──────────────────────────────────────────────────────────
// Change these to match your router before flashing.
#define WIFI_SSID     "YourNetworkName"
#define WIFI_PASSWORD "YourPassword"

// ── UDP trigger port (must match packet_sender.py) ────────────────────────────
#define UDP_TRIGGER_PORT 12345

// ── Serial baud rate ─────────────────────────────────────────────────────────
// 921600 is required to sustain 100 Hz CSI output without buffer overruns.
#define SERIAL_BAUD 921600
