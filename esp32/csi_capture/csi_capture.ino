/*
 * WiFi CSI Presence Detector — ESP32 Firmware
 *
 * Flow:
 *   1. Connect to AP defined in config.h
 *   2. Print "IP:<addr>" so the Python host can start the UDP trigger sender
 *   3. Receive UDP trigger packets from the laptop at ~100 Hz
 *   4. ESP32 WiFi driver captures CSI from each received frame
 *   5. CSI callback serialises the (real, imag) pairs to Serial as CSV
 *
 * Serial line format (one line per CSI packet):
 *   timestamp_ms,r0,i0,r1,i1,...,rN,iN\n
 *   where r/i are int8 values directly from the ESP-IDF CSI buffer.
 *   Amplitude = sqrt(r²+i²) and phase = atan2(i,r) are computed in Python
 *   using float64 for better precision.
 *
 * Status line prefixes parsed by serial_reader.py:
 *   IP:<addr>        → ESP32 IP, triggers UDP sender start on host
 *   INIT:<msg>       → boot messages
 *   READY:<msg>      → CSI is active
 *   ERROR:<msg>      → connection or setup failure
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_wifi.h"
#include "esp_wifi_types.h"
#include "config.h"

WiFiUDP udp;

// ── CSI callback ─────────────────────────────────────────────────────────────
// Called by the WiFi driver task each time a CSI-bearing frame is received.
// Arduino ESP32 Serial uses an internal FreeRTOS queue, so printing here
// is safe across tasks.
static void csi_callback(void *ctx, wifi_csi_info_t *info) {
    if (!info || info->len <= 0) return;

    int8_t  *buf   = info->buf;
    int      pairs = info->len / 2;   // each pair = (real, imag) = 2 bytes

    Serial.print(millis());
    for (int i = 0; i < pairs; i++) {
        Serial.print(',');
        Serial.print((int)buf[2 * i]);       // real
        Serial.print(',');
        Serial.print((int)buf[2 * i + 1]);   // imag
    }
    Serial.println();
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(500);

    Serial.println("INIT:Connecting to WiFi...");
    WiFi.mode(WIFI_STA);

    // WPA3/WPA2 transition mode: explicitly set WPA2-PSK + PMF capable
    // Without this the ESP32 can get stuck negotiating SAE with WPA3 APs
    wifi_config_t sta_cfg = {};
    strncpy((char*)sta_cfg.sta.ssid,     WIFI_SSID,     sizeof(sta_cfg.sta.ssid) - 1);
    strncpy((char*)sta_cfg.sta.password, WIFI_PASSWORD, sizeof(sta_cfg.sta.password) - 1);
    sta_cfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    sta_cfg.sta.pmf_cfg.capable    = true;
    sta_cfg.sta.pmf_cfg.required   = false;
    esp_wifi_set_config(WIFI_IF_STA, &sta_cfg);

    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    uint8_t attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 30) {
        delay(500);
        attempts++;
    }

    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("ERROR:WiFi connection failed — check config.h credentials");
        return;
    }

    // Announce IP so the Python host knows where to send UDP triggers
    Serial.print("IP:");
    Serial.println(WiFi.localIP().toString());

    // Open UDP port for trigger packets
    udp.begin(UDP_TRIGGER_PORT);

    // ── CSI configuration ────────────────────────────────────────────────────
    // lltf_en  : Long Training Field — always available (52 subcarriers, HT20)
    // htltf_en : HT Long Training Field — adds 56 more for 802.11n frames
    // ltf_merge_en : merge both LTF measurements into one CSI report
    wifi_csi_config_t csi_cfg = {};
    csi_cfg.lltf_en           = true;
    csi_cfg.htltf_en          = true;
    csi_cfg.stbc_htltf2_en    = true;
    csi_cfg.ltf_merge_en      = true;
    csi_cfg.channel_filter_en = false;  // raw channel — filtering done in Python
    csi_cfg.manu_scale        = false;

    esp_err_t err;

    err = esp_wifi_set_csi_config(&csi_cfg);
    if (err != ESP_OK) {
        Serial.print("ERROR:csi_config failed code=");
        Serial.println(err);
        return;
    }

    err = esp_wifi_set_csi_rx_cb(csi_callback, NULL);
    if (err != ESP_OK) {
        Serial.print("ERROR:csi_cb failed code=");
        Serial.println(err);
        return;
    }

    err = esp_wifi_set_csi(true);
    if (err != ESP_OK) {
        Serial.print("ERROR:csi_enable failed code=");
        Serial.println(err);
        return;
    }

    Serial.println("READY:CSI capture active — waiting for UDP triggers");
}

// ── Loop ──────────────────────────────────────────────────────────────────────
// Drain incoming UDP packets so the socket buffer does not fill.
// Each received UDP frame also causes the WiFi driver to fire csi_callback,
// which is how we guarantee ~100 Hz CSI output when the host sends triggers
// at 100 Hz.
void loop() {
    int pkt = udp.parsePacket();
    if (pkt > 0) {
        uint8_t discard[32];
        udp.read(discard, sizeof(discard));
    }
    delay(1);   // yield CPU to WiFi/BT task
}
