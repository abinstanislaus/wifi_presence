# WiFi CSI Presence Detector

A room-occupancy counting system (0–3 persons) using **WiFi Channel State Information (CSI)** captured from an ESP32, processed on a Windows laptop, and classified by a **CNN-LSTM** deep-learning model trained on an NVIDIA GPU via WSL2.

---

## How it works

```
ESP32 (promiscuous mode)
   │  100 Hz UDP-triggered CSI frames → serial CSV at 921600 baud
   ▼
Windows laptop  (PyQt5 GUI)
   │  SerialReader thread → amplitude + phase per subcarrier
   │  Hampel filter → Butterworth LPF
   │  5-parameter feature matrix [10 sub-windows × n_sub × 5]
   ▼
WSL2 (Ubuntu 22.04, RTX GPU)
   │  CNN-LSTM training  (Focal Loss + AdamW + warmup)
   ▼
Inference tab  →  Vacant / 1 Person / 2 Persons / 3 Persons
```

---

## Hardware requirements

| Component | Spec |
|-----------|------|
| ESP32 | Any ESP32 dev board (WROOM / WROVER) |
| Laptop | Windows 10/11, NVIDIA GPU recommended |
| Router | 2.4 GHz 802.11n (WPA2 or WPA2/WPA3 transition) |

---

## Project structure

```
wifi_pre/
├── esp32/
│   └── csi_capture/
│       ├── csi_capture.ino      # ESP32 firmware
│       └── config.h             # WiFi credentials (edit before flash)
│
├── backend/
│   ├── daq/
│   │   ├── serial_reader.py     # Threaded serial parser (amp + phase)
│   │   └── packet_sender.py     # UDP trigger sender at 100 Hz
│   ├── preprocessing/
│   │   ├── hampel_filter.py     # Sliding-window outlier removal
│   │   ├── butterworth_filter.py# Zero-phase LPF (amp 20 Hz, phase 10 Hz)
│   │   └── feature_extractor.py # 5-param feature matrix [10, n_sub, 5]
│   ├── model/
│   │   ├── cnn_lstm.py          # Model architecture + callbacks
│   │   ├── focal_loss.py        # Focal Loss with Label Smoothing
│   │   ├── augmentation.py      # 4× data augmentation
│   │   └── trainer.py           # WSL2 GPU training script
│   └── wsl_bridge.py            # Windows→WSL2 subprocess + JSON polling
│
├── gui/
│   ├── main.py                  # Main window, 5-tab layout
│   ├── tabs/
│   │   ├── record_tab.py        # Dataset recording with pre/post timers
│   │   ├── train_tab.py         # Live training curves + metrics grid
│   │   ├── metrics_tab.py       # Confusion matrix + per-class stats
│   │   ├── test_tab.py          # Evaluate model on recorded datasets
│   │   └── inference_tab.py     # Live inference + test sessions
│   └── widgets/
│       ├── csi_live_plot.py     # Waterfall heatmap + variance bar chart
│       ├── confidence_bars.py   # Per-class softmax probability bars
│       └── countdown_timer.py   # Pre/post session countdown display
│
├── requirements_windows.txt     # Windows Python dependencies (CPU)
├── requirements_wsl2.txt        # WSL2 Python dependencies (GPU)
└── README.md
```

---

## Setup

### 1. Clone

```bash
git clone https://github.com/abinstanislaus/wifi_presence.git
cd wifi_presence
```

### 2. Windows Python environment

```powershell
pip install -r requirements_windows.txt
```

Requires Python 3.10+. Installs: PyQt5, pyqtgraph, numpy, scipy, matplotlib, tensorflow (CPU for inference), pyserial, scikit-learn.

### 3. WSL2 GPU environment (for training)

Install Ubuntu 22.04 in WSL2:
```powershell
wsl --install -d Ubuntu-22.04 --no-launch
```

Inside WSL2:
```bash
pip3 install -r /mnt/c/path/to/wifi_presence/requirements_wsl2.txt
```

Register CUDA library paths (one-time):
```bash
# WSL2 exposes the Windows NVIDIA driver at /usr/lib/wsl/lib
echo '/usr/lib/wsl/lib' | sudo tee /etc/ld.so.conf.d/wsl.conf

# tensorflow[and-cuda] pip packages install CUDA libs here:
cat > /tmp/cuda-pip.conf << 'EOF'
/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib
/usr/local/lib/python3.10/dist-packages/nvidia/cuda_runtime/lib
/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib
/usr/local/lib/python3.10/dist-packages/nvidia/cufft/lib
/usr/local/lib/python3.10/dist-packages/nvidia/curand/lib
/usr/local/lib/python3.10/dist-packages/nvidia/cusolver/lib
/usr/local/lib/python3.10/dist-packages/nvidia/cusparse/lib
/usr/local/lib/python3.10/dist-packages/nvidia/nccl/lib
/usr/local/lib/python3.10/dist-packages/nvidia/nvjitlink/lib
EOF
sudo cp /tmp/cuda-pip.conf /etc/ld.so.conf.d/cuda-pip.conf
sudo ldconfig
```

Verify GPU:
```bash
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# Expected: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

### 4. ESP32 firmware

Edit `esp32/csi_capture/config.h`:
```c
#define WIFI_SSID     "YourNetworkName"   // ← your 2.4 GHz SSID
#define WIFI_PASSWORD "YourPassword"       // ← your WiFi password
```

Flash with arduino-cli:
```powershell
arduino-cli compile --fqbn esp32:esp32:esp32 esp32/csi_capture
arduino-cli upload  --fqbn esp32:esp32:esp32 -p COM7 esp32/csi_capture
```

---

## Usage

### Launch the GUI
```powershell
python gui/main.py
```

### Workflow

| Step | Tab | Action |
|------|-----|--------|
| 1 | Header | Enter room name, select COM port, click **Connect** |
| 2 | **Record** | Select class → Start → leave/enter room during 10s timer → auto-records |
| 3 | **Train** | Click **Start Training** → WSL2 GPU trains, live loss/accuracy curves update |
| 4 | **Metrics** | Auto-opens after training — confusion matrix + per-class F1 |
| 5 | **Test** | Load model + select dataset → **Run Test** → accuracy + confidence bars |
| 6 | **Inference** | Load model → **Start Live** → real-time occupancy prediction |

**Tip:** Record at least 2–3 minutes per class (≥12,000 samples) for reliable accuracy.

---

## Model architecture

```
Input [batch, 10, n_sub, 5]
   ↓
TimeDistributed Conv1D(64) → BN → Conv1D(128) → BN → MaxPool → Dropout(0.2) → Flatten
   ↓  (spatial: learns which subcarriers activate together)
LSTM(128, return_sequences=True) → LSTM(64)
   ↓  (temporal: learns how spatial patterns evolve over 2 seconds)
Dense(64, relu) → Dropout(0.3) → Dense(4, softmax)
   ↓
[P(Vacant), P(1 Person), P(2 Persons), P(3 Persons)]
```

**Loss:** Focal Loss (γ=2) + Label Smoothing (ε=0.1)  
**Optimizer:** AdamW (lr warmup 1e-6→1e-3, weight_decay=1e-4)  
**Callbacks:** ReduceLROnPlateau + EarlyStopping (restore best weights)

---

## Feature extraction

Each 2-second window → `[10, n_sub, 5]` tensor:

| Index | Feature | Why |
|-------|---------|-----|
| 0 | Amplitude variance per sub-window | More people = higher variance on more subcarriers |
| 1 | Phase variance per sub-window | Phase sensitive to mm-scale path-length changes |
| 2 | Mean amplitude per sub-window | Encodes baseline room attenuation |
| 3 | Adjacent-subcarrier Pearson correlation | Multiple people decorrelate specific subcarrier pairs |
| 4 | Motion-band FFT energy (0.5–3 Hz) | Human motion creates periodic amplitude variation |

---

## License

MIT
