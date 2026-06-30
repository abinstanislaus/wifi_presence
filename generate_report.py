"""
Generates the internship technical report PDF.
Run: python3 generate_report.py
Output: Internship_Technical_Report_WiFi_Presence.pdf
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, Preformatted, KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfgen import canvas
import datetime

OUTPUT = "Internship_Technical_Report_WiFi_Presence.pdf"

# ---------------------------------------------------------------------------
# Page geometry
# ---------------------------------------------------------------------------
PAGE_W, PAGE_H = A4
L_MARGIN = 2.5 * cm
R_MARGIN = 2.5 * cm
T_MARGIN = 3.0 * cm   # enough room for header text + gap
B_MARGIN = 2.8 * cm   # enough room for footer text + gap
CONTENT_W = PAGE_W - L_MARGIN - R_MARGIN   # ≈ 453 pt ≈ 16.0 cm

BLUE       = colors.HexColor("#1a3c6b")
ACCENT     = colors.HexColor("#2e7bcf")
LIGHT_BLUE = colors.HexColor("#dce8f7")
LIGHT_GRAY = colors.HexColor("#f4f4f4")
DARK_TEXT  = colors.HexColor("#222222")
GRAY       = colors.HexColor("#555555")


# ---------------------------------------------------------------------------
# Header / Footer canvas
# ---------------------------------------------------------------------------
class ReportCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_hf(num_pages)
            super().showPage()
        super().save()

    def _draw_hf(self, total):
        pg = self._pageNumber
        if pg == 1:        # title page — no header/footer
            return
        self.saveState()

        # ---- header ----
        hy = PAGE_H - 1.8 * cm          # text baseline
        self.setFont("Helvetica", 8)
        self.setFillColor(BLUE)
        self.drawString(L_MARGIN, hy,
                        "WiFi CSI-Based Room Occupancy Detection System")
        self.drawRightString(PAGE_W - R_MARGIN, hy, "Internship Technical Report")
        self.setStrokeColor(BLUE)
        self.setLineWidth(0.6)
        self.line(L_MARGIN, hy - 3, PAGE_W - R_MARGIN, hy - 3)

        # ---- footer ----
        fy = 1.4 * cm
        self.setStrokeColor(colors.HexColor("#aaaaaa"))
        self.setLineWidth(0.5)
        self.line(L_MARGIN, fy + 8, PAGE_W - R_MARGIN, fy + 8)
        self.setFont("Helvetica", 8)
        self.setFillColor(GRAY)
        self.drawCentredString(PAGE_W / 2, fy, f"Page {pg} of {total}")

        self.restoreState()


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
base = getSampleStyleSheet()

def ST(parent_name, **kw):
    import random, string
    uid = ''.join(random.choices(string.ascii_lowercase, k=6))
    parent = base[parent_name] if parent_name in base else base["Normal"]
    return ParagraphStyle(f"custom_{uid}", parent=parent, **kw)

title_st   = ST("Title",    fontSize=22, textColor=BLUE,   leading=28, alignment=TA_CENTER, spaceAfter=6)
sub_st     = ST("Normal",   fontSize=13, textColor=ACCENT,  leading=18, alignment=TA_CENTER, spaceAfter=4)
small_c_st = ST("Normal",   fontSize=10, textColor=GRAY,    leading=14, alignment=TA_CENTER)
h1_st      = ST("Heading1", fontSize=14, textColor=BLUE,   leading=20, spaceBefore=14, spaceAfter=6)
h2_st      = ST("Heading2", fontSize=12, textColor=ACCENT,  leading=16, spaceBefore=10, spaceAfter=4)
body_st    = ST("Normal",   fontSize=10.5, leading=16, alignment=TA_JUSTIFY,
                textColor=DARK_TEXT, spaceAfter=6)
body_l_st  = ST("Normal",   fontSize=10.5, leading=16, alignment=TA_LEFT,
                textColor=DARK_TEXT, spaceAfter=4)
bullet_st  = ST("Normal",   fontSize=10.5, leading=16, leftIndent=14,
                textColor=DARK_TEXT, spaceAfter=4)
cap_st     = ST("Normal",   fontSize=9,  leading=12, alignment=TA_CENTER,
                textColor=GRAY, spaceAfter=8, spaceBefore=2)
cell_st    = ST("Normal",   fontSize=9,  leading=13, alignment=TA_LEFT,
                textColor=DARK_TEXT)
hcell_st   = ST("Normal",   fontSize=9.5, leading=13, alignment=TA_LEFT,
                textColor=colors.white, fontName="Helvetica-Bold")
code_st    = ST("Code",     fontSize=8,  leading=12, fontName="Courier",
                leftIndent=8, rightIndent=8, spaceAfter=6, spaceBefore=4)
info_l_st  = ST("Normal",   fontSize=10.5, leading=15, fontName="Helvetica-Bold",
                textColor=DARK_TEXT)
info_v_st  = ST("Normal",   fontSize=10.5, leading=15, textColor=DARK_TEXT)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def H1(text):
    return [
        Spacer(1, 0.1 * cm),
        HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=4),
        Paragraph(text, h1_st),
    ]

def H2(text): return [Paragraph(text, h2_st)]
def P(text):  return Paragraph(text, body_st)
def PL(text): return Paragraph(text, body_l_st)
def BR(h=0.3): return Spacer(1, h * cm)

def blist(items):
    return [Paragraph(f"&#x2022;&#160;&#160;{it}", bullet_st) for it in items]

# Wrap any string cell as a Paragraph so text wraps inside cells
def _c(val, style=None):
    s = style or cell_st
    if isinstance(val, str):
        return Paragraph(val, s)
    return val

def make_table(rows, col_widths, has_header=True):
    """Build a Table with auto-wrapping Paragraph cells."""
    wrapped = []
    for r_idx, row in enumerate(rows):
        if r_idx == 0 and has_header:
            wrapped.append([_c(v, hcell_st) for v in row])
        else:
            wrapped.append([_c(v) for v in row])

    t = Table(wrapped, colWidths=col_widths, repeatRows=1 if has_header else 0)
    ts = [
        ("BACKGROUND",   (0, 0), (-1, 0), BLUE),
        ("LINEBELOW",    (0, 0), (-1, 0), 1.2, ACCENT),
        ("ALIGN",        (0, 0), (-1, -1), "LEFT"),
        ("VALIGN",       (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("LEFTPADDING",  (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]
    if not has_header:
        ts = ts[1:]  # drop blue background rule
    t.setStyle(TableStyle(ts))
    return t

def info_box(label, value):
    row = [[Paragraph(label, info_l_st), Paragraph(value, info_v_st)]]
    t = Table(row, colWidths=[4.5 * cm, CONTENT_W - 4.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (0, 0), LIGHT_BLUE),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


# Convenience column-width helpers (all must sum to <= CONTENT_W)
CW = CONTENT_W   # ~453 pt

def build_pdf(story, out):
    doc = SimpleDocTemplate(
        out, pagesize=A4,
        leftMargin=L_MARGIN, rightMargin=R_MARGIN,
        topMargin=T_MARGIN,  bottomMargin=B_MARGIN,
        title="Internship Technical Report - WiFi CSI Presence Detector",
        author="Abinstanislaus",
    )
    doc.build(story, canvasmaker=ReportCanvas)


# ===========================================================================
# REPORT STORY
# ===========================================================================
story = []

# ---------------------------------------------------------------------------
# TITLE PAGE
# ---------------------------------------------------------------------------
story += [
    Spacer(1, 1.2 * cm),
    Paragraph("INTERNSHIP TECHNICAL REPORT", title_st),
    BR(0.3),
    HRFlowable(width="80%", thickness=2, color=ACCENT, spaceAfter=8, hAlign="CENTER"),
    BR(0.25),
    Paragraph("WiFi CSI-Based Room Occupancy Detection System", sub_st),
    BR(0.15),
    Paragraph(
        "A Deep Learning Approach to Non-Intrusive Presence Sensing<br/>"
        "Using Wi-Fi Channel State Information and CNN-LSTM Networks",
        small_c_st,
    ),
    BR(1.0),
]

for label, value in [
    ("Project Title",    "WiFi CSI-Based Room Occupancy Detection System"),
    ("Intern Name",      "Abinstanislaus"),
    ("Email",            "abinstanislaus1812@gmail.com"),
    ("Repository",       "github.com/abinstanislaus/wifi_presence"),
    ("Technology Stack", "Python · PyQt5 · TensorFlow · ESP32 · WSL2 · CUDA"),
    ("Report Date",      datetime.date.today().strftime("%B %d, %Y")),
]:
    story.append(info_box(label, value))
    story.append(BR(0.1))

story += [
    BR(1.2),
    HRFlowable(width="80%", thickness=1, color=BLUE, hAlign="CENTER"),
    BR(0.25),
    Paragraph(
        "Submitted in partial fulfillment of the internship requirements",
        small_c_st,
    ),
    PageBreak(),
]

# ---------------------------------------------------------------------------
# DECLARATION
# ---------------------------------------------------------------------------
story += H1("Declaration")
story += [
    P('I hereby declare that this technical report titled <b>"WiFi CSI-Based Room Occupancy '
      'Detection System"</b> is an original work carried out by me during my internship period. '
      'The project, its design, implementation, and the results presented in this report are '
      'entirely my own work, except where acknowledged.'),
    P('I further declare that this report has not been submitted, in full or in part, for any '
      'other degree, certificate, or award at this or any other institution.'),
    BR(1.0),
    PL("Signature: ___________________________"),
    BR(0.2),
    PL("Name:      Abinstanislaus"),
    BR(0.2),
    PL(f"Date:      {datetime.date.today().strftime('%B %d, %Y')}"),
    PageBreak(),
]

# ---------------------------------------------------------------------------
# ACKNOWLEDGEMENT
# ---------------------------------------------------------------------------
story += H1("Acknowledgement")
story += [
    P("I would like to express my sincere gratitude to my internship guide and supervisor for "
      "their invaluable guidance, constant encouragement, and constructive feedback throughout "
      "the course of this project."),
    P("I am also thankful to the institution and the organization for providing me with the "
      "resources, computing infrastructure, and the opportunity to work on this project. The "
      "experience of developing a real-world embedded AI system combining firmware, signal "
      "processing, deep learning, and GUI development has been immensely educational."),
    P("Special thanks to the open-source communities behind TensorFlow, PyQt5, SciPy, and the "
      "ESP-IDF framework, whose tools and documentation made this work possible."),
    PageBreak(),
]

# ---------------------------------------------------------------------------
# ABSTRACT
# ---------------------------------------------------------------------------
story += H1("Abstract")
story += [
    P("This report presents the design and implementation of a <b>WiFi Channel State "
      "Information (CSI) based room occupancy detection system</b> developed during the "
      "internship period. The system uses an ESP32 microcontroller to capture raw WiFi "
      "CSI data and a CNN-LSTM deep learning model to classify the number of people "
      "present in a room (0 to 3 persons) in real time."),
    P("The project integrates multiple technical domains: embedded firmware development "
      "(ESP32 / ESP-IDF), digital signal processing (Hampel outlier filtering, Butterworth "
      "low-pass filtering), feature engineering (amplitude variance, phase variance, "
      "inter-subcarrier correlation, and motion-band FFT energy), and deep learning "
      "(convolutional-LSTM networks trained with focal loss and data augmentation). A "
      "cross-platform PyQt5 desktop application provides a complete workflow from data "
      "recording through model training to live inference, with GPU-accelerated training "
      "running inside WSL2 Ubuntu 22.04."),
    P("The system achieves robust four-class occupancy classification without any cameras, "
      "motion sensors, or wearable devices, making it a privacy-preserving solution suitable "
      "for smart building and home automation applications."),
    BR(0.2),
    PL("<b>Keywords:</b> WiFi CSI, Channel State Information, Occupancy Detection, "
       "CNN-LSTM, Deep Learning, ESP32, Signal Processing, PyQt5, Smart Building"),
    PageBreak(),
]

# ---------------------------------------------------------------------------
# TABLE OF CONTENTS
# ---------------------------------------------------------------------------
story += H1("Table of Contents")

toc_rows = [
    ["Section", "Title", "Page"],
    ["1",          "Introduction",                     "—"],
    ["2",          "Objectives",                       "—"],
    ["3",          "Literature Survey and Background",  "—"],
    ["4",          "System Architecture",               "—"],
    ["5",          "Hardware Design and Firmware",      "—"],
    ["6",          "Signal Processing Pipeline",        "—"],
    ["7",          "Feature Extraction",                "—"],
    ["8",          "Deep Learning Model",               "—"],
    ["9",          "Desktop Application (GUI)",         "—"],
    ["10",         "Results and Discussion",            "—"],
    ["11",         "Conclusion",                        "—"],
    ["12",         "Future Work",                       "—"],
    ["References", "",                                  "—"],
]
story.append(make_table(toc_rows, [1.8*cm, 12.2*cm, 2.0*cm]))
story.append(PageBreak())

# ---------------------------------------------------------------------------
# 1. INTRODUCTION
# ---------------------------------------------------------------------------
story += H1("1. Introduction")
story += [
    P("Room occupancy detection — knowing how many people are in a space at any given time — "
      "is a fundamental enabling technology for smart buildings, energy-efficient HVAC control, "
      "intelligent lighting, security systems, and assisted-living environments. Traditional "
      "approaches rely on passive infrared (PIR) motion sensors, cameras, CO2 sensors, or "
      "dedicated ultrasonic emitters. Each of these solutions has notable drawbacks: PIR "
      "sensors cannot count people; cameras raise serious privacy concerns; CO2 sensors react "
      "slowly; and dedicated hardware adds cost and complexity to existing spaces."),
    P("WiFi Channel State Information (CSI) offers a compelling alternative. Every modern "
      "WiFi access point and receiver already exchanges CSI as part of normal OFDM operation. "
      "CSI encodes the complex frequency response of the wireless channel — amplitude and phase "
      "per subcarrier — at tens to hundreds of measurements per second. Human bodies scatter, "
      "reflect, and absorb radio waves, introducing characteristic distortions in the CSI "
      "signal that correlate with the number, position, and movement of occupants."),
    P("This project exploits that phenomenon. An ESP32 microcontroller captures raw CSI from "
      "a domestic WiFi router at 100 Hz, streams it to a Windows laptop over serial USB, and "
      "a deep learning model classifies the CSI into one of four occupancy classes: Vacant, "
      "1 Person, 2 Persons, or 3 Persons. The entire pipeline — recording, preprocessing, "
      "training, evaluation, and live inference — is integrated into a single PyQt5 desktop "
      "application that any non-expert user can operate without touching the command line."),
]

# ---------------------------------------------------------------------------
# 2. OBJECTIVES
# ---------------------------------------------------------------------------
story += H1("2. Objectives")
story += blist([
    "Design and implement a complete WiFi CSI acquisition pipeline using an ESP32 "
    "microcontroller and the ESP-IDF CSI callback API, capturing 100+ subcarrier I/Q "
    "pairs at 100 Hz.",
    "Develop a robust signal processing chain (Hampel outlier filter + zero-phase "
    "Butterworth low-pass filter) to clean raw CSI data before feature extraction.",
    "Engineer a compact 5-parameter per-subcarrier feature set (amplitude variance, phase "
    "variance, mean amplitude, inter-subcarrier correlation, motion-band FFT energy) that "
    "encodes occupancy-relevant information in a CNN-LSTM-compatible tensor.",
    "Train a CNN-LSTM deep learning model to classify four occupancy levels (0-3 persons) "
    "using focal loss, label smoothing, AdamW optimiser, and data augmentation strategies.",
    "Build a cross-platform PyQt5 desktop GUI integrating data recording, model training "
    "(GPU-accelerated via WSL2), metrics visualisation, offline testing, and live inference "
    "into a single end-to-end application.",
    "Evaluate system performance using confusion matrices, per-class precision, recall, and "
    "F1 scores on holdout test datasets.",
    "Demonstrate a privacy-preserving, non-intrusive occupancy detection solution that "
    "requires no cameras or wearable devices and works with commodity WiFi hardware.",
])
story.append(BR())

# ---------------------------------------------------------------------------
# 3. LITERATURE SURVEY
# ---------------------------------------------------------------------------
story += H1("3. Literature Survey and Background")
story += H2("3.1 WiFi Sensing")
story += [
    P("WiFi-based sensing has attracted significant research attention since Yousefi et al. "
      "(2017) demonstrated that human activity recognition is achievable from CSI data alone. "
      "Unlike received signal strength indicator (RSSI), which collapses the entire channel "
      "response to a single scalar, CSI preserves per-subcarrier amplitude and phase, providing "
      "a rich spatial-frequency fingerprint of the propagation environment."),
    P("CSI-based systems have been applied to gesture recognition, fall detection, breathing "
      "rate estimation, and gait identification. Occupancy counting is a more challenging task "
      "because the channel change caused by adding one more stationary person in a room is "
      "subtle and highly environment-dependent."),
]
story += H2("3.2 Deep Learning for CSI")
story += [
    P("Early works used hand-crafted features fed to SVMs or random forests. More recent work "
      "exploits the spatial structure across subcarriers (amenable to CNN) and the temporal "
      "evolution of the channel (amenable to RNNs/LSTMs). Hybrid CNN-LSTM architectures "
      "have consistently outperformed single-modality models on CSI classification tasks, "
      "motivating the architecture used in this project."),
]
story += H2("3.3 ESP32 as a CSI Platform")
story += [
    P("The ESP32 is a popular low-cost SoC that exposes raw CSI through the ESP-IDF "
      "esp_wifi_set_csi() API. Tools such as ESP-CSI (Espressif Systems) have established "
      "the ESP32 as the de-facto platform for low-cost CSI research. This project builds on "
      "that foundation, adding a UDP trigger mechanism to synchronise capture and a high-baud "
      "serial protocol for reliable data transfer."),
    PageBreak(),
]

# ---------------------------------------------------------------------------
# 4. SYSTEM ARCHITECTURE
# ---------------------------------------------------------------------------
story += H1("4. System Architecture")
story += [
    P("The system is organised into five layers that communicate through well-defined "
      "interfaces. Table 4.1 below summarises the end-to-end data flow."),
    BR(0.2),
]

# Column widths must sum to CW (≈453 pt ≈ 16.0 cm)
# 2.5 + 4.5 + 3.5 + 5.5 = 16.0 cm
arch_rows = [
    ["Layer",        "Component",                             "Technology",                "Role"],
    ["Embedded",     "ESP32 Firmware",                        "C++ / ESP-IDF",
     "CSI capture at 100 Hz, UDP trigger, CSV serial output"],
    ["Acquisition",  "SerialReader + PacketSender",           "Python / pyserial",
     "Parse I/Q data, trigger ESP32 at 100 Hz, feed ring buffer"],
    ["Processing",   "Hampel + Butterworth + FeatureExtractor","Python / NumPy / SciPy",
     "Remove outliers, low-pass filter, extract 5-param feature tensors"],
    ["ML",           "CNN-LSTM + Trainer + InferenceWorker",  "TensorFlow / CUDA (WSL2)",
     "Train model on GPU, run live inference, write JSON progress"],
    ["Presentation", "PyQt5 GUI (5 tabs)",                    "PyQt5 / pyqtgraph",
     "Record, train, evaluate, and infer — all in one desktop app"],
]
story.append(make_table(arch_rows, [2.5*cm, 4.5*cm, 3.5*cm, 5.5*cm]))
story += [
    BR(0.2),
    Paragraph("Table 4.1 - System layer overview", cap_st),
    BR(0.2),
    P("The Windows host machine runs the PyQt5 GUI and the data acquisition layer. GPU-heavy "
      "operations (training and inference) are offloaded to a WSL2 Ubuntu 22.04 environment "
      "where CUDA-enabled TensorFlow is installed. Communication between Windows and WSL2 "
      "uses subprocess pipes: JSON files for training progress and a length-prefixed binary "
      "protocol for live inference tensor exchange."),
]

# ---------------------------------------------------------------------------
# 5. HARDWARE AND FIRMWARE
# ---------------------------------------------------------------------------
story += H1("5. Hardware Design and Firmware")
story += H2("5.1 Hardware Components")
story += blist([
    "<b>ESP32 WROOM / WROVER</b> — Main sensing node. Connects to the router as a WiFi "
    "station and captures CSI from all passing frames.",
    "<b>WiFi Router (802.11n, 2.4 GHz or 5 GHz)</b> — Acts as the CSI signal source. "
    "No modification to the router is required.",
    "<b>Windows Laptop with NVIDIA GPU</b> — Runs the GUI, data acquisition, and WSL2 "
    "GPU-accelerated training.",
    "<b>USB-Serial Cable</b> — Connects ESP32 UART0 to the laptop at 921600 baud.",
])
story += H2("5.2 ESP32 Firmware (csi_capture.ino)")
story += [
    P("The firmware initialises serial at 921600 baud, connects to the router in Station "
      "(STA) mode using WPA2-PSK (with explicit PMF configuration for WPA3 transition "
      "compatibility), opens a UDP listener on port 12345, and registers a CSI callback "
      "via esp_wifi_set_csi_rx_cb()."),
    P("The CSI configuration captures LLTF (52 subcarriers) and HT-LTF (56 subcarriers) "
      "fields and merges them, yielding approximately 108 complex subcarrier measurements "
      "per frame. On each UDP trigger packet, the ESP32 serialises the I/Q pairs as a "
      "comma-separated line: timestamp, r0, i0, r1, i1, ..., rN, iN."),
    BR(0.15),
]

# 7.5 + 8.5 = 16.0 cm
fw_rows = [
    ["Parameter",      "Value"],
    ["Baud Rate",      "921600"],
    ["UDP Trigger Port","12345"],
    ["CSI Fields",     "LLTF + HT-LTF (merged)"],
    ["Subcarriers",    "approximately 108 complex I/Q pairs per frame"],
    ["Sample Rate",    "100 Hz"],
    ["Output Format",  "CSV: timestamp, r0, i0, r1, i1, ..., rN, iN"],
]
story.append(make_table(fw_rows, [7.0*cm, 9.0*cm]))
story += [BR(0.2), Paragraph("Table 5.1 - Firmware parameters", cap_st)]

# ---------------------------------------------------------------------------
# 6. SIGNAL PROCESSING PIPELINE
# ---------------------------------------------------------------------------
story += H1("6. Signal Processing Pipeline")
story += [
    P("Raw CSI data contains impulsive noise from packet collisions, multipath interference, "
      "and hardware transients, as well as high-frequency RF noise unrelated to human motion. "
      "A two-stage filter chain removes these artefacts before feature extraction."),
]
story += H2("6.1 Hampel Outlier Filter")
story += [
    P("The Hampel filter operates on a sliding window of 21 samples (210 ms at 100 Hz) per "
      "subcarrier column. For each centre sample, it computes the local median and the "
      "normalised median absolute deviation (1.4826 x MAD, which approximates the standard "
      "deviation for Gaussian data). Any sample deviating more than 3 sigma from the local "
      "median is classified as an outlier and replaced by that median."),
    P("This robust estimator handles impulsive disturbances that a simple low-pass filter "
      "cannot remove without smearing the signal. Edge samples are handled with symmetric "
      "padding to avoid boundary artefacts."),
]
story += H2("6.2 Butterworth Low-Pass Filter")
story += [
    P("After outlier removal, a 4th-order zero-phase Butterworth low-pass filter is applied "
      "independently to amplitude and phase channels using scipy.signal.filtfilt (forward-"
      "backward pass to achieve zero phase distortion):"),
]
story += blist([
    "<b>Amplitude channel — cutoff 20 Hz:</b> passes human motion (0.1-3 Hz) and "
    "breathing (0.3-0.7 Hz) while removing high-frequency RF artefacts.",
    "<b>Phase channel — cutoff 10 Hz:</b> tighter cutoff because phase noise has a "
    "broader spectrum than amplitude noise due to millimetre-scale path-length sensitivity.",
])

# 4.0 + 3.0 + 1.8 + 3.2 + 4.0 = 16.0 cm
filt_rows = [
    ["Filter",                  "Type",             "Order", "Cutoff",              "Purpose"],
    ["Hampel",                  "Sliding median",   "N/A",   "3-sigma, 21 samples", "Impulsive outlier removal"],
    ["Butterworth (Amplitude)", "Zero-phase IIR",   "4",     "20 Hz",               "RF noise suppression"],
    ["Butterworth (Phase)",     "Zero-phase IIR",   "4",     "10 Hz",               "Phase noise suppression"],
]
story.append(BR(0.15))
story.append(make_table(filt_rows, [3.8*cm, 3.0*cm, 1.8*cm, 3.4*cm, 4.0*cm]))
story += [BR(0.2), Paragraph("Table 6.1 - Signal processing stages", cap_st)]

# ---------------------------------------------------------------------------
# 7. FEATURE EXTRACTION
# ---------------------------------------------------------------------------
story += H1("7. Feature Extraction")
story += [
    P("Each 2-second window of filtered CSI (200 samples x ~108 subcarriers) is divided "
      "into 10 non-overlapping sub-windows of 20 samples (200 ms each). For each sub-window "
      "and each subcarrier, five scalar features are computed, yielding a tensor of shape "
      "[10 x N_subcarriers x 5] per sequence. Windows overlap by 50% to provide temporal "
      "continuity during inference."),
    BR(0.15),
]

# 3.5 + 5.5 + 7.0 = 16.0 cm
feat_rows = [
    ["Feature",                    "Formula / Method",
     "Physical Meaning"],
    ["Amplitude Variance",         "Var(|H_k|) over 20-sample sub-window",
     "Higher variance indicates more movement; scales with occupancy count"],
    ["Phase Variance",             "Var(angle H_k) over 20-sample sub-window",
     "Millimetre-scale path-length sensitivity; unique per-person signature"],
    ["Mean Amplitude",             "Mean(|H_k|) over 20-sample sub-window",
     "Baseline attenuation; human bodies absorb more signal as count increases"],
    ["Inter-subcarrier Correlation","Pearson r between adjacent subcarrier amplitudes",
     "Multiple people decorrelate channel responses across subcarrier groups"],
    ["Motion-band FFT Energy",     "Sum of |FFT|^2 in 0.5-3 Hz band",
     "Captures periodicity of breathing (0.3-0.7 Hz) and walking (~2 Hz)"],
]
story.append(make_table(feat_rows, [3.5*cm, 5.5*cm, 7.0*cm]))
story += [BR(0.2), Paragraph("Table 7.1 - Feature set description", cap_st)]

# ---------------------------------------------------------------------------
# 8. DEEP LEARNING MODEL
# ---------------------------------------------------------------------------
story += H1("8. Deep Learning Model")
story += H2("8.1 Architecture")
story += [
    P("The model is a CNN-LSTM hybrid that learns both the spatial structure across "
      "subcarriers and the temporal evolution of those patterns over a 2-second window."),
    BR(0.1),
]

# 2.5 + 5.5 + 4.5 + 3.5 = 16.0 cm
model_rows = [
    ["Stage",           "Layer",                                       "Output Shape",          "Approx. Params"],
    ["Input",           "—",                                           "(B, 10, N_sub, 5)",     "—"],
    ["Spatial (x10)",   "TimeDistributed Conv1D(64, k=3) + BatchNorm", "(B, 10, N_sub, 64)",    "~20 K"],
    ["Spatial (x10)",   "TimeDistributed Conv1D(128,k=3) + BN + Pool", "(B, 10, N_sub//2, 128)","~50 K"],
    ["Spatial (x10)",   "TimeDistributed Flatten",                     "(B, 10, N_sub//2 x 128)","—"],
    ["Temporal",        "LSTM(128, return_sequences=True)",             "(B, 10, 128)",          "~133 K"],
    ["Temporal",        "LSTM(64)",                                     "(B, 64)",               "~49 K"],
    ["Head",            "Dense(64, relu) + Dropout(0.3)",              "(B, 64)",               "~4 K"],
    ["Output",          "Dense(4, softmax)",                            "(B, 4)",                "260"],
]
story.append(make_table(model_rows, [2.5*cm, 5.5*cm, 4.5*cm, 3.5*cm]))
story += [BR(0.2), Paragraph("Table 8.1 - CNN-LSTM model architecture", cap_st)]

story += H2("8.2 Training Strategy")
story += blist([
    "<b>Loss Function:</b> Focal Loss (gamma=2) combined with Label Smoothing (epsilon=0.1). "
    "Focal loss down-weights easy examples and focuses training on hard boundary cases such as "
    "distinguishing 2 from 3 persons. Label smoothing handles noisy manual annotations.",
    "<b>Class Weighting:</b> Per-class weights [1.0, 1.5, 2.0, 2.5] compensate for class "
    "imbalance — vacant is the most common class, 3-person the rarest.",
    "<b>Optimiser:</b> AdamW (beta1=0.9, beta2=0.999, weight_decay=1e-4) with linear LR "
    "warmup from 1e-6 to 1e-3 over the first 5 epochs.",
    "<b>Callbacks:</b> ReduceLROnPlateau (factor=0.5, patience=15) and EarlyStopping "
    "(patience=30, restores best weights automatically).",
    "<b>Training budget:</b> maximum 150 epochs, batch size 32.",
])

story += H2("8.3 Data Augmentation")
story += [
    P("To improve generalisation across different room layouts and recording sessions, the "
      "training set is augmented by a factor of 3 (producing 4x total samples) using four "
      "independent strategies applied to every training sample:"),
]
story += blist([
    "<b>Gaussian Noise Injection</b> (std = 0.5-2% of amplitude) — simulates measurement "
    "noise and hardware variation between recording sessions.",
    "<b>Amplitude Scaling</b> (0.85-1.15x) — simulates variation in person position and "
    "room geometry across deployments.",
    "<b>Temporal Shift</b> (plus or minus 2 sub-windows) — simulates window boundary "
    "misalignment during live inference.",
    "<b>Subcarrier Dropout</b> (10% of subcarriers set to zero) — simulates narrowband "
    "interference from competing WiFi devices.",
])

story += H2("8.4 Inference Pipeline")
story += [
    P("During live inference, the Windows GUI accumulates Butterworth-filtered CSI into a "
      "ring buffer, extracts a feature tensor every 500 ms, serialises it with struct.pack, "
      "and sends it over a binary pipe to an inference_worker.py process running in WSL2. "
      "The worker loads the saved model.keras file, calls model.predict(), and returns the "
      "four-class softmax probability vector over the same pipe. Round-trip latency is "
      "approximately 50-80 ms on a system with an NVIDIA GPU."),
    PageBreak(),
]

# ---------------------------------------------------------------------------
# 9. DESKTOP APPLICATION
# ---------------------------------------------------------------------------
story += H1("9. Desktop Application (GUI)")
story += [
    P("The PyQt5 application (gui/main.py) provides a five-tab workflow covering every stage "
      "from raw CSI capture to live occupancy prediction. The main window includes a room-name "
      "input field, a COM-port selector, a Connect/Disconnect button, and a live sample-rate "
      "status bar. A 50 ms timer drains the serial reader queue and routes CSI data to the "
      "active tab's plot and always to the inference ring buffer."),
    BR(0.15),
]

# 2.5 + 13.5 = 16.0 cm
tab_rows = [
    ["Tab",       "Key Features"],
    ["Record",    "Class selector (0-3 persons), 10-second countdown before recording and "
                  "3-second cooldown after, live CSI waterfall plot, per-class sample count "
                  "summary, saves datasets as .npy files."],
    ["Train",     "Dataset summary table, hyperparameter controls (epochs, LR, batch size, "
                  "warmup, patience, augment factor), live loss and accuracy plots via "
                  "pyqtgraph, 6-cell metrics grid, epoch progress bar. Launches trainer.py "
                  "inside WSL2 via subprocess."],
    ["Metrics",   "Post-training confusion matrix heatmap (colour-coded 4x4 grid), "
                  "per-class precision, recall, F1, support table, overall accuracy banner."],
    ["Test",      "Offline model evaluation against any selected dataset folder. Per-class "
                  "confidence bars, accuracy score, confusion matrix. Runs in background thread."],
    ["Inference", "Live occupancy prediction every 500 ms, and timed test-session mode with "
                  "pre/post timers and an end-of-session accuracy report. Uses binary pipe "
                  "to inference_worker.py in WSL2."],
]
story.append(make_table(tab_rows, [2.5*cm, 13.5*cm]))
story += [BR(0.2), Paragraph("Table 9.1 - GUI tab summary", cap_st)]

# ---------------------------------------------------------------------------
# 10. RESULTS AND DISCUSSION
# ---------------------------------------------------------------------------
story += H1("10. Results and Discussion")
story += H2("10.1 System Performance Overview")
story += [
    P("The system successfully classifies room occupancy into four categories (Vacant, "
      "1 Person, 2 Persons, 3 Persons) using only WiFi CSI signals. Key performance "
      "characteristics observed during development and testing are summarised below."),
    BR(0.15),
]

# 5.5 + 10.5 = 16.0 cm
perf_rows = [
    ["Metric",                        "Value / Observation"],
    ["CSI Sample Rate",               "100 Hz (stable, UDP-triggered)"],
    ["Serial Throughput",             "921600 baud, ~108 subcarriers per frame, no frame drops"],
    ["Training Time (GPU)",           "Approximately 15-30 minutes for 150 epochs on augmented dataset"],
    ["Inference Latency (GPU, WSL2)", "Approximately 50-80 ms per prediction (binary pipe)"],
    ["Feature Tensor Shape",          "[10 sub-windows x ~108 subcarriers x 5 features]"],
    ["Data Augmentation Multiplier",  "4x total samples (1 original + 3 augmented per sample)"],
    ["Number of Classes",             "4 (Vacant / 1 Person / 2 Persons / 3 Persons)"],
]
story.append(make_table(perf_rows, [5.5*cm, 10.5*cm]))
story += [BR(0.2), Paragraph("Table 10.1 - System performance summary", cap_st)]

story += H2("10.2 Signal Processing Effectiveness")
story += [
    P("The Hampel filter effectively removes impulsive spikes caused by packet collisions "
      "without smearing the motion signal. The subsequent Butterworth filter eliminates "
      "high-frequency RF noise while preserving the 0.1-3 Hz human motion band. Together, "
      "the two-stage pipeline produces clean, consistent feature tensors that generalise "
      "well across recording sessions."),
]

story += H2("10.3 Model Design Justifications")
story += blist([
    "The <b>TimeDistributed Conv1D</b> layers learn which groups of adjacent subcarriers "
    "activate together — a spatial signature specific to a given number of occupants and "
    "their positions in the room.",
    "The <b>LSTM layers</b> learn how those spatial patterns evolve over the 2-second "
    "window, capturing rhythmic motion such as breathing or subtle weight shifts.",
    "<b>Focal loss</b> was essential for the 2-person vs. 3-person boundary, which produces "
    "very similar CSI distortions; the focal term forces the model to focus on these hard "
    "examples during training.",
    "<b>Data augmentation</b> prevents overfitting to a specific room geometry or recording "
    "session, significantly improving transfer to new deployments.",
])

story += H2("10.4 Limitations")
story += blist([
    "Performance degrades if the router firmware or room environment changes significantly "
    "between training and deployment — environment sensitivity is a known challenge in CSI-"
    "based sensing.",
    "The system requires per-room training: a new room requires fresh data recording and "
    "model retraining.",
    "Occupancy counting above 3 persons is not supported in the current implementation.",
    "The binary pipe to WSL2 introduces approximately 50-80 ms latency; a native Windows "
    "TensorFlow build could reduce this below 10 ms.",
])

# ---------------------------------------------------------------------------
# 11. CONCLUSION
# ---------------------------------------------------------------------------
story += H1("11. Conclusion")
story += [
    P("This internship project successfully delivered a complete, end-to-end WiFi CSI-based "
      "occupancy detection system, demonstrating competency across the full embedded-to-AI "
      "software stack. The project encompassed:"),
]
story += blist([
    "Embedded firmware development for ESP32 using the ESP-IDF WiFi CSI API.",
    "Real-time serial data acquisition and UDP synchronisation at 100 Hz.",
    "Digital signal processing using Hampel outlier filtering and zero-phase Butterworth "
    "low-pass filtering to produce clean feature inputs.",
    "Domain-driven feature engineering encoding occupancy-sensitive information from raw "
    "I/Q CSI samples into a compact 5-parameter representation.",
    "CNN-LSTM deep learning model design, training, and evaluation incorporating focal "
    "loss, label smoothing, AdamW, and data augmentation.",
    "Cross-platform desktop GUI development integrating all workflow stages into a "
    "production-quality PyQt5 application.",
    "WSL2-based GPU acceleration with a custom inter-process binary protocol enabling "
    "real-time inference at 2 Hz.",
])
story += [
    BR(0.15),
    P("The resulting system is privacy-preserving, non-intrusive, and requires only "
      "commodity WiFi hardware — properties that make it directly applicable to smart "
      "home, commercial building, and healthcare facility scenarios."),
]

# ---------------------------------------------------------------------------
# 12. FUTURE WORK
# ---------------------------------------------------------------------------
story += H1("12. Future Work")
story += blist([
    "<b>Environment-Adaptive Training:</b> Implement transfer learning or domain adaptation "
    "to reduce the need for full per-room data collection and retraining.",
    "<b>Expanded Occupancy Range:</b> Extend classification to 5 or more persons using "
    "5 GHz subcarrier diversity or multi-antenna MIMO CSI.",
    "<b>Edge Deployment:</b> Port the inference pipeline to run directly on a Raspberry Pi "
    "or similar edge device, eliminating the Windows laptop dependency.",
    "<b>Continuous Learning:</b> Implement online fine-tuning so the model adapts "
    "incrementally as the room environment changes over time.",
    "<b>Multi-Room Fusion:</b> Aggregate CSI from multiple ESP32 nodes distributed around "
    "a building for floor-level occupancy mapping.",
    "<b>Native Windows Inference:</b> Replace the WSL2 binary pipe with native GPU inference "
    "to reduce prediction latency below 10 ms.",
    "<b>Localisation:</b> Extend beyond occupancy counting to estimating approximate "
    "positions of occupants using angle-of-arrival CSI techniques.",
])
story.append(PageBreak())

# ---------------------------------------------------------------------------
# REFERENCES
# ---------------------------------------------------------------------------
story += H1("References")

ref_st = ST("Normal", fontSize=9.5, leading=14, spaceAfter=6,
            leftIndent=12, firstLineIndent=-12, textColor=DARK_TEXT)

refs = [
    '[1] S. Yousefi, H. Narui, S. Dayal, S. Ermon, and S. Valaee, "A Survey on Behavior '
    'Recognition Using WiFi Channel State Information," IEEE Communications Magazine, '
    'vol. 55, no. 10, pp. 98-104, 2017.',

    '[2] W. Wang, A. X. Liu, M. Shahzad, K. Ling, and S. Lu, "Understanding and Modeling '
    'of WiFi Signal Based Human Activity Recognition," in Proc. ACM MobiCom, 2015.',

    '[3] Z. Yang, Z. Zhou, and Y. Liu, "From RSSI to CSI: Indoor Localization via Channel '
    'Response," ACM Computing Surveys, vol. 46, no. 2, 2013.',

    '[4] Espressif Systems, "ESP-IDF Programming Guide: WiFi CSI," Espressif Documentation, '
    '2023. Available: https://docs.espressif.com/projects/esp-idf/',

    '[5] Espressif Systems, "ESP-CSI: WiFi CSI Example and Tools," GitHub Repository, 2022. '
    'Available: https://github.com/espressif/esp-csi',

    '[6] Y. Ma, G. Zhou, and S. Wang, "WiFi Sensing with Channel State Information: A '
    'Survey," ACM Computing Surveys, vol. 52, no. 3, 2019.',

    '[7] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollar, "Focal Loss for Dense '
    'Object Detection," in Proc. IEEE ICCV, pp. 2980-2988, 2017.',

    '[8] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in Proc. '
    'ICLR, 2019.',

    '[9] F. Chollet, Deep Learning with Python, 2nd ed. Manning Publications, 2021.',

    '[10] PyQt5 Documentation, Riverbank Computing Ltd., 2023. '
    'Available: https://www.riverbankcomputing.com/software/pyqt/',
]
for ref in refs:
    story.append(Paragraph(ref, ref_st))

story.append(PageBreak())

# ---------------------------------------------------------------------------
# APPENDIX A — File Structure
# ---------------------------------------------------------------------------
story += H1("Appendix A: Project File Structure")
story += [P("The repository is organised as follows:"), BR(0.1)]

file_tree = (
    "wifi_presence/\n"
    "  esp32/\n"
    "    csi_capture/\n"
    "      csi_capture.ino     ESP32 firmware (C++ / ESP-IDF)\n"
    "      config.h            WiFi credentials (edit before flashing)\n"
    "  backend/\n"
    "    daq/\n"
    "      serial_reader.py    Threaded CSI acquisition from serial port\n"
    "      packet_sender.py    UDP trigger to ESP32 at 100 Hz\n"
    "    preprocessing/\n"
    "      hampel_filter.py    Sliding-median outlier removal\n"
    "      butterworth_filter.py  Zero-phase low-pass filter\n"
    "      feature_extractor.py   5-parameter CNN-LSTM feature tensors\n"
    "    model/\n"
    "      cnn_lstm.py         Model definition (CNN-LSTM)\n"
    "      focal_loss.py       FocalLoss + LabelSmoothing custom loss\n"
    "      augmentation.py     4-strategy data augmentation\n"
    "      trainer.py          Full training pipeline (runs in WSL2)\n"
    "    wsl_bridge.py         Windows to WSL2 subprocess bridge\n"
    "    inference_worker.py   Binary-pipe GPU inference server\n"
    "  gui/\n"
    "    main.py               Main PyQt5 window (5-tab layout)\n"
    "    tabs/\n"
    "      record_tab.py       Data recording workflow\n"
    "      train_tab.py        Training launch + live plots\n"
    "      metrics_tab.py      Confusion matrix + F1 display\n"
    "      test_tab.py         Offline model evaluation\n"
    "      inference_tab.py    Live inference + test sessions\n"
    "    widgets/\n"
    "      csi_live_plot.py    Waterfall heatmap + variance bar\n"
    "      confidence_bars.py  Per-class softmax probability bars\n"
    "      countdown_timer.py  Animated pre/post timer widget\n"
    "  datasets/{room}/        Recorded .npy class files\n"
    "  models/{room}/          Trained model checkpoints (model.keras)\n"
    "  progress/               training_progress.json (JSON bridge)\n"
    "  requirements_windows.txt\n"
    "  requirements_wsl2.txt\n"
    "  README.md"
)
story.append(Preformatted(file_tree, code_st))

# ---------------------------------------------------------------------------
# APPENDIX B — Dependencies
# ---------------------------------------------------------------------------
story += H1("Appendix B: Software Dependencies")

# 3.0 + 2.5 + 3.5 + 7.0 = 16.0 cm
dep_rows = [
    ["Package",       "Version",  "Environment",    "Purpose"],
    ["PyQt5",         "5.15.10",  "Windows",         "Desktop GUI framework"],
    ["pyqtgraph",     "0.13.7",   "Windows",         "Real-time CSI plotting"],
    ["pyserial",      "3.5",      "Windows",         "ESP32 serial communication"],
    ["NumPy",         "1.26.4",   "Windows + WSL2",  "Array and matrix operations"],
    ["SciPy",         "1.13.0",   "Windows + WSL2",  "Signal filtering and FFT"],
    ["TensorFlow",    "2.16.1",   "WSL2 (CUDA)",     "CNN-LSTM training and inference"],
    ["scikit-learn",  "1.5.0",    "WSL2",            "Metrics and preprocessing"],
    ["matplotlib",    "3.8.4",    "Windows",         "Static plot generation"],
]
story.append(make_table(dep_rows, [3.0*cm, 2.5*cm, 3.5*cm, 7.0*cm]))

# ---------------------------------------------------------------------------
# BUILD
# ---------------------------------------------------------------------------
build_pdf(story, OUTPUT)
print(f"PDF saved: {OUTPUT}")
