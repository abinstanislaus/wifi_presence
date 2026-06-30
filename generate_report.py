"""
Generates the internship technical report PDF for the WiFi CSI Presence Detector project.
Run: python3 generate_report.py
Output: Internship_Technical_Report_WiFi_Presence.pdf
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, ListFlowable, ListItem, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate
from reportlab.pdfgen import canvas
import datetime

OUTPUT = "Internship_Technical_Report_WiFi_Presence.pdf"

# ---------------------------------------------------------------------------
# Page layout with header / footer
# ---------------------------------------------------------------------------
PAGE_W, PAGE_H = A4
MARGIN = 2.5 * cm


class ReportCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        self._doc_title = kwargs.pop("doc_title", "")
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def _draw_header_footer(self, page_count):
        page_num = self._pageNumber
        # Skip header/footer on title page
        if page_num == 1:
            return
        self.saveState()
        # Header line
        self.setStrokeColor(colors.HexColor("#1a3c6b"))
        self.setLineWidth(0.8)
        self.line(MARGIN, PAGE_H - MARGIN + 0.3 * cm, PAGE_W - MARGIN, PAGE_H - MARGIN + 0.3 * cm)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#1a3c6b"))
        self.drawString(MARGIN, PAGE_H - MARGIN + 0.5 * cm, "WiFi CSI-Based Room Occupancy Detection System")
        self.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 0.5 * cm, "Internship Technical Report")
        # Footer line
        self.line(MARGIN, MARGIN - 0.3 * cm, PAGE_W - MARGIN, MARGIN - 0.3 * cm)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.gray)
        self.drawCentredString(PAGE_W / 2, MARGIN - 0.6 * cm, f"Page {page_num} of {page_count}")
        self.restoreState()


def build_pdf(story, output):
    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN + 0.6 * cm,
        bottomMargin=MARGIN + 0.2 * cm,
        title="Internship Technical Report – WiFi CSI Presence Detector",
        author="Intern",
    )
    doc.build(story, canvasmaker=lambda *a, **kw: ReportCanvas(*a, doc_title="WiFi Presence", **kw))


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
styles = getSampleStyleSheet()

BLUE = colors.HexColor("#1a3c6b")
LIGHT_BLUE = colors.HexColor("#dce8f7")
ACCENT = colors.HexColor("#2e7bcf")
GRAY = colors.HexColor("#555555")
LIGHT_GRAY = colors.HexColor("#f4f4f4")

def S(name, **kw):
    base = styles[name] if name in styles else styles["Normal"]
    return ParagraphStyle(name + "_custom_" + str(id(kw)), parent=base, **kw)

title_style = S("Title", fontSize=22, textColor=BLUE, leading=28, alignment=TA_CENTER, spaceAfter=6)
subtitle_style = S("Normal", fontSize=13, textColor=ACCENT, leading=18, alignment=TA_CENTER, spaceAfter=4)
center_style = S("Normal", fontSize=11, leading=15, alignment=TA_CENTER, spaceAfter=3)
center_small = S("Normal", fontSize=10, leading=13, alignment=TA_CENTER, textColor=GRAY)

h1_style = S("Heading1", fontSize=14, textColor=BLUE, leading=20, spaceBefore=18, spaceAfter=6,
             borderPad=4)
h2_style = S("Heading2", fontSize=12, textColor=ACCENT, leading=16, spaceBefore=12, spaceAfter=4)
h3_style = S("Heading3", fontSize=11, textColor=colors.HexColor("#1a5ca8"), leading=14,
             spaceBefore=8, spaceAfter=3)

body_style = S("Normal", fontSize=10.5, leading=16, alignment=TA_JUSTIFY, spaceAfter=6,
               textColor=colors.HexColor("#222222"))
body_left = S("Normal", fontSize=10.5, leading=16, alignment=TA_LEFT, spaceAfter=6,
              textColor=colors.HexColor("#222222"))
caption_style = S("Normal", fontSize=9, leading=12, alignment=TA_CENTER, textColor=GRAY,
                  spaceAfter=8, spaceBefore=2)
code_style = S("Code", fontSize=8.5, leading=13, fontName="Courier",
               backColor=LIGHT_GRAY, spaceAfter=6, spaceBefore=4,
               leftIndent=12, rightIndent=12)
bullet_style = S("Normal", fontSize=10.5, leading=16, leftIndent=16, spaceAfter=3,
                 textColor=colors.HexColor("#222222"))


def H1(text):
    num = text.split(".")[0] if text[0].isdigit() else ""
    return [
        Spacer(1, 0.15 * cm),
        HRFlowable(width="100%", thickness=1.5, color=BLUE, spaceAfter=4),
        Paragraph(text, h1_style),
    ]

def H2(text): return [Paragraph(text, h2_style)]
def H3(text): return [Paragraph(text, h3_style)]
def P(text):  return Paragraph(text, body_style)
def PL(text): return Paragraph(text, body_left)
def BR(h=0.3): return Spacer(1, h * cm)
def HR(): return HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey, spaceAfter=4)


def bullets(items, indent=0):
    elems = []
    for item in items:
        elems.append(Paragraph(f"&bull;&nbsp;&nbsp;{item}", bullet_style))
    return elems


def table(data, col_widths=None, header_row=True):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header_row else 0)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, 0), 9.5),
        ("ALIGN",      (0, 0), (-1, -1), "LEFT"),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME",   (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",   (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("GRID",       (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]
    if header_row:
        style += [("LINEBELOW", (0, 0), (-1, 0), 1.5, ACCENT)]
    t.setStyle(TableStyle(style))
    return t


def info_box(label, value):
    t = Table([[Paragraph(f"<b>{label}</b>", body_left),
                Paragraph(value, body_left)]],
              colWidths=[5 * cm, 10.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), LIGHT_BLUE),
        ("FONTNAME",   (0, 0), (0, 0), "Helvetica-Bold"),
        ("GRID",       (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]))
    return t


# ===========================================================================
# REPORT CONTENT
# ===========================================================================
story = []


# ---------------------------------------------------------------------------
# TITLE PAGE
# ---------------------------------------------------------------------------
story += [
    Spacer(1, 1.5 * cm),
    Paragraph("INTERNSHIP TECHNICAL REPORT", title_style),
    BR(0.4),
    HRFlowable(width="80%", thickness=2, color=ACCENT, spaceAfter=8, hAlign="CENTER"),
    BR(0.3),
    Paragraph("WiFi CSI-Based Room Occupancy Detection System", subtitle_style),
    BR(0.2),
    Paragraph(
        "A Deep Learning Approach to Non-Intrusive Presence Sensing<br/>"
        "Using Wi-Fi Channel State Information and CNN-LSTM Networks",
        center_small,
    ),
    BR(1.2),
]

info_rows = [
    ("Project Title",   "WiFi CSI-Based Room Occupancy Detection System"),
    ("Intern Name",     "Abinstanislaus"),
    ("Email",           "abinstanislaus1812@gmail.com"),
    ("Repository",      "github.com/abinstanislaus/wifi_presence"),
    ("Technology Stack","Python · PyQt5 · TensorFlow · ESP32 · WSL2 · CUDA"),
    ("Report Date",     datetime.date.today().strftime("%B %d, %Y")),
]

for label, value in info_rows:
    story.append(info_box(label, value))
    story.append(BR(0.1))

story += [
    BR(1.5),
    HRFlowable(width="80%", thickness=1, color=BLUE, hAlign="CENTER"),
    BR(0.3),
    Paragraph("Submitted in partial fulfillment of the internship requirements", center_small),
    PageBreak(),
]


# ---------------------------------------------------------------------------
# DECLARATION
# ---------------------------------------------------------------------------
story += H1("Declaration")
story += [
    P("I hereby declare that this technical report titled <b>\"WiFi CSI-Based Room Occupancy "
      "Detection System\"</b> is an original work carried out by me during my internship period. "
      "The project, its design, implementation, and the results presented in this report are "
      "entirely my own work, except where acknowledged."),
    P("I further declare that this report has not been submitted, in full or in part, for any "
      "other degree, certificate, or award at this or any other institution."),
    BR(1.2),
    Paragraph("Signature: ___________________________", body_left),
    BR(0.2),
    Paragraph("Name: Abinstanislaus", body_left),
    BR(0.2),
    Paragraph(f"Date: {datetime.date.today().strftime('%B %d, %Y')}", body_left),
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
    BR(0.3),
    Paragraph("<b>Keywords:</b> WiFi CSI, Channel State Information, Occupancy Detection, "
              "CNN-LSTM, Deep Learning, ESP32, Signal Processing, PyQt5, Smart Building",
              body_left),
    PageBreak(),
]


# ---------------------------------------------------------------------------
# TABLE OF CONTENTS (manual)
# ---------------------------------------------------------------------------
story += H1("Table of Contents")

toc_data = [
    ["Section", "Title", "Page"],
    ["1", "Introduction", "—"],
    ["2", "Objectives", "—"],
    ["3", "Literature Survey and Background", "—"],
    ["4", "System Architecture", "—"],
    ["5", "Hardware Design and Firmware", "—"],
    ["6", "Signal Processing Pipeline", "—"],
    ["7", "Feature Extraction", "—"],
    ["8", "Deep Learning Model", "—"],
    ["9", "Desktop Application (GUI)", "—"],
    ["10", "Results and Discussion", "—"],
    ["11", "Conclusion", "—"],
    ["12", "Future Work", "—"],
    ["References", "", "—"],
]
story.append(table(toc_data, col_widths=[2 * cm, 12 * cm, 2 * cm]))
story.append(PageBreak())


# ---------------------------------------------------------------------------
# 1. INTRODUCTION
# ---------------------------------------------------------------------------
story += H1("1. Introduction")
story += [
    P("Room occupancy detection — knowing how many people are in a space at any given time — "
      "is a fundamental enabling technology for smart buildings, energy-efficient HVAC control, "
      "intelligent lighting, security systems, and assisted-living environments. Traditional "
      "approaches rely on passive infrared (PIR) motion sensors, cameras, CO₂ sensors, or "
      "dedicated ultrasonic emitters. Each of these solutions has notable drawbacks: PIR "
      "sensors cannot count people; cameras raise serious privacy concerns; CO₂ sensors react "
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
story += bullets([
    "Design and implement a complete WiFi CSI acquisition pipeline using an ESP32 microcontroller "
    "and the ESP-IDF CSI callback API, capturing 100+ subcarrier I/Q pairs at 100 Hz.",
    "Develop a robust signal processing chain (Hampel outlier filter + zero-phase Butterworth "
    "low-pass filter) to clean raw CSI data before feature extraction.",
    "Engineer a compact 5-parameter per-subcarrier feature set (amplitude variance, phase "
    "variance, mean amplitude, inter-subcarrier correlation, motion-band FFT energy) that "
    "encodes occupancy-relevant information in a CNN-LSTM-compatible tensor.",
    "Train a CNN-LSTM deep learning model to classify four occupancy levels (0–3 persons) "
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
    P("The system is organised into four layers that communicate through well-defined "
      "interfaces. Figure 4.1 below summarises the end-to-end data flow."),
    BR(0.2),
]

arch_data = [
    ["Layer", "Component", "Technology", "Role"],
    ["Embedded", "ESP32 Firmware", "C++ / ESP-IDF", "CSI capture @ 100 Hz, UDP trigger, serial output"],
    ["Acquisition", "SerialReader + PacketSender", "Python / pyserial", "Parse I/Q data, trigger ESP32, feed buffers"],
    ["Processing", "Hampel + Butterworth + FeatureExtractor", "Python / NumPy / SciPy", "Filter noise, extract 5-param feature tensors"],
    ["ML", "CNN-LSTM + Trainer + InferenceWorker", "TensorFlow / CUDA (WSL2)", "Train model, GPU inference, write JSON progress"],
    ["Presentation", "PyQt5 GUI (5 tabs)", "PyQt5 / pyqtgraph", "Record, train, evaluate, infer — all in one app"],
]
story.append(table(arch_data, col_widths=[2.8 * cm, 4.2 * cm, 3.5 * cm, 6 * cm]))
story += [
    BR(0.2),
    Paragraph("Table 4.1 – System layer overview", caption_style),
    BR(0.3),
    P("The Windows host machine runs the PyQt5 GUI and the data acquisition layer. GPU-heavy "
      "operations (training and inference) are offloaded to a WSL2 Ubuntu 22.04 environment "
      "where CUDA-enabled TensorFlow is installed. Communication between the Windows host and "
      "WSL2 uses subprocess pipes: JSON files for training progress and a length-prefixed "
      "binary protocol for live inference."),
]


# ---------------------------------------------------------------------------
# 5. HARDWARE AND FIRMWARE
# ---------------------------------------------------------------------------
story += H1("5. Hardware Design and Firmware")
story += H2("5.1 Hardware Components")
story += bullets([
    "<b>ESP32 WROOM/WROVER</b> — Main sensing node. Connects to the router as a WiFi station "
    "and sniffs CSI from all passing frames.",
    "<b>WiFi Router (any 2.4 GHz / 5 GHz 802.11n router)</b> — Acts as the CSI source. "
    "No modification required.",
    "<b>Windows Laptop with NVIDIA GPU</b> — Runs the GUI, data acquisition, and WSL2 "
    "GPU training.",
    "<b>USB-Serial Cable</b> — Connects ESP32 UART0 to the laptop at 921600 baud.",
])
story += H2("5.2 ESP32 Firmware (csi_capture.ino)")
story += [
    P("The firmware performs the following at startup: initialises serial at 921600 baud, "
      "connects to the router in Station (STA) mode using WPA2-PSK (with explicit PMF "
      "configuration for WPA3 transition compatibility), starts a UDP listener on port 12345, "
      "and registers a CSI callback using esp_wifi_set_csi_rx_cb()."),
    P("The CSI configuration captures LLTF (52 subcarriers) and HT-LTF (56 subcarriers) "
      "fields and merges them, resulting in approximately 108 complex subcarrier measurements "
      "per frame. On each trigger packet received over UDP, the ESP32 enables CSI collection "
      "and outputs each frame as a comma-separated line: "
      "<i>timestamp, r₀, i₀, r₁, i₁, …, rₙ, iₙ</i>."),
]

fw_data = [
    ["Parameter", "Value"],
    ["Baud Rate", "921600"],
    ["UDP Trigger Port", "12345"],
    ["CSI Fields", "LLTF + HT-LTF"],
    ["Subcarriers", "~108 complex pairs"],
    ["Sample Rate", "100 Hz"],
    ["Output Format", "CSV (timestamp + I/Q pairs)"],
]
story.append(table(fw_data, col_widths=[7.5 * cm, 8 * cm]))
story += [BR(0.2), Paragraph("Table 5.1 – Firmware parameters", caption_style)]


# ---------------------------------------------------------------------------
# 6. SIGNAL PROCESSING PIPELINE
# ---------------------------------------------------------------------------
story += H1("6. Signal Processing Pipeline")
story += [
    P("Raw CSI data contains impulsive noise from packet collisions, multipath "
      "interference, and hardware transients, as well as high-frequency RF noise that is "
      "unrelated to human motion. A two-stage filter chain removes these artefacts before "
      "feature extraction."),
]
story += H2("6.1 Hampel Outlier Filter")
story += [
    P("The Hampel filter operates on a sliding window of 21 samples (210 ms at 100 Hz) "
      "per subcarrier column. For each centre sample, it computes the local median and the "
      "normalised median absolute deviation (1.4826 × MAD ≈ σ). Any sample more than 3σ "
      "from the local median is classified as an outlier and replaced by that median."),
    P("This robust estimator handles impulsive disturbances that a simple low-pass filter "
      "cannot remove without smearing the signal. Edge samples are handled with symmetric "
      "padding to avoid boundary artefacts."),
]
story += H2("6.2 Butterworth Low-Pass Filter")
story += [
    P("After outlier removal, a 4th-order zero-phase Butterworth low-pass filter is applied "
      "independently to amplitude and phase channels using scipy.signal.filtfilt (forward-"
      "backward filtering to achieve zero phase distortion):"),
]
story += bullets([
    "<b>Amplitude channel:</b> cutoff 20 Hz — passes human motion (0.1–3 Hz), breathing "
    "(0.3–0.7 Hz), and slow position changes while removing high-frequency RF artefacts.",
    "<b>Phase channel:</b> cutoff 10 Hz — tighter cutoff because phase noise has a broader "
    "spectrum than amplitude noise due to path-length sensitivity at millimetre scale.",
])

filter_data = [
    ["Filter", "Type", "Order", "Cutoff", "Purpose"],
    ["Hampel", "Sliding median", "N/A", "3σ, 21-sample window", "Impulsive outlier removal"],
    ["Butterworth (Amplitude)", "Zero-phase IIR", "4", "20 Hz", "RF noise suppression"],
    ["Butterworth (Phase)", "Zero-phase IIR", "4", "10 Hz", "Phase noise suppression"],
]
story.append(BR(0.2))
story.append(table(filter_data, col_widths=[4 * cm, 3.2 * cm, 1.8 * cm, 3.5 * cm, 4 * cm]))
story += [BR(0.2), Paragraph("Table 6.1 – Signal processing stages", caption_style)]


# ---------------------------------------------------------------------------
# 7. FEATURE EXTRACTION
# ---------------------------------------------------------------------------
story += H1("7. Feature Extraction")
story += [
    P("Each 2-second window of filtered CSI (200 samples × 108 subcarriers) is divided into "
      "10 non-overlapping sub-windows of 20 samples (200 ms each). For each sub-window and "
      "each subcarrier, five scalar features are computed, yielding a tensor of shape "
      "[10 sub-windows × N_subcarriers × 5 features] per sequence. Windows overlap by 50% "
      "to provide temporal continuity."),
    BR(0.2),
]

feat_data = [
    ["Feature", "Formula / Method", "Physical Meaning"],
    ["Amplitude Variance", "Var(|H_k|) over 20-sample sub-window",
     "Higher variance → more movement; scales with occupancy"],
    ["Phase Variance", "Var(∠H_k) over 20-sample sub-window",
     "mm-level path-length sensitivity; unique per-person signature"],
    ["Mean Amplitude", "Mean(|H_k|) over 20-sample sub-window",
     "Baseline attenuation; body absorption increases with count"],
    ["Inter-subcarrier Correlation", "Pearson r between adjacent subcarrier amplitudes",
     "Multiple people decorrelate channel responses across subcarriers"],
    ["Motion-band FFT Energy", "Sum of |FFT|² in 0.5–3 Hz band",
     "Periodicity of human breathing (0.3–0.7 Hz) and walking (~2 Hz)"],
]
story.append(table(feat_data, col_widths=[3.8 * cm, 5.5 * cm, 6.2 * cm]))
story += [BR(0.2), Paragraph("Table 7.1 – Feature set description", caption_style)]


# ---------------------------------------------------------------------------
# 8. DEEP LEARNING MODEL
# ---------------------------------------------------------------------------
story += H1("8. Deep Learning Model")
story += H2("8.1 Architecture")
story += [
    P("The model is a CNN-LSTM hybrid that learns both the spatial structure across "
      "subcarriers and the temporal evolution of those patterns over 2 seconds."),
    BR(0.15),
]

arch_model = [
    ["Stage", "Layer", "Output Shape", "Parameters"],
    ["Input", "—", "(batch, 10, N_sub, 5)", "—"],
    ["Spatial (×10)", "TimeDistributed Conv1D(64, k=3) + BN", "(batch, 10, N_sub, 64)", "~20 K"],
    ["Spatial (×10)", "TimeDistributed Conv1D(128, k=3) + BN + MaxPool", "(batch, 10, N_sub//2, 128)", "~50 K"],
    ["Spatial (×10)", "TimeDistributed Flatten", "(batch, 10, N_sub//2 × 128)", "—"],
    ["Temporal", "LSTM(128, return_sequences=True)", "(batch, 10, 128)", "~133 K"],
    ["Temporal", "LSTM(64)", "(batch, 64)", "~49 K"],
    ["Head", "Dense(64, relu) + Dropout(0.3)", "(batch, 64)", "~4 K"],
    ["Output", "Dense(4, softmax)", "(batch, 4)", "260"],
]
story.append(table(arch_model, col_widths=[2.8 * cm, 5.5 * cm, 4.2 * cm, 3 * cm]))
story += [BR(0.2), Paragraph("Table 8.1 – CNN-LSTM model architecture", caption_style)]

story += H2("8.2 Training Strategy")
story += bullets([
    "<b>Loss Function:</b> Focal Loss (γ=2) + Label Smoothing (ε=0.1). Focal loss "
    "down-weights easy examples and focuses training on hard boundary cases (e.g. 2 vs 3 "
    "persons). Label smoothing handles noisy manual annotations.",
    "<b>Class Weighting:</b> Per-class weights [1.0, 1.5, 2.0, 2.5] compensate for class "
    "imbalance (vacant most common, 3-person rarest).",
    "<b>Optimiser:</b> AdamW (β₁=0.9, β₂=0.999, weight_decay=1e-4) with linear LR "
    "warmup from 1e-6 → 1e-3 over 5 epochs.",
    "<b>Callbacks:</b> ReduceLROnPlateau (factor=0.5, patience=15) and EarlyStopping "
    "(patience=30, restore best weights).",
    "<b>Maximum Epochs:</b> 150, Batch size: 32.",
])

story += H2("8.3 Data Augmentation")
story += [
    P("To improve generalisation across different room layouts and recording sessions, "
      "the training set is augmented by a factor of 3 (resulting in 4× total data) "
      "using four independent strategies applied to every sample:"),
]
story += bullets([
    "<b>Gaussian Noise Injection</b> (σ = 0.5–2% of signal amplitude) — simulates "
    "measurement noise and hardware variation.",
    "<b>Amplitude Scaling</b> (0.85–1.15×) — simulates person-position and "
    "room-geometry variation.",
    "<b>Temporal Shift</b> (±2 sub-windows) — simulates window boundary misalignment "
    "during inference.",
    "<b>Subcarrier Dropout</b> (10% of subcarriers zeroed) — simulates narrowband "
    "interference from competing devices.",
])

story += H2("8.4 Inference Pipeline")
story += [
    P("During live inference, the Windows GUI accumulates filtered CSI into a ring buffer, "
      "extracts a feature tensor every 500 ms, serialises it using struct.pack, and sends it "
      "over a binary pipe to an inference_worker.py process running in WSL2. The worker loads "
      "the saved model.keras file, calls model.predict(), and returns the four-class softmax "
      "probability vector over the same pipe. The round-trip latency is approximately 50–80 ms "
      "on a system with an NVIDIA GPU."),
    PageBreak(),
]


# ---------------------------------------------------------------------------
# 9. DESKTOP APPLICATION
# ---------------------------------------------------------------------------
story += H1("9. Desktop Application (GUI)")
story += [
    P("The PyQt5 application (gui/main.py) provides a five-tab workflow covering every stage "
      "from raw data capture to live occupancy prediction. The main window includes a room-name "
      "input field, a COM-port selector, a Connect/Disconnect button, and a live sample-rate "
      "status bar. A 50 ms timer drains the serial reader queue and routes CSI data to the "
      "active tab's plot and always to the inference buffer."),
    BR(0.15),
]

tab_data = [
    ["Tab", "Key Features"],
    ["Record", "Class selector (0–3 persons), countdown pre/post timers (10s/3s), live CSI "
               "waterfall plot, per-class sample count summary, saves .npy dataset files."],
    ["Train", "Dataset summary, hyperparameter controls (epochs, LR, batch, warmup, patience, "
              "augment factor), live loss/accuracy plots (pyqtgraph), 6-cell metrics grid, "
              "epoch progress bar. Launches trainer.py in WSL2 via subprocess."],
    ["Metrics", "Post-training confusion matrix heatmap (colour-coded 4×4), per-class "
                "precision/recall/F1/support table, overall accuracy banner."],
    ["Test", "Offline model evaluation against any dataset folder; per-class confidence bars, "
             "accuracy score, confusion matrix. Runs in background thread."],
    ["Inference", "Live occupancy prediction mode (every 500 ms) and timed test-session mode "
                  "(pre-timer → recording → post-timer → accuracy report). Binary pipe to WSL2."],
]
story.append(table(tab_data, col_widths=[2.5 * cm, 13 * cm]))
story += [BR(0.2), Paragraph("Table 9.1 – GUI tab summary", caption_style)]


# ---------------------------------------------------------------------------
# 10. RESULTS AND DISCUSSION
# ---------------------------------------------------------------------------
story += H1("10. Results and Discussion")
story += H2("10.1 System Performance Overview")
story += [
    P("The system successfully classifies room occupancy into four categories (Vacant, "
      "1 Person, 2 Persons, 3 Persons) using only WiFi CSI signals. Key performance "
      "characteristics observed during development and testing are summarised below."),
]

perf_data = [
    ["Metric", "Value / Observation"],
    ["CSI Sample Rate", "100 Hz (stable via UDP trigger)"],
    ["Serial Throughput", "921600 baud, ~108 subcarriers/frame, no frame drops observed"],
    ["Training Time (GPU)", "~15–30 minutes for 150 epochs on augmented dataset"],
    ["Inference Latency (GPU)", "~50–80 ms per prediction (binary pipe, WSL2)"],
    ["Feature Tensor Shape", "[10 sub-windows × ~108 subcarriers × 5 features]"],
    ["Data Augmentation Multiplier", "4× (3 augmented + 1 original per sample)"],
    ["Classes", "4 (Vacant / 1 Person / 2 Persons / 3 Persons)"],
]
story.append(table(perf_data, col_widths=[5.5 * cm, 10 * cm]))
story += [BR(0.2), Paragraph("Table 10.1 – System performance summary", caption_style)]

story += H2("10.2 Signal Processing Effectiveness")
story += [
    P("The Hampel filter effectively removes impulsive spikes caused by packet collisions "
      "without smearing the motion signal. The subsequent Butterworth filter eliminates "
      "high-frequency RF noise while preserving the 0.1–3 Hz human motion band. Together, "
      "the two-stage pipeline produces clean, consistent feature tensors that generalise "
      "across recording sessions."),
]

story += H2("10.3 Model Design Justifications")
story += bullets([
    "The <b>TimeDistributed Conv1D</b> layers learn which groups of adjacent subcarriers "
    "activate together — a spatial signature specific to a given number of people and their "
    "positions.",
    "The <b>LSTM layers</b> learn how those spatial patterns evolve over the 2-second window — "
    "capturing rhythmic motion such as breathing or subtle weight shifts.",
    "<b>Focal loss</b> was essential for handling the 2-person vs 3-person boundary, which "
    "produces very similar CSI distortions; the focal term forces the model to attend to "
    "these hard examples.",
    "<b>Data augmentation</b> prevents the model from overfitting to a specific room "
    "geometry or recording session, improving transfer to new environments.",
])

story += H2("10.4 Limitations")
story += bullets([
    "Performance degrades significantly if the router firmware or environment changes "
    "between training and deployment (environment sensitivity is a known CSI challenge).",
    "The system is trained per-room: a new room requires re-recording and re-training.",
    "Occupancy counting above 3 persons is not supported in the current implementation.",
    "The binary pipe to WSL2 introduces ~50–80 ms latency; a native Windows TensorFlow "
    "build could reduce this to <10 ms.",
])


# ---------------------------------------------------------------------------
# 11. CONCLUSION
# ---------------------------------------------------------------------------
story += H1("11. Conclusion")
story += [
    P("This internship project successfully delivered a complete, end-to-end WiFi CSI-based "
      "occupancy detection system, demonstrating competency across the full hardware-to-AI "
      "software stack. The project encompassed:"),
]
story += bullets([
    "Embedded firmware development for ESP32 using the ESP-IDF WiFi CSI API.",
    "Real-time serial data acquisition and UDP synchronisation at 100 Hz.",
    "Digital signal processing using Hampel outlier filtering and zero-phase Butterworth "
    "low-pass filtering.",
    "Domain-driven feature engineering that encodes occupancy-sensitive information from "
    "raw I/Q CSI samples.",
    "CNN-LSTM deep learning model design, training, and evaluation with advanced techniques "
    "(focal loss, label smoothing, AdamW, data augmentation).",
    "Cross-platform desktop GUI development integrating all workflow stages into a "
    "production-quality PyQt5 application.",
    "WSL2-based GPU acceleration with a custom inter-process binary protocol for live inference.",
])
story += [
    BR(0.2),
    P("The resulting system is privacy-preserving, non-intrusive, and requires only "
      "commodity WiFi hardware — properties that make it directly applicable to smart "
      "home, commercial building, and healthcare facility scenarios."),
]


# ---------------------------------------------------------------------------
# 12. FUTURE WORK
# ---------------------------------------------------------------------------
story += H1("12. Future Work")
story += bullets([
    "<b>Environment-Adaptive Training:</b> Implement transfer learning or domain adaptation "
    "techniques to reduce the need for full per-room re-training.",
    "<b>Expanded Occupancy Range:</b> Extend classification to 5+ persons using more "
    "subcarrier diversity (5 GHz band) or multi-antenna (MIMO) CSI.",
    "<b>Edge Deployment:</b> Port the inference pipeline to run directly on a Raspberry Pi "
    "or similar edge device, eliminating the Windows laptop dependency.",
    "<b>Continuous Learning:</b> Implement online fine-tuning so the model adapts "
    "incrementally as the environment changes over time.",
    "<b>Multi-Room Fusion:</b> Aggregate CSI from multiple ESP32 nodes distributed around "
    "a building for floor-level occupancy mapping.",
    "<b>Native Windows TensorFlow:</b> Replace the WSL2 binary pipe with native GPU "
    "inference to reduce latency below 10 ms.",
    "<b>Localisation:</b> Extend beyond counting to estimating approximate positions of "
    "occupants using angle-of-arrival CSI techniques.",
])
story.append(PageBreak())


# ---------------------------------------------------------------------------
# REFERENCES
# ---------------------------------------------------------------------------
story += H1("References")

refs = [
    '[1] S. Yousefi, H. Narui, S. Dayal, S. Ermon, and S. Valaee, "A Survey on Behavior '
    'Recognition Using WiFi Channel State Information," IEEE Communications Magazine, '
    'vol. 55, no. 10, pp. 98-104, 2017.',
    '[2] W. Wang, A. X. Liu, M. Shahzad, K. Ling, and S. Lu, "Understanding and Modeling '
    'of WiFi Signal Based Human Activity Recognition," in Proc. ACM MobiCom, 2015.',
    '[3] Z. Yang, Z. Zhou, and Y. Liu, "From RSSI to CSI: Indoor Localization via Channel '
    'Response," ACM Computing Surveys, vol. 46, no. 2, 2013.',
    '[4] Espressif Systems, "ESP-IDF Programming Guide: WiFi CSI," Espressif Docs, 2023. '
    '[Online]. Available: https://docs.espressif.com/projects/esp-idf/',
    '[5] Espressif Systems, "ESP-CSI: WiFi CSI Example and Tools," GitHub Repository, 2022. '
    '[Online]. Available: https://github.com/espressif/esp-csi',
    '[6] Y. Ma, G. Zhou, and S. Wang, "WiFi Sensing with Channel State Information: A '
    'Survey," ACM Computing Surveys, vol. 52, no. 3, 2019.',
    '[7] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollar, "Focal Loss for Dense '
    'Object Detection," in Proc. IEEE ICCV, 2017.',
    '[8] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in Proc. '
    'ICLR, 2019.',
    '[9] F. Chollet, Deep Learning with Python, 2nd ed. Manning Publications, 2021.',
    '[10] PyQt5 Documentation, Riverbank Computing Ltd., 2023. '
    '[Online]. Available: https://www.riverbankcomputing.com/software/pyqt/',
]

for ref in refs:
    story.append(Paragraph(ref, S("Normal", fontSize=9.5, leading=14, spaceAfter=5,
                                   leftIndent=10, firstLineIndent=-10,
                                   textColor=colors.HexColor("#222222"))))

story.append(PageBreak())


# ---------------------------------------------------------------------------
# APPENDIX
# ---------------------------------------------------------------------------
story += H1("Appendix A: Project File Structure")
story += [
    P("The repository is organised as follows:"),
    BR(0.1),
]

structure = """\
wifi_presence/
├── esp32/
│   └── csi_capture/
│       ├── csi_capture.ino        # ESP32 firmware (C++ / ESP-IDF)
│       └── config.h               # WiFi credentials (user-edited)
├── backend/
│   ├── daq/
│   │   ├── serial_reader.py       # Threaded CSI acquisition from serial
│   │   └── packet_sender.py       # UDP trigger to ESP32 @ 100 Hz
│   ├── preprocessing/
│   │   ├── hampel_filter.py       # Sliding-median outlier removal
│   │   ├── butterworth_filter.py  # Zero-phase low-pass filter
│   │   └── feature_extractor.py   # 5-parameter CNN-LSTM feature tensors
│   ├── model/
│   │   ├── cnn_lstm.py            # Model definition (CNN-LSTM)
│   │   ├── focal_loss.py          # FocalLoss + LabelSmoothing custom loss
│   │   ├── augmentation.py        # 4-strategy data augmentation
│   │   └── trainer.py             # Full training pipeline (WSL2)
│   ├── wsl_bridge.py              # Windows→WSL2 subprocess bridge
│   └── inference_worker.py        # Binary-pipe GPU inference server
├── gui/
│   ├── main.py                    # Main PyQt5 window (5-tab layout)
│   ├── tabs/
│   │   ├── record_tab.py          # Data recording workflow
│   │   ├── train_tab.py           # Training launch + live plots
│   │   ├── metrics_tab.py         # Confusion matrix + F1 display
│   │   ├── test_tab.py            # Offline evaluation
│   │   └── inference_tab.py       # Live inference + test sessions
│   └── widgets/
│       ├── csi_live_plot.py       # Waterfall heatmap + variance bar
│       ├── confidence_bars.py     # Per-class softmax probability bars
│       └── countdown_timer.py     # Animated pre/post timer widget
├── datasets/{room}/               # Recorded .npy class files
├── models/{room}/model.keras      # Trained model checkpoints
├── progress/training_progress.json
├── requirements_windows.txt
├── requirements_wsl2.txt
└── README.md"""

story.append(Paragraph(structure.replace("\n", "<br/>").replace(" ", "&nbsp;"), code_style))

story += H1("Appendix B: Dependencies")

dep_data = [
    ["Package", "Version", "Environment", "Purpose"],
    ["PyQt5", "5.15.10", "Windows", "Desktop GUI framework"],
    ["pyqtgraph", "0.13.7", "Windows", "Real-time CSI plotting"],
    ["pyserial", "3.5", "Windows", "ESP32 serial communication"],
    ["NumPy", "1.26.4", "Windows + WSL2", "Array operations"],
    ["SciPy", "1.13.0", "Windows + WSL2", "Signal filtering, FFT"],
    ["TensorFlow", "2.16.1", "WSL2 (CUDA)", "CNN-LSTM training & inference"],
    ["scikit-learn", "1.5.0", "WSL2", "Metrics, preprocessing"],
    ["matplotlib", "3.8.4", "Windows", "Static plots"],
]
story.append(table(dep_data, col_widths=[3.2 * cm, 2.5 * cm, 3 * cm, 6.8 * cm]))

# ---------------------------------------------------------------------------
# BUILD
# ---------------------------------------------------------------------------
build_pdf(story, OUTPUT)
print(f"PDF saved: {OUTPUT}")
