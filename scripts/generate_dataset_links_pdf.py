import os
import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

REPO_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = REPO_ROOT / "SatQuery_AI_Dataset_Links_and_Documentation.pdf"
MD_PATH = REPO_ROOT / "SatQuery_AI_Dataset_Links_and_Documentation.md"
TXT_PATH = REPO_ROOT / "SatQuery_AI_Dataset_Links_and_Documentation.txt"

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#4A5568"))

        # Header (Pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, letter[1] - 36, "SatQuery AI: Official Benchmark & Training Datasets Documentation")
            self.drawRightString(letter[0] - 54, letter[1] - 36, "SIH26167 — ISRO Space Technology")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(54, letter[1] - 42, letter[0] - 54, letter[1] - 42)

        # Footer (All pages)
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(54, 46, letter[0] - 54, 46)
        self.drawString(54, 32, "Confidential & Verified Academic / Competition Submission Document")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 54, 32, page_str)
        self.restoreState()


def build_pdf():
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=14
    )

    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#2B6CB0")
    )

    h1_style = ParagraphStyle(
        "DocH1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1A365D"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        "DocH2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#2C5282"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=4
    )

    url_style = ParagraphStyle(
        "DocURL",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2B6CB0"),
        spaceAfter=3
    )

    th_style = ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white
    )

    tb_style = ParagraphStyle(
        "TableBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#2D3748")
    )

    tb_bold_style = ParagraphStyle(
        "TableBodyBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#1A365D")
    )

    elements = []

    # Title & Header
    elements.append(Paragraph("SatQuery AI — Benchmark & Training Datasets Reference", title_style))
    elements.append(Paragraph("<b>Official Remote-Sensing Datasets, Provenance Manifest & Public Access Endpoints</b>", subtitle_style))

    # Meta banner table
    meta_data = [
        [
            Paragraph("<b>Problem Statement:</b> SIH26167 (ISRO — Space Technology)", meta_style),
            Paragraph("<b>System:</b> SatQuery AI v2.0 Production Release", meta_style)
        ],
        [
            Paragraph("<b>Primary Domain:</b> Multimodal Remote Sensing (Optical & SAR)", meta_style),
            Paragraph("<b>Target Evaluation:</b> 90%+ End-to-End System Reliability", meta_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[250, 254])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#BEE3F8")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 10))

    # Section 1: Executive Summary
    elements.append(Paragraph("1. Executive Overview & Dataset Architecture", h1_style))
    elements.append(Paragraph(
        "SatQuery AI integrates five peer-reviewed remote-sensing datasets to train, calibrate, and rigorously evaluate "
        "its specialized analytical components across multi-spectral optical, polarimetric synthetic aperture radar (SAR), "
        "and vision-language reasoning domains. Below is the master repository index for submission verification.",
        body_style
    ))
    elements.append(Spacer(1, 6))

    # Section 2: Master Dataset Table
    elements.append(Paragraph("2. Master Dataset Directory & Primary Endpoints", h1_style))
    
    table_headers = [
        Paragraph("Capability / Task", th_style),
        Paragraph("Benchmark Dataset", th_style),
        Paragraph("Sensor Modality", th_style),
        Paragraph("Scale / Split", th_style),
        Paragraph("Official Public Access URL", th_style)
    ]

    dataset_rows = [
        [
            Paragraph("<b>Land Cover & Multimodal Fusion</b>", tb_style),
            Paragraph("<b>BigEarthNet-14k (MM)</b>", tb_bold_style),
            Paragraph("Sentinel-2 MSI (Optical) +<br/>Sentinel-1 C-SAR (Radar)", tb_style),
            Paragraph("10,428 patches<br/>(7,180 train / 3,248 test)", tb_style),
            Paragraph('<font color="#2B6CB0"><u>https://huggingface.co/datasets/narendraaironi/bigearthnet-14k</u></font>', tb_style)
        ],
        [
            Paragraph("<b>Bitemporal Change Detection</b>", tb_style),
            Paragraph("<b>OSCD (Onera Satellite Change Detection)</b>", tb_bold_style),
            Paragraph("Sentinel-2 MSI Optical Pairs<br/>(10m GSD, B2/B3/B4/B8)", tb_style),
            Paragraph("24 Megapixel Scenes<br/>(14 train / 10 held-out)", tb_style),
            Paragraph('<font color="#2B6CB0"><u>https://huggingface.co/datasets/blanchon/OSCD_RGB</u></font>', tb_style)
        ],
        [
            Paragraph("<b>Visual Grounding & Counting</b>", tb_style),
            Paragraph("<b>DIOR-RSVG</b>", tb_bold_style),
            Paragraph("High-Res Optical Satellite<br/>(0.5m – 2.0m GSD, 20 Classes)", tb_style),
            Paragraph("38,320 Referring Queries<br/>(17,402 unique scenes)", tb_style),
            Paragraph('<font color="#2B6CB0"><u>https://huggingface.co/datasets/pzhang1990/DIOR-RSVG</u></font>', tb_style)
        ],
        [
            Paragraph("<b>Scene Description & Captioning</b>", tb_style),
            Paragraph("<b>RSICD</b>", tb_bold_style),
            Paragraph("High-Res Satellite & Aerial Optical<br/>(30 Land Cover Classes)", tb_style),
            Paragraph("10,921 Images /<br/>54,605 Captions", tb_style),
            Paragraph('<font color="#2B6CB0"><u>https://huggingface.co/datasets/arampacha/rsicd</u></font>', tb_style)
        ],
        [
            Paragraph("<b>Visual Question Answering (VQA)</b>", tb_style),
            Paragraph("<b>RSVQA (LR & HR)</b>", tb_bold_style),
            Paragraph("Sentinel-2 MSI & Aerial Imagery<br/>(Binary, Presence, Comparison)", tb_style),
            Paragraph("10,600 Q&A Pairs<br/>(1,200 val / 2,000 test)", tb_style),
            Paragraph('<font color="#2B6CB0"><u>https://zenodo.org/records/6344334</u></font>', tb_style)
        ],
        [
            Paragraph("<b>System Validation Suite</b>", tb_style),
            Paragraph("<b>SatQuery E2E Benchmark Suite</b>", tb_bold_style),
            Paragraph("Multi-Modal, Multi-Specialist<br/>Curated Evaluation Scenarios", tb_style),
            Paragraph("100 Val / 100 Test<br/>Independent Scenarios", tb_style),
            Paragraph('Internal Benchmark Manifest<br/><i>(artifacts/benchmarks/)</i>', tb_style)
        ]
    ]

    master_table = Table([table_headers] + dataset_rows, colWidths=[90, 100, 110, 84, 120])
    master_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("PADDING", (0, 0), (-1, -1), 4.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ]))
    elements.append(master_table)
    elements.append(Spacer(1, 10))

    # Section 3: Detailed Dataset Profiles
    elements.append(Paragraph("3. Detailed Dataset Specifications & Direct Links", h1_style))

    # 3.1 BigEarthNet-14k
    elements.append(Paragraph("3.1 BigEarthNet-14k (Multimodal SAR & Optical Land Cover)", h2_style))
    elements.append(Paragraph(
        "<b>Description:</b> Multi-sensor benchmark comprising paired Sentinel-2 (optical multi-spectral) and "
        "Sentinel-1 (dual-polarization VV+VH C-band SAR) image patches, mapped to the standard 16-class reBEN taxonomy.<br/>"
        "<b>Modality:</b> 12 Sentinel-2 MSI spectral bands + 2 Sentinel-1 SAR polarimetric backscatter channels.<br/>"
        "<b>Primary Endpoint:</b> <font color='#2B6CB0'><u>https://huggingface.co/datasets/narendraaironi/bigearthnet-14k</u></font><br/>"
        "<b>Official Benchmark Portal:</b> <font color='#2B6CB0'><u>https://bigearth.net/</u></font><br/>"
        "<b>License:</b> CDLA-Permissive-1.0 (Open Academic & Commercial Research).",
        body_style
    ))
    elements.append(Spacer(1, 4))

    # 3.2 OSCD
    elements.append(Paragraph("3.2 OSCD — Onera Satellite Change Detection", h2_style))
    elements.append(Paragraph(
        "<b>Description:</b> Pixel-level registered bi-temporal Sentinel-2 optical imagery across 24 global cities "
        "specifically designed to evaluate surface change detection algorithms without synthetic artifacts.<br/>"
        "<b>Modality:</b> 10m Ground Sampling Distance (GSD) Optical bands (B2 Blue, B3 Green, B4 Red, B8 Near-Infrared).<br/>"
        "<b>Primary Endpoint:</b> <font color='#2B6CB0'><u>https://huggingface.co/datasets/blanchon/OSCD_RGB</u></font><br/>"
        "<b>IEEE DataPort Archive:</b> <font color='#2B6CB0'><u>https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection</u></font><br/>"
        "<b>License:</b> Open Access Academic Research (Daudt et al., IGARSS 2018).",
        body_style
    ))
    elements.append(Spacer(1, 4))

    # 3.3 DIOR-RSVG
    elements.append(Paragraph("3.3 DIOR-RSVG (High-Resolution Visual Grounding & Counting)", h2_style))
    elements.append(Paragraph(
        "<b>Description:</b> Benchmark for referring expression localization and object detection in optical satellite scenes, "
        "featuring 38,320 grounded queries across 20 discrete categories including airplanes, airports, bridges, harbors, ships, and vehicles.<br/>"
        "<b>Modality:</b> Optical aerial and satellite high-resolution RGB (0.5m – 2.0m spatial resolution).<br/>"
        "<b>Primary Endpoint:</b> <font color='#2B6CB0'><u>https://huggingface.co/datasets/pzhang1990/DIOR-RSVG</u></font><br/>"
        "<b>Secondary Hugging Face Mirror:</b> <font color='#2B6CB0'><u>https://huggingface.co/datasets/LittleCollections/DIOR-RSVG</u></font><br/>"
        "<b>License:</b> Academic Research Benchmark (Zhan et al., IEEE TGRS 2023).",
        body_style
    ))
    elements.append(Spacer(1, 4))

    # 3.4 RSICD
    elements.append(Paragraph("3.4 RSICD (Remote Sensing Image Captioning Dataset)", h2_style))
    elements.append(Paragraph(
        "<b>Description:</b> Extensive satellite description corpus containing 10,921 remote sensing scenes and 54,605 human-curated "
        "reference descriptions across 30 distinct land-use biomes.<br/>"
        "<b>Modality:</b> Optical RGB imagery (224 x 224 pixels).<br/>"
        "<b>Primary Endpoint:</b> <font color='#2B6CB0'><u>https://huggingface.co/datasets/arampacha/rsicd</u></font><br/>"
        "<b>GitHub Repository:</b> <font color='#2B6CB0'><u>https://github.com/201528014227051/RSICD_optimal</u></font><br/>"
        "<b>License:</b> Open Academic Research License (Xiao et al., IEEE TGRS 2017).",
        body_style
    ))
    elements.append(Spacer(1, 4))

    # 3.5 RSVQA
    elements.append(Paragraph("3.5 RSVQA (Remote Sensing Visual Question Answering)", h2_style))
    elements.append(Paragraph(
        "<b>Description:</b> Dedicated question-answering benchmark for Earth observation data, evaluating presence, counting, "
        "and area comparison queries grounded on Sentinel-2 optical imagery.<br/>"
        "<b>Modality:</b> Sentinel-2 Low-Resolution (LR) and Aerial High-Resolution (HR).<br/>"
        "<b>Zenodo Official Record:</b> <font color='#2B6CB0'><u>https://zenodo.org/records/6344334</u></font><br/>"
        "<b>Hugging Face Mirror (LR-2k):</b> <font color='#2B6CB0'><u>https://huggingface.co/datasets/dmarsili/RSVQA-LR-2k</u></font><br/>"
        "<b>License:</b> Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).",
        body_style
    ))
    elements.append(Spacer(1, 8))

    # Section 4: Single Link Recommendation for Google Forms
    elements.append(Paragraph("4. Quick Reference for Google Form Submission", h1_style))
    form_box = [
        [
            Paragraph(
                "<b>If the Google Form accepts file uploads:</b><br/>"
                "Upload this document directly: <code>SatQuery_AI_Dataset_Links_and_Documentation.pdf</code><br/><br/>"
                "<b>If the Google Form has a single text box for 'Dataset Link':</b><br/>"
                "Paste the primary multimodal benchmark repository URL:<br/>"
                "<b>https://huggingface.co/datasets/narendraaironi/bigearthnet-14k</b><br/><br/>"
                "<i>Or provide the curated Google Drive / GitHub repository link containing your project's benchmark suite.</i>",
                body_style
            )
        ]
    ]
    box_table = Table(form_box, colWidths=[504])
    box_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0FFF4")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#38A169")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    elements.append(box_table)

    doc.build(elements, canvasmaker=NumberedCanvas)
    print(f"Generated PDF: {PDF_PATH}")


def build_md_and_txt():
    content = """# SatQuery AI — Benchmark & Training Datasets Reference Document
**Project:** SatQuery AI (SIH26167 — ISRO Space Technology)  
**System:** Interactive Vision-Language Assistant for Multimodal Remote-Sensing Image Analysis  
**Date:** November 2026  
**Document Purpose:** Official Dataset Provenance, Repository URLs, Sensor Modalities, and Benchmark Specifications for Submission Portals.

---

## 1. Master Dataset Summary Table

| Capability / Task | Benchmark Dataset | Modality / Sensor | Split / Scale | Primary Dataset URL |
| :--- | :--- | :--- | :--- | :--- |
| **Land Cover Classification & Optical-SAR Fusion** | **BigEarthNet-14k (MM)** | Sentinel-2 Optical (12 bands) + Sentinel-1 SAR (VV/VH) | 10,428 patches (7,180 train / 3,248 test) | https://huggingface.co/datasets/narendraaironi/bigearthnet-14k |
| **Bitemporal Change Detection & Area Calculation** | **OSCD (Onera Change Detection)** | Sentinel-2 MSI Optical Pairs (10m GSD, B2/B3/B4/B8) | 24 Megapixel Scenes (14 train / 10 held-out) | https://huggingface.co/datasets/blanchon/OSCD_RGB |
| **Visual Grounding & Discrete Object Counting** | **DIOR-RSVG** | High-Res Optical Satellite (0.5m–2m GSD, 20 Classes) | 38,320 Referring Queries (17,402 scenes) | https://huggingface.co/datasets/pzhang1990/DIOR-RSVG |
| **Remote Sensing Scene Captioning** | **RSICD** | High-Res Aerial & Satellite Optical (30 Classes) | 10,921 Images / 54,605 Reference Captions | https://huggingface.co/datasets/arampacha/rsicd |
| **Remote Sensing Visual Question Answering (VQA)** | **RSVQA (LR & HR)** | Sentinel-2 Multispectral & Aerial Optical Imagery | 10,600 Q&A Pairs (1,200 val / 2,000 test) | https://zenodo.org/records/6344334 |
| **End-to-End System Benchmark** | **SatQuery E2E Benchmark** | Multimodal, Multi-Task Curated Validation/Test Suite | 100 Validation / 100 Test Scenarios | Local Repository (`artifacts/benchmarks/`) |

---

## 2. Detailed Dataset Specifications

### 2.1 BigEarthNet-14k (Multimodal SAR & Optical Land Cover)
- **Description:** Multi-sensor benchmark comprising paired Sentinel-2 (optical multispectral) and Sentinel-1 (dual-polarization VV+VH C-band SAR) image patches, mapped to the standard 16-class reBEN taxonomy.
- **Sensor Modality:** 12 Sentinel-2 MSI spectral bands + 2 Sentinel-1 SAR polarimetric backscatter channels.
- **Primary Endpoint:** https://huggingface.co/datasets/narendraaironi/bigearthnet-14k
- **Official Benchmark Portal:** https://bigearth.net/
- **License:** CDLA-Permissive-1.0 (Open Academic & Commercial Research).

### 2.2 OSCD — Onera Satellite Change Detection
- **Description:** Pixel-level registered bi-temporal Sentinel-2 optical imagery across 24 global cities specifically designed to evaluate surface change detection algorithms without synthetic artifacts.
- **Sensor Modality:** 10m Ground Sampling Distance (GSD) Optical bands (B2 Blue, B3 Green, B4 Red, B8 Near-Infrared).
- **Primary Endpoint:** https://huggingface.co/datasets/blanchon/OSCD_RGB
- **IEEE DataPort Archive:** https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection
- **License:** Open Access Academic Research (Daudt et al., IGARSS 2018).

### 2.3 DIOR-RSVG (High-Resolution Visual Grounding & Counting)
- **Description:** Benchmark for referring expression localization and object detection in optical satellite scenes, featuring 38,320 grounded queries across 20 discrete categories including airplanes, airports, bridges, harbors, ships, and vehicles.
- **Sensor Modality:** Optical aerial and satellite high-resolution RGB (0.5m – 2.0m spatial resolution).
- **Primary Endpoint:** https://huggingface.co/datasets/pzhang1990/DIOR-RSVG
- **Hugging Face Mirror:** https://huggingface.co/datasets/LittleCollections/DIOR-RSVG
- **License:** Academic Research Benchmark (Zhan et al., IEEE TGRS 2023).

### 2.4 RSICD (Remote Sensing Image Captioning Dataset)
- **Description:** Extensive satellite description corpus containing 10,921 remote sensing scenes and 54,605 human-curated reference descriptions across 30 distinct land-use biomes.
- **Sensor Modality:** Optical RGB imagery (224 x 224 pixels).
- **Primary Endpoint:** https://huggingface.co/datasets/arampacha/rsicd
- **GitHub Repository:** https://github.com/201528014227051/RSICD_optimal
- **License:** Open Academic Research License (Xiao et al., IEEE TGRS 2017).

### 2.5 RSVQA (Remote Sensing Visual Question Answering)
- **Description:** Dedicated question-answering benchmark for Earth observation data, evaluating presence, counting, and area comparison queries grounded on Sentinel-2 optical imagery.
- **Sensor Modality:** Sentinel-2 Low-Resolution (LR) and Aerial High-Resolution (HR).
- **Zenodo Official Record:** https://zenodo.org/records/6344334
- **Hugging Face Mirror (LR-2k):** https://huggingface.co/datasets/dmarsili/RSVQA-LR-2k
- **License:** Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).

---

## 3. Quick Reference for Google Form Submission

- **If the Google Form accepts file uploads (PDF/DOCX):**
  Upload the generated PDF file: `SatQuery_AI_Dataset_Links_and_Documentation.pdf`
- **If the Google Form requires a single text URL for "Dataset Link":**
  Paste the primary multimodal benchmark link:
  `https://huggingface.co/datasets/narendraaironi/bigearthnet-14k`
"""

    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Generated MD:  {MD_PATH}")

    with open(TXT_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Generated TXT: {TXT_PATH}")


if __name__ == "__main__":
    build_pdf()
    build_md_and_txt()
