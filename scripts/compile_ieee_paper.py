"""
Script: compile_ieee_paper.py
Author: SatQuery AI Research Team
Purpose: Compiles ieee_paper/IEEE_Paper_SatQuery_AI.md into publication-grade
         IEEE_Paper_SatQuery_AI.docx and IEEE_Paper_SatQuery_AI.pdf using docx and reportlab.
"""

import re
import sys
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, Preformatted
)
from reportlab.pdfgen import canvas

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "ieee_paper"
MD_PATH = PAPER_DIR / "IEEE_Paper_SatQuery_AI.md"
DOCX_PATH = PAPER_DIR / "IEEE_Paper_SatQuery_AI.docx"
PDF_PATH = PAPER_DIR / "IEEE_Paper_SatQuery_AI.pdf"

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
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor('#64748b'))
        # Running header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 755, "IEEE TRANSACTIONS ON GEOSCIENCE AND REMOTE SENSING — SATQUERY AI")
            self.drawRightString(612 - 54, 755, "RESEARCH ARTICLE")
            self.setStrokeColor(colors.HexColor('#cbd5e1'))
            self.setLineWidth(0.5)
            self.line(54, 747, 612 - 54, 747)
        # Running footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(612 - 54, 36, page_text)
        self.drawString(54, 36, "SatQuery AI: Input-Constrained Routing and Deterministic Physical Sensor Gating")
        self.setStrokeColor(colors.HexColor('#cbd5e1'))
        self.setLineWidth(0.5)
        self.line(54, 46, 612 - 54, 46)
        self.restoreState()

def clean_inline_formatting(text):
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = text.replace('`', '')
    return text

def generate_docx():
    print(f"Generating DOCX: {DOCX_PATH}")
    doc = docx.Document()
    
    # 0.75-inch margins for compact academic layout
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    styles = doc.styles
    normal_style = styles['Normal']
    normal_style.font.name = 'Times New Roman'
    normal_style.font.size = Pt(10)
    normal_style.font.color.rgb = RGBColor(30, 30, 30)

    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_table = False
    in_code = False
    table_lines = []
    code_lines = []

    for line in lines:
        stripped = line.strip()

        # Handle Code Blocks
        if stripped.startswith("```"):
            if in_code:
                # Flush code
                code_text = "\n".join(code_lines)
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.2)
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                run = p.add_run(code_text)
                run.font.name = 'Consolas'
                run.font.size = Pt(8.5)
                run.font.color.rgb = RGBColor(15, 23, 42)
                code_lines = []
                in_code = False
            else:
                in_code = True
                code_lines = []
            continue

        if in_code:
            code_lines.append(line.rstrip("\r\n"))
            continue

        # Handle Tables
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
            continue
        elif in_table:
            if table_lines:
                rows_data = []
                for tl in table_lines:
                    if re.match(r'^\|[\s\:\-]+(?:\|[\s\:\-]+)*\|$', tl):
                        continue
                    cells = [clean_inline_formatting(c.strip()).replace("<br>", "\n") for c in tl.strip("|").split("|")]
                    rows_data.append(cells)
                
                if rows_data:
                    num_cols = max(len(r) for r in rows_data)
                    tbl = doc.add_table(rows=len(rows_data), cols=num_cols)
                    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                    tbl.style = 'Table Grid'
                    for r_idx, row in enumerate(rows_data):
                        for c_idx, cell_text in enumerate(row):
                            if c_idx < num_cols:
                                cell = tbl.cell(r_idx, c_idx)
                                cell.text = cell_text
                                for p in cell.paragraphs:
                                    p.paragraph_format.space_after = Pt(2)
                                    p.paragraph_format.space_before = Pt(2)
                                    for r in p.runs:
                                        r.font.name = 'Times New Roman'
                                        r.font.size = Pt(8.5)
                                if r_idx == 0:
                                    shading = parse_xml(r'<w:shd {} w:fill="1E293B"/>'.format(nsdecls('w')))
                                    cell._tc.get_or_add_tcPr().append(shading)
                                    for p in cell.paragraphs:
                                        for run in p.runs:
                                            run.font.bold = True
                                            run.font.color.rgb = RGBColor(255, 255, 255)
                    doc.add_paragraph()
            in_table = False
            table_lines = []

        if not stripped:
            continue

        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(stripped[2:])
            run.font.name = 'Times New Roman'
            run.font.size = Pt(18)
            run.font.bold = True
            run.font.color.rgb = RGBColor(15, 23, 42)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.space_before = Pt(12)
        elif stripped.startswith("## "):
            p = doc.add_paragraph()
            run = p.add_run(stripped[3:])
            run.font.name = 'Times New Roman'
            run.font.size = Pt(13)
            run.font.bold = True
            run.font.color.rgb = RGBColor(14, 116, 144)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
        elif stripped.startswith("### "):
            p = doc.add_paragraph()
            run = p.add_run(stripped[4:])
            run.font.name = 'Times New Roman'
            run.font.size = Pt(11)
            run.font.bold = True
            run.font.color.rgb = RGBColor(30, 41, 59)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
        elif stripped.startswith("- "):
            p = doc.add_paragraph(style='List Bullet')
            text = clean_inline_formatting(stripped[2:])
            run = p.add_run(text)
            run.font.name = 'Times New Roman'
            run.font.size = Pt(9.5)
            p.paragraph_format.space_after = Pt(2)
        elif re.match(r'^\d+\.\s', stripped):
            p = doc.add_paragraph(style='List Number')
            text = clean_inline_formatting(re.sub(r'^\d+\.\s', '', stripped))
            run = p.add_run(text)
            run.font.name = 'Times New Roman'
            run.font.size = Pt(9.5)
            p.paragraph_format.space_after = Pt(2)
        elif stripped.startswith("---"):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4)
        else:
            p = doc.add_paragraph()
            text = clean_inline_formatting(stripped)
            run = p.add_run(text)
            run.font.name = 'Times New Roman'
            run.font.size = Pt(10)
            p.paragraph_format.space_after = Pt(4)

    doc.save(str(DOCX_PATH))
    print(f"[SUCCESS] DOCX generated: {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes)")

def generate_pdf():
    print(f"Generating PDF: {PDF_PATH}")
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=colors.HexColor('#0f172a'),
        alignment=1,
        spaceAfter=10
    )
    h1_style = ParagraphStyle(
        'DocH1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=colors.HexColor('#0e7490'),
        spaceBefore=12,
        spaceAfter=5
    )
    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor('#1e293b'),
        spaceBefore=8,
        spaceAfter=3
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=9.5,
        leading=12.5,
        textColor=colors.HexColor('#1e293b'),
        spaceAfter=5
    )
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=body_style,
        fontName='Times-Italic',
        fontSize=8.5,
        leading=11.5,
        alignment=1,
        textColor=colors.HexColor('#475569'),
        spaceAfter=8
    )
    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3
    )
    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor('#1e293b')
    )
    table_hdr_style = ParagraphStyle(
        'TableHdr',
        parent=table_cell_style,
        fontName='Helvetica-Bold',
        textColor=colors.whitesmoke
    )
    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor('#0f172a')
    )

    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    story = []
    in_table = False
    in_code = False
    table_lines = []
    code_lines = []

    for line in lines:
        stripped = line.strip()

        # Handle Code Blocks
        if stripped.startswith("```"):
            if in_code:
                code_text = "\n".join(code_lines)
                story.append(Spacer(1, 4))
                story.append(Preformatted(code_text, code_style))
                story.append(Spacer(1, 4))
                code_lines = []
                in_code = False
            else:
                in_code = True
                code_lines = []
            continue

        if in_code:
            code_lines.append(line.rstrip("\r\n"))
            continue

        # Handle Tables
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
            continue
        elif in_table:
            if table_lines:
                rows_data = []
                for r_idx, tl in enumerate(table_lines):
                    if re.match(r'^\|[\s\:\-]+(?:\|[\s\:\-]+)*\|$', tl):
                        continue
                    cells = [clean_inline_formatting(c.strip()).replace("<br>", "\n") for c in tl.strip("|").split("|")]
                    p_cells = []
                    for c in cells:
                        st = table_hdr_style if len(rows_data) == 0 else table_cell_style
                        p_cells.append(Paragraph(c.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'), st))
                    rows_data.append(p_cells)
                
                if rows_data:
                    num_cols = max(len(r) for r in rows_data)
                    avail_width = 504  # 612 - 108
                    col_w = avail_width / num_cols
                    t = Table(rows_data, colWidths=[col_w]*num_cols, repeatRows=1)
                    t.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#94a3b8')),
                        ('TOPPADDING', (0, 0), (-1, -1), 3),
                        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                        ('LEFTPADDING', (0, 0), (-1, -1), 4),
                        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8fafc')])
                    ]))
                    story.append(Spacer(1, 4))
                    story.append(t)
                    story.append(Spacer(1, 6))
            in_table = False
            table_lines = []

        if not stripped:
            continue

        # Header detection
        if stripped.startswith("# "):
            story.append(Paragraph(stripped[2:], title_style))
        elif stripped.startswith("**Authors:**"):
            clean_meta = clean_inline_formatting(stripped).replace('&', '&amp;')
            story.append(Paragraph(clean_meta, meta_style))
        elif stripped.startswith("## "):
            story.append(Paragraph(stripped[3:], h1_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(stripped[4:], h2_style))
        elif stripped.startswith("- "):
            clean_item = clean_inline_formatting(stripped[2:]).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            story.append(Paragraph(f"&bull; {clean_item}", bullet_style))
        elif re.match(r'^\d+\.\s', stripped):
            clean_num = clean_inline_formatting(stripped).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            story.append(Paragraph(clean_num, bullet_style))
        elif stripped.startswith("---"):
            story.append(Spacer(1, 6))
        else:
            clean_para = clean_inline_formatting(stripped).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            story.append(Paragraph(clean_para, body_style))

    tectonic_bin = REPO_ROOT / "scripts" / "tools" / "tectonic.exe"
    tex_path = PAPER_DIR / "IEEE_Paper_SatQuery_AI.tex"
    if tectonic_bin.exists() and tex_path.exists():
        import subprocess
        print(f"Compiling authentic XeTeX IEEEtran PDF via Tectonic: {tex_path}")
        res = subprocess.run([str(tectonic_bin), str(tex_path)], cwd=str(REPO_ROOT), capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[SUCCESS] Native IEEEtran PDF generated: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")
            return
        else:
            print(f"[WARNING] Tectonic compilation failed, falling back to ReportLab. Error: {res.stderr}")

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[SUCCESS] PDF generated via ReportLab: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")

if __name__ == "__main__":
    generate_docx()
    generate_pdf()
