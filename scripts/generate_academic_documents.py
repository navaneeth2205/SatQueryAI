import re
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

REPO_ROOT = Path(__file__).resolve().parents[1]
MD_PATH = REPO_ROOT / "SatQuery_AI_Final_Project_Report.md"
DOCX_PATH = REPO_ROOT / "SatQuery_AI_Final_Project_Report.docx"
PDF_PATH = REPO_ROOT / "SatQuery_AI_Final_Project_Report.pdf"

def generate_docx():
    print(f"Generating DOCX report: {DOCX_PATH}")
    doc = docx.Document()
    
    # Page setup - 1 inch margins
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Styles
    styles = doc.styles
    normal_style = styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(30, 30, 30)

    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_table = False
    table_lines = []

    for line in lines:
        stripped = line.strip()

        # Handle tables
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
            continue
        elif in_table:
            # End of table, process it
            if table_lines:
                rows_data = []
                for tl in table_lines:
                    # Skip separator line like | :--- | :--- |
                    if re.match(r'^\|[\s\:\-]+(?:\|[\s\:\-]+)*\|$', tl):
                        continue
                    cells = [c.strip() for c in tl.strip("|").split("|")]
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
                                cell.text = cell_text.replace("<br>", "\n").replace("**", "")
                                if r_idx == 0:
                                    # Header shading
                                    shading = parse_xml(r'<w:shd {} w:fill="0F172A"/>'.format(nsdecls('w')))
                                    cell._tc.get_or_add_tcPr().append(shading)
                                    for p in cell.paragraphs:
                                        for run in p.runs:
                                            run.font.bold = True
                                            run.font.color.rgb = RGBColor(255, 255, 255)
                    doc.add_paragraph() # Spacing
            in_table = False
            table_lines = []

        if not stripped:
            continue

        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(stripped[2:])
            run.font.size = Pt(20)
            run.font.bold = True
            run.font.color.rgb = RGBColor(15, 23, 42)
            p.paragraph_format.space_after = Pt(12)
        elif stripped.startswith("## "):
            p = doc.add_paragraph()
            run = p.add_run(stripped[3:])
            run.font.size = Pt(15)
            run.font.bold = True
            run.font.color.rgb = RGBColor(14, 116, 144)
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
        elif stripped.startswith("### "):
            p = doc.add_paragraph()
            run = p.add_run(stripped[4:])
            run.font.size = Pt(12.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(30, 41, 59)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
        elif stripped.startswith("- "):
            p = doc.add_paragraph(style='List Bullet')
            text = stripped[2:].replace("**", "")
            p.add_run(text)
        elif re.match(r'^\d+\.\s', stripped):
            p = doc.add_paragraph(style='List Number')
            text = re.sub(r'^\d+\.\s', '', stripped).replace("**", "")
            p.add_run(text)
        elif stripped.startswith("---"):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
        else:
            p = doc.add_paragraph()
            text = stripped.replace("**", "")
            p.add_run(text)
            p.paragraph_format.space_after = Pt(4)

    doc.save(str(DOCX_PATH))
    print(f"[SUCCESS] DOCX generated: {DOCX_PATH.stat().st_size} bytes")

def generate_pdf():
    print(f"Generating PDF report: {PDF_PATH}")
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
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0f172a'),
        alignment=1, # Center
        spaceAfter=12
    )
    h1_style = ParagraphStyle(
        'DocH1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#0e7490'),
        spaceBefore=14,
        spaceAfter=6
    )
    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#1e293b'),
        spaceBefore=10,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#334155'),
        spaceAfter=6
    )
    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3
    )

    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    story = []
    in_table = False
    table_lines = []

    for line in lines:
        stripped = line.strip()

        # Handle tables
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
                    cells = [c.strip().replace("<br>", "\n").replace("**", "") for c in tl.strip("|").split("|")]
                    p_cells = [Paragraph(c, body_style) for c in cells]
                    rows_data.append(p_cells)
                
                if rows_data:
                    t = Table(rows_data, repeatRows=1)
                    t.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f172a')),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                        ('TOPPADDING', (0, 0), (-1, -1), 4),
                        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                    ]))
                    story.append(Spacer(1, 6))
                    story.append(t)
                    story.append(Spacer(1, 8))
            in_table = False
            table_lines = []

        if not stripped:
            continue

        # Format markdown bold text for ReportLab XML: **bold** -> <b>bold</b>
        formatted_text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', stripped)
        formatted_text = formatted_text.replace("&", "&amp;").replace("&amp;lt;", "&lt;").replace("&amp;gt;", "&gt;")
        formatted_text = formatted_text.replace("<b>", "BOLD_START").replace("</b>", "BOLD_END")
        formatted_text = formatted_text.replace("<", "&lt;").replace(">", "&gt;")
        formatted_text = formatted_text.replace("BOLD_START", "<b>").replace("BOLD_END", "</b>")

        if stripped.startswith("# "):
            story.append(Paragraph(formatted_text[2:], title_style))
        elif stripped.startswith("## "):
            story.append(Paragraph(formatted_text[3:], h1_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(formatted_text[4:], h2_style))
        elif stripped.startswith("- "):
            story.append(Paragraph(f"&bull; {formatted_text[2:]}", bullet_style))
        elif re.match(r'^\d+\.\s', stripped):
            story.append(Paragraph(formatted_text, bullet_style))
        elif stripped.startswith("---"):
            story.append(Spacer(1, 6))
        else:
            story.append(Paragraph(formatted_text, body_style))

    doc.build(story)
    print(f"[SUCCESS] PDF generated: {PDF_PATH.stat().st_size} bytes")

def main():
    generate_docx()
    generate_pdf()
    print("Academic reports generation completed successfully!")

if __name__ == "__main__":
    main()
