import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

doc = Document()

# Set standard 1-inch margins
for section in doc.sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

# Configure default Normal style
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)
font.color.rgb = RGBColor(0x22, 0x22, 0x22)
style.paragraph_format.line_spacing = 1.15
style.paragraph_format.space_after = Pt(4)

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="0B2545"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="0B2545"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

# Read markdown content
with open('reports/End_Semester_AI_Project_Report.md', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Header block
hdr_p = doc.add_paragraph()
hdr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
hdr_p.paragraph_format.space_after = Pt(2)
r1 = hdr_p.add_run('BML MUNJAL UNIVERSITY (BMU)\n')
r1.bold = True
r1.font.size = Pt(15)
r1.font.color.rgb = RGBColor(0x0B, 0x25, 0x45)

r2 = hdr_p.add_run('School of Engineering and Technology | Department of Computer Science & Engineering\n')
r2.font.size = Pt(10.5)
r2.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

r3 = hdr_p.add_run('Artificial Intelligence (AI) — End-Semester Project Report\n')
r3.bold = True
r3.font.size = Pt(12)
r3.font.color.rgb = RGBColor(0x13, 0x3C, 0x55)

p_rule = doc.add_paragraph()
p_rule.paragraph_format.space_after = Pt(14)
p_rule_border = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="1" w:color="0B2545"/></w:pBdr>')
p_rule._p.get_or_add_pPr().append(p_rule_border)

in_table = False
table_lines = []
in_code = False
code_lines = []

def parse_inline_formatting(paragraph, text, bold_default=False, italic_default=False, color_rgb=None):
    tokens = re.split(r'(\*\*.*?\*\*|\*.*?\*|`.*?`)', text)
    for token in tokens:
        if not token:
            continue
        if token.startswith('**') and token.endswith('**'):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith('*') and token.endswith('*'):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        elif token.startswith('`') and token.endswith('`'):
            run = paragraph.add_run(token[1:-1])
            run.font.name = 'Courier New'
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0x8B, 0x00, 0x00)
        else:
            run = paragraph.add_run(token)
            run.bold = bold_default
            run.italic = italic_default
        if color_rgb:
            run.font.color.rgb = color_rgb

def render_table(t_lines):
    rows = []
    for l in t_lines:
        l = l.strip()
        if not l or re.match(r'^[\|\s\-\:]+$', l):
            continue
        cols = [c.strip() for c in l.strip('|').split('|')]
        rows.append(cols)
    if not rows:
        return
    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    for i, row in enumerate(rows):
        is_header = (i == 0)
        for j in range(num_cols):
            cell = table.cell(i, j)
            val = row[j] if j < len(row) else ''
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.05
            if is_header:
                set_cell_background(cell, 'EEF2F7')
                parse_inline_formatting(p, val, bold_default=True, color_rgb=RGBColor(0x0B, 0x25, 0x45))
            else:
                if i % 2 == 0:
                    set_cell_background(cell, 'F9FBFD')
                parse_inline_formatting(p, val)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

for line in lines:
    raw_line = line.rstrip('\r\n')
    stripped = raw_line.strip()

    # Skip top duplicate titles already in header block
    if stripped.startswith('# End-Semester Project Report') or stripped.startswith('## Course: Artificial Intelligence') or stripped.startswith('### School of Engineering'):
        continue

    # Code block handling
    if stripped.startswith('```'):
        if in_code:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.2)
            p.paragraph_format.space_after = Pt(6)
            run = p.add_run('\n'.join(code_lines))
            run.font.name = 'Courier New'
            run.font.size = Pt(8.5)
            run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
            p_border = parse_xml(f'<w:pBdr {nsdecls("w")}><w:left w:val="single" w:sz="12" w:space="4" w:color="1B365D"/></w:pBdr>')
            p._p.get_or_add_pPr().append(p_border)
            code_lines = []
            in_code = False
        else:
            in_code = True
            code_lines = []
        continue
    if in_code:
        code_lines.append(raw_line)
        continue

    # Table handling
    if '|' in stripped and stripped.startswith('|'):
        in_table = True
        table_lines.append(stripped)
        continue
    else:
        if in_table:
            render_table(table_lines)
            in_table = False
            table_lines = []

    if not stripped:
        continue

    # Headings
    if stripped.startswith('# '):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(stripped[2:])
        r.bold = True
        r.font.size = Pt(15)
        r.font.color.rgb = RGBColor(0x0B, 0x25, 0x45)
    elif stripped.startswith('## '):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(stripped[3:])
        r.bold = True
        r.font.size = Pt(13)
        r.font.color.rgb = RGBColor(0x13, 0x3C, 0x55)
    elif stripped.startswith('### '):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(stripped[4:])
        r.bold = True
        r.font.size = Pt(11.5)
        r.font.color.rgb = RGBColor(0x13, 0x40, 0x74)
    elif stripped.startswith('#### '):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(stripped[5:])
        r.bold = True
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    elif stripped.startswith('* ') or stripped.startswith('- '):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(2)
        parse_inline_formatting(p, stripped[2:])
    elif re.match(r'^\d+\.\s', stripped):
        match = re.match(r'^\d+\.\s', stripped)
        p = doc.add_paragraph(style='List Number')
        p.paragraph_format.space_after = Pt(2)
        parse_inline_formatting(p, stripped[match.end():])
    elif stripped == '---':
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        p_bdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="CCCCCC"/></w:pBdr>')
        p._p.get_or_add_pPr().append(p_bdr)
    else:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        parse_inline_formatting(p, stripped)

if in_table:
    render_table(table_lines)

output_docx = 'reports/End_Semester_AI_Project_Report.docx'
doc.save(output_docx)
print(f'Successfully created Word Document: {output_docx}')
