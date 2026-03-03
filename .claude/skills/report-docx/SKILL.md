---
name: report-docx
description: Generate professional .docx reports with embedded figures and formatted text for Google Docs import. Use this skill when asked to create reports, write report sections, or generate Word documents.
---

# Report DOCX Skill

Generate professional Word documents (.docx) with embedded charts, formatted sections, and figure captions. Optimized for Google Docs import (File > Open > Upload).

## Prerequisites

Requires `python-docx`:
```bash
pip install python-docx
```

## Workflow

1. Write the docx generation script to `/private/tmp/claude-501/generate_docx.py`
2. Reference images from `reports/` directory (generate with chart-maker skill first)
3. Run the script to produce the `.docx` in `reports/`
4. To add a section: edit the existing script, don't rewrite from scratch

## Script Structure

```python
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

# -- Styles --
style = doc.styles['Normal']
style.font.name = 'Arial'
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(8)
style.paragraph_format.line_spacing = 1.4

# -- Title --
title = doc.add_heading('Report Title', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.LEFT

# -- Metadata --
meta = doc.add_paragraph()
meta.paragraph_format.space_after = Pt(4)
run = meta.add_run('Date: ...  |  Key: Value  |  ...')
run.font.size = Pt(9)
run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

# -- Divider --
doc.add_paragraph('\u2500' * 80).runs[0].font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)

# -- Sections, figures, captions follow --
```

## Adding Sections

### Heading
```python
doc.add_heading('N. Section Title', level=2)
```

### Body Paragraphs
```python
doc.add_paragraph('Paragraph text here...')
```

### Bullet Points (bold lead + explanation)
```python
b = doc.add_paragraph(style='List Bullet')
run = b.add_run('Bold lead sentence. ')
run.bold = True
b.add_run('Explanation text that follows the bold lead.')
```

### Embedded Figure
```python
img_path = '/absolute/path/to/reports/chart.png'
doc.add_picture(img_path, width=Inches(6.0))
last_paragraph = doc.paragraphs[-1]
last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
```

### Figure Caption (with bold panel labels)
```python
caption = doc.add_paragraph()
caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
caption.paragraph_format.space_before = Pt(4)

run = caption.add_run('Figure N. ')
run.bold = True
run.font.size = Pt(10)

run = caption.add_run('General description. ')
run.font.size = Pt(10)

run = caption.add_run('Top: ')
run.bold = True
run.font.size = Pt(10)

run = caption.add_run('Description of top panel. ')
run.font.size = Pt(10)

# Repeat for Middle:, Bottom:, Top left:, etc.
```

## Writing Style Guidelines

- Frame findings in terms of **percentage of requests routed**, not abstract threshold numbers
  - Good: "strong model traffic drops from 100% to 17%"
  - Avoid: "threshold goes from 0.0 to 0.6"
- Use "open source model" instead of "weak model"
- Use "strong model" for the premium/commercial model
- Lead paragraphs with the key finding, then provide supporting data
- Use Unicode characters for professional typography:
  - `\u2014` for em dash (—)
  - `\u2013` for en dash (–)
  - `\u2192` for arrow (→)
  - `\u00d7` for multiplication (×)
  - `\u2265` for greater-equal (≥)
  - `\u2264` for less-equal (≤)
  - `\u00b7` for middle dot (·)
  - `\u2212` for minus sign (−)
  - `\u2019` for right single quote (')

## Saving
```python
out = '/path/to/reports/report_name.docx'
doc.save(out)
print(f'Saved to {out}')
```

## Why DOCX?
- Markdown doesn't transfer formatting to Google Docs
- HTML also loses formatting when pasted
- DOCX imports directly via Google Docs File > Open > Upload with all formatting preserved
