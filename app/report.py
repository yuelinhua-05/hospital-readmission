"""
The downloadable report: one patient's result as a Word document (.docx).

Layout only. Every number and sentence is worked out in ui/result.py (the same values the result
panel shows) and passed in, so the report and the page can't disagree. The document is built in
memory and returned as bytes: patient details are never written to disk.
"""
import io
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RAISES = '#c0392b'    # same reason colours as the page
LOWERS = '#2471a3'
GREY = '#52606d'
SHADE = 'EEF3F9'      # the form panel's tint, for table headings


def rgb(hex_colour):
    return RGBColor.from_string(hex_colour.lstrip('#').upper())


def add_text(paragraph, markdown, size=None, colour=None):
    """Add text to a paragraph, turning the page's **bold** markdown into bold runs."""
    for i, part in enumerate(re.split(r'\*\*', markdown)):
        if not part:
            continue
        run = paragraph.add_run(part)
        run.bold = i % 2 == 1
        if size:
            run.font.size = Pt(size)
        if colour:
            run.font.color.rgb = rgb(colour)
    return paragraph


def shade(cell, fill=SHADE):
    """Background colour of a table cell."""
    props = cell._tc.get_or_add_tcPr()
    shading = OxmlElement('w:shd')
    shading.set(qn('w:val'), 'clear')
    shading.set(qn('w:color'), 'auto')
    shading.set(qn('w:fill'), fill)
    props.append(shading)


def table(doc, header, rows, widths, bold_rows=()):
    """A simple bordered table: shaded bold header, then one line per row.
    A row cell may be a string or (text, colour)."""
    t = doc.add_table(rows=1, cols=len(header))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    t.autofit = False   # keep the column widths below
    for cell, text in zip(t.rows[0].cells, header):
        shade(cell)
        add_text(cell.paragraphs[0], f'**{text}**', size=9.5)
    for r, row in enumerate(rows):
        cells = t.add_row().cells
        for cell, value in zip(cells, row):
            text, colour = value if isinstance(value, tuple) else (value, None)
            add_text(cell.paragraphs[0], f'**{text}**' if r in bold_rows else text, size=9.5, colour=colour)
    set_widths(t, widths)
    return t


def text_width_cm(doc):
    """Usable width of the page: page width minus the left and right margins (read from the document)."""
    section = doc.sections[0]
    return (section.page_width - section.left_margin - section.right_margin) / Cm(1)


def set_widths(t, widths):
    """Column widths for every viewer: Word reads the cell widths, LibreOffice / Google Docs /
    Pages / Quick Look read the table's column grid, so set both. Widths are scaled down if needed so
    the table never runs past the right margin, and the layout is fixed (Word doesn't widen it)."""
    usable = text_width_cm(t.part.document)
    if sum(widths) > usable:
        widths = [w * usable / sum(widths) for w in widths]
    for column, width in zip(t.columns, widths):
        column.width = Cm(width)
    for row in t.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
    props = t._tbl.tblPr
    for tag, attrs in (('w:tblW', {'w:type': 'dxa', 'w:w': str(round(Cm(sum(widths)).twips))}),
                       ('w:tblLayout', {'w:type': 'fixed'})):
        old = props.find(qn(tag))
        if old is not None:
            props.remove(old)
        el = OxmlElement(tag)
        for k, v in attrs.items():
            el.set(qn(k), v)
        props.append(el)


# ---------------------------------------------------------------------------
# Page breaks: sections are never cut off from each other. Headings and lead-in lines keep with
# what follows; short blocks keep together (move whole to the next page if they don't fit); table
# rows never split; long tables may break only between rows and repeat their header row.
# (keep_with_next only, no hard page breaks, so the layout adapts to the content.)
# ---------------------------------------------------------------------------
def keep_with_next(*paragraphs):
    for p in paragraphs:
        p.paragraph_format.keep_with_next = True
    return paragraphs[-1] if paragraphs else None


def row_property(row, tag):
    """Set an on/off row property (w:cantSplit, w:tblHeader) on a table row."""
    props = row._tr.get_or_add_trPr()
    if props.find(qn(tag)) is None:
        props.append(OxmlElement(tag))


def no_split_rows(t, keep_rows=None, header=False):
    """Rows never break across pages. keep_rows: indexes of rows that stay with the next row
    (all paragraphs in them keep_with_next). header: the first row repeats on every page."""
    for i, row in enumerate(t.rows):
        row_property(row, 'w:cantSplit')
        if keep_rows is not None and i in keep_rows:
            for cell in row.cells:
                keep_with_next(*cell.paragraphs)
    if header:
        row_property(t.rows[0], 'w:tblHeader')


def keep_table_together(t):
    """A short table moves to the next page as a whole if it doesn't fit."""
    no_split_rows(t, keep_rows=range(len(t.rows) - 1))


def heading(doc, text, level, new_page=False):
    """Section heading that stays with what follows. new_page: start the section on a fresh page
    (page_break_before, so Word adds no empty page if it already starts at the top)."""
    h = doc.add_heading(text, level=level)
    h.paragraph_format.page_break_before = new_page
    return keep_with_next(h)


def strength_bar(strength):
    """Relative strength 0-1 -> a bar of 1-10 blocks, so it prints like the page's bars."""
    return '█' * max(1, round(strength * 10))


def build_report(r):
    """r: dict made by report_content() in ui/result.py. Returns the .docx file as bytes."""
    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Cm(1.8)
    section.left_margin = section.right_margin = Cm(2)
    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(4)
    doc.styles['List Bullet'].paragraph_format.space_after = Pt(2)

    # Disclaimer on every printed page
    add_text(section.footer.paragraphs[0], '**Research prototype: not validated for clinical use.** '
             'Diabetic inpatients, 130 US hospitals, 1999–2008.', size=8.5, colour=GREY)

    # 1. Title and when (the disclaimer is in the footer of every page)
    doc.add_heading('30-day readmission risk report', level=0)
    if r.get('record'):   # a visit from patient records: record number, visit, admission date
        add_text(doc.add_paragraph(), f"**{r['record']}**", size=10.5)
    meta = [f"Predicted {r['predicted']}", f"report created {r['created']}"]
    add_text(doc.add_paragraph(), ' · '.join(meta), size=9.5, colour=GREY)

    # 2. Result: the % (only big number) with its band and what the band means
    heading(doc, 'Result', 1)
    p = doc.add_paragraph()
    add_text(p, f"**{r['percent']}**", size=28, colour=r['band_colour'])
    add_text(p, '  30-day readmission chance', size=12)
    p2 = doc.add_paragraph()
    add_text(p2, f"**{r['band']} risk.** ", size=12, colour=r['band_colour'])
    add_text(p2, r['meaning'])
    keep_with_next(p, p2)   # the whole Result block stays on one page
    add_text(doc.add_paragraph(), r['frequency'])

    # 2b. How much to trust it: what happened to each band's patients in testing.
    #     Straight after the result, so it's on page 1 when printed.
    heading(doc, 'How much to trust this', 1)
    if r['trust']:
        intro = add_text(doc.add_paragraph(), 'How often patients in each band were actually readmitted within '
                 '30 days, among patients the model never learned from:')
        mine = [i for i, row in enumerate(r['trust']) if row[0].startswith(r['band'])]
        keep_with_next(intro)
        t = table(doc, ['Band', 'Chance in this band', 'Patients in testing', 'Actually readmitted'],
                  r['trust'], widths=[3.5, 4, 3.5, 6], bold_rows=mine)
        keep_table_together(t)   # short: the whole section stays on one page
    else:
        add_text(doc.add_paragraph(), 'Test results for the bands are not available.')
    add_text(doc.add_paragraph(), 'The % is an estimate for patients with similar details, not a certainty.', size=9.5, colour=GREY)

    # 3. Why: top factors each way, then every factor that moved the estimate
    heading(doc, 'Why this result', 1)
    # Raising and lowering side by side, like the page: a borderless two-column table, full text width
    usable = text_width_cm(doc)
    t = doc.add_table(rows=1, cols=2)   # default table style: no borders, no shading
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    t.autofit = False
    for cell, (title, colour, rows) in zip(t.rows[0].cells, (('↑ Raising risk', RAISES, r['raising']),
                                                              ('↓ Lowering risk', LOWERS, r['lowering']))):
        add_text(cell.paragraphs[0], f'**{title}**', size=12, colour=colour)
        for label, value in rows or [('Nothing stands out', None)]:
            add_text(cell.add_paragraph(style='List Bullet'), f'**{label}:** {value}' if value else label)
    set_widths(t, (usable / 2, usable / 2))
    keep_table_together(t)
    for cell in t.rows[0].cells:   # the lists stay on the same page as the note under them
        keep_with_next(*cell.paragraphs)
    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(12)
    add_text(note, '**How to read this:** factors show what moved this estimate, '
             'not proven causes.', size=9.5, colour=GREY)

    if r['factors']:
        heading(doc, 'All factors', 2, new_page=True)   # user's choice: each long table on its own page
        intro = add_text(doc.add_paragraph(), 'Every factor that moved this estimate, strongest first. '
                 'Longer bar = bigger effect on this patient\'s estimate.', size=9.5, colour=GREY)
        keep_with_next(intro)
        rows = []
        for label, value, raises, strength in r['factors']:
            colour = RAISES if raises else LOWERS
            rows.append((label, value, ('↑ Raises risk' if raises else '↓ Lowers risk', colour),
                         (strength_bar(strength), colour)))
        t = table(doc, ['Factor', 'This patient', 'Effect', 'Strength'], rows, widths=[5.5, 5, 3, 3.5])
        # May be long: breaks between rows only, header repeated, header kept with the first row
        no_split_rows(t, keep_rows=[0], header=True)

    # 4. What was entered, grouped like the form
    heading(doc, 'Patient details entered', 1, new_page=True)
    t = doc.add_table(rows=0, cols=2)
    t.style = 'Table Grid'
    t.autofit = False
    together = []   # rows kept with the next row: each group stays whole, with its heading row
    for group, items in r['details']:
        cells = t.add_row().cells
        merged = cells[0].merge(cells[1])
        shade(merged)
        add_text(merged.paragraphs[0], f'**{group}**', size=9.5)
        start = len(t.rows) - 1
        for label, value in items:
            cells = t.add_row().cells
            add_text(cells[0].paragraphs[0], label, size=9.5)
            add_text(cells[1].paragraphs[0], value, size=9.5)
        together += range(start, len(t.rows) - 1)   # all but the group's last row
    t.autofit = False
    set_widths(t, (6, 11))
    # May be long: breaks only between groups, never inside a row or a group
    no_split_rows(t, keep_rows=set(together))

    buffer = io.BytesIO()   # in memory only: never written to disk
    doc.save(buffer)
    return buffer.getvalue()
