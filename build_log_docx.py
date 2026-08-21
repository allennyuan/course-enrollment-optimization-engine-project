"""Render LOG_SECTIONS_V_VI.md into a Word document for the weekly log.

The output is styled to match the existing Enrollment Management Weekly Log and
imports cleanly into Google Docs (File > Import). US Letter, Calibri body,
real Word heading styles so the document outline works.

    python build_log_docx.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SOURCE = Path(__file__).parent / "LOG_SECTIONS_V_VI.md"
TARGET = Path(__file__).parent / "Enrollment Log — Sections V & VI.docx"

BODY_FONT = "Calibri"
CODE_FONT = "Consolas"
ACCENT = RGBColor(0x1F, 0x3B, 0x73)
CODE_BG = "F4F5F7"
RULE_GREY = "BFBFBF"


# Children of <w:pPr> that must follow <w:shd>, per the CT_PPr schema. Word
# silently drops a shading element that appears after these, which is exactly
# what happens if you append it — paragraph_format has already added w:spacing
# and w:ind by then.
PPR_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
    "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
    "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
    "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
    "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr",
    "w:sectPr", "w:pPrChange",
)


def make_shading(fill: str):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    return shading


def shade_paragraph(paragraph, fill: str) -> None:
    """Background fill for a paragraph, inserted at its schema-valid position."""
    properties = paragraph._p.get_or_add_pPr()
    properties.insert_element_before(make_shading(fill), *PPR_AFTER_SHD)


def shade_cell(cell, fill: str) -> None:
    """Background fill for a table cell. In CT_TcPr, w:shd follows w:tcW."""
    properties = cell._tc.get_or_add_tcPr()
    properties.insert_element_before(
        make_shading(fill),
        "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign",
        "w:hideMark", "w:headers", "w:cellIns", "w:cellDel", "w:cellMerge",
    )


def add_bottom_border(paragraph) -> None:
    """Horizontal rule via a paragraph border — never a one-row table."""
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), RULE_GREY)
    borders.append(bottom)
    paragraph._p.get_or_add_pPr().append(borders)


def configure(document: Document) -> None:
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    for margin in ("top_margin", "bottom_margin"):
        setattr(section, margin, Inches(0.9))
    section.left_margin = section.right_margin = Inches(1.0)

    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.15

    for level, size in ((1, 18), (2, 13.5), (3, 12)):
        style = document.styles[f"Heading {level}"]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(16 if level == 1 else 12)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True


# Bold must precede italic so "**x**" is not mis-split as "*" + "*x*".
INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`)")


def write_inline(paragraph, text: str) -> None:
    """Render **bold**, *italic*, and `code` spans inside a paragraph."""
    for chunk in INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**"):
            paragraph.add_run(chunk[2:-2]).bold = True
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            paragraph.add_run(chunk[1:-1]).italic = True
        elif chunk.startswith("`") and chunk.endswith("`"):
            run = paragraph.add_run(chunk[1:-1])
            run.font.name = CODE_FONT
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xA0, 0x30, 0x30)
        else:
            paragraph.add_run(chunk)


def add_code_block(document: Document, lines: list[str]) -> None:
    """One shaded paragraph per line — Word has no multi-line run."""
    for index, line in enumerate(lines):
        paragraph = document.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.space_before = Pt(6 if index == 0 else 0)
        fmt.space_after = Pt(6 if index == len(lines) - 1 else 0)
        fmt.left_indent = Inches(0.22)
        fmt.line_spacing = 1.0
        run = paragraph.add_run(line if line.strip() else " ")
        run.font.name = CODE_FONT
        run.font.size = Pt(8.5)
        shade_paragraph(paragraph, CODE_BG)


def add_table(document: Document, rows: list[list[str]]) -> None:
    header, *body = rows
    table = document.add_table(rows=len(rows), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    usable = Inches(6.5)
    first = int(usable * 0.34) if len(header) > 2 else int(usable * 0.5)
    rest = int((usable - first) / (len(header) - 1)) if len(header) > 1 else int(usable)
    widths = [first] + [rest] * (len(header) - 1)
    table.columnWidths = widths

    for row_index, cells in enumerate(rows):
        for column_index, text in enumerate(cells):
            cell = table.cell(row_index, column_index)
            cell.width = widths[column_index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.space_after = Pt(3)
            if column_index and row_index:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            write_inline(paragraph, text)
            for run in paragraph.runs:
                run.font.size = Pt(10)
                if row_index == 0:
                    run.bold = True
            if row_index == 0:
                shade_cell(cell, "E8EDF5")


def strip_bullet_marker(line: str) -> str | None:
    """Remove a leading list marker, or return None if the line isn't a bullet.

    The log's house style writes bullets as a literal "●", sometimes inside the
    bold span ("**● Term:** body"). Word's List Bullet style supplies its own
    glyph, so leaving the character in renders two bullets. Stripping it has to
    keep the "**" pairing intact or the bold span leaks into the rest of the
    paragraph.
    """
    if line.startswith("- "):
        return line[2:].strip()
    if line.startswith("● "):
        return line[2:].strip()
    if line.startswith("**●** "):          # "**●** body"  -> "body"
        return line[6:].strip()
    if line.startswith("**● "):            # "**● Term:** body" -> "**Term:** body"
        return "**" + line[4:].strip()
    return None


def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def convert(markdown: str, document: Document) -> None:
    lines = markdown.splitlines()
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            block, index = [], index + 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            add_code_block(document, block)
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and set(
            lines[index + 1].strip().replace("|", "").replace(" ", "")
        ) <= {"-", ":"}:
            rows = [split_table_row(stripped)]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_table_row(lines[index]))
                index += 1
            add_table(document, rows)
            document.add_paragraph().paragraph_format.space_after = Pt(4)
            continue

        if stripped == "---":
            add_bottom_border(document.add_paragraph())
            index += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            # add_heading takes plain text, so strip emphasis/code markers that
            # would otherwise render literally in a heading.
            heading_text = re.sub(r"\*\*|\*|`", "", stripped[level:].strip())
            document.add_heading(heading_text, level=min(level, 3))
            index += 1
            continue

        bullet_text = strip_bullet_marker(stripped)
        if bullet_text is not None:
            paragraph = document.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.space_after = Pt(4)
            write_inline(paragraph, bullet_text)
            index += 1
            continue

        if not stripped:
            index += 1
            continue

        write_inline(document.add_paragraph(), stripped)
        index += 1


def main() -> None:
    document = Document()
    configure(document)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Enrollment Management Weekly Log")
    run.font.size = Pt(20)
    run.font.bold = True
    run.font.color.rgb = ACCENT

    for text in (
        "Project Title: IEOR Course Enrollment Optimization Engine (CEOE)",
        "Sections V & VI · Operations Research Lead · Execution Period: Summer 2026",
    ):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub = paragraph.add_run(text)
        sub.font.size = Pt(10.5)
        sub.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        paragraph.paragraph_format.space_after = Pt(2)

    add_bottom_border(document.paragraphs[-1])

    convert(SOURCE.read_text(encoding="utf-8"), document)
    document.save(TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()
