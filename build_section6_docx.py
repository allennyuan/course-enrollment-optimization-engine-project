"""Render FORMULATION_BLOCK.md into a Word document matching the log style.

Reuses the Sprint 3 LaTeX->Unicode pipeline and the log's markdown->docx
converter, so the equation block comes out as readable Unicode math.

    python build_formulation_docx.py
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

import build_sprint3_docx as s3

HERE = Path(__file__).parent
SOURCE = HERE / "SECTION_VI_CODE.md"
TARGET = HERE / "CEOE — Section VI Python Backend (PuLP).docx"


def main() -> None:
    builder = s3.load_builder()

    # Same "> line = centered equation" handling as the Sprint 3 build.
    original_convert = builder.convert

    def convert_with_equations(markdown, document):
        buffer = []

        def flush():
            if buffer:
                original_convert("\n".join(buffer), document)
                buffer.clear()

        for line in markdown.split("\n"):
            if line.startswith("> "):
                flush()
                s3.add_blockquote(builder, document, line[2:])
            else:
                buffer.append(line)
        flush()

    document = Document()
    builder.configure(document)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Python Backend Core Implementation")
    run.font.size = Pt(19)
    run.bold = True
    run.font.color.rgb = builder.ACCENT
    for text in (
        "IEOR Course Enrollment Optimization Engine (CEOE) · Section VI · via PuLP",
        "Sharon · Operations Research Lead · Summer 2026",
    ):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub = paragraph.add_run(text)
        sub.font.size = Pt(10.5)
        sub.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        paragraph.paragraph_format.space_after = Pt(2)
    builder.add_bottom_border(document.paragraphs[-1])

    markdown = s3.demath(SOURCE.read_text(encoding="utf-8"))
    convert_with_equations(markdown, document)

    document.save(TARGET)
    print(f"wrote {TARGET.name}")
    print(f"  paragraphs {len(document.paragraphs)}  tables {len(document.tables)}  "
          f"headings {sum(p.style.name.startswith('Heading') for p in document.paragraphs)}")


if __name__ == "__main__":
    main()
