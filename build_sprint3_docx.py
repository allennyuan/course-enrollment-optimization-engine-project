"""Render the two Sprint 3 markdown deliverables into one Word document.

Reuses the log builder's markdown->docx converter, but first rewrites the LaTeX
math spans ($...$ and $$...$$) into Unicode, because python-docx cannot render
LaTeX and Word would otherwise show the raw source.

    python build_sprint3_docx.py
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

HERE = Path(__file__).parent
TARGET = HERE / "CEOE — Sprint 3 MILP Formulation & Logic.docx"
SOURCES = ("SPRINT3_METHODOLOGY.md", "SPRINT3_MATH_JUSTIFICATION.md")

# ---- minimal LaTeX -> Unicode -------------------------------------------
# Only characters with genuine Unicode subscripts are mapped; everything else
# (A, B, c, capital letters) keeps a legible x_c form via _subscript()'s fallback.
SUB_MAP = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆",
    "7": "₇", "8": "₈", "9": "₉", "i": "ᵢ", "j": "ⱼ", "k": "ₖ", "n": "ₙ",
    "+": "₊",
}
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _to_sub(body: str) -> str:
    return "".join(SUB_MAP.get(ch, ch) for ch in body)

MACROS = {
    r"\in": "∈", r"\notin": "∉", r"\le": "≤", r"\ge": "≥", r"\ne": "≠",
    r"\to": "→", r"\Longrightarrow": "⟹", r"\Rightarrow": "⇒", r"\iff": "⇔",
    r"\cdot": "·", r"\times": "×", r"\dots": "…", r"\ldots": "…",
    r"\sum": "Σ", r"\sigma": "σ", r"\alpha": "α",
    r"\forall": "∀", r"\exists": "∃", r"\subseteq": "⊆", r"\subset": "⊂",
    r"\cup": "∪", r"\cap": "∩", r"\emptyset": "∅",
    r"\lfloor": "⌊", r"\rfloor": "⌋", r"\lceil": "⌈", r"\rceil": "⌉",
    r"\approx": "≈", r"\pm": "±", r"\min": "min", r"\max": "max",
    r"\lvert": "|", r"\rvert": "|",
    r"\qquad": "     ", r"\quad": "   ", r"\;": " ", r"\,": " ", r"\:": " ",
    r"\{": "{", r"\}": "}", r"\left": "", r"\right": "",
}


def _subscript(match: re.Match) -> str:
    body = match.group(1)
    # Use real Unicode subscripts only when every character has one; otherwise
    # keep an underscore form, which is unambiguous for multi-letter subscripts
    # such as x_{ic}.
    if all(ch in SUB_MAP for ch in body):
        return _to_sub(body)
    return f"_{body}"


def latex_to_unicode(fragment: str) -> str:
    text = fragment
    # \text{...} / \textbf{...} / \mathbf{...} / \mathrm{...} -> inner text
    text = re.sub(r"\\(?:text|textbf|textit|mathbf|mathrm|operatorname)\{([^}]*)\}", r"\1", text)
    # \frac{a}{b} -> (a) / (b). Must run before the macro table, which has no
    # sensible single-character substitute for a fraction bar.
    text = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1) / (\2)", text)
    # \, spacing inside subscripts would survive as stray commas; handled by MACROS.
    # subscripts x_{...} and x_c
    text = re.sub(r"_\{([^}]+)\}", _subscript, text)
    text = re.sub(r"_([0-9ijkn])", lambda m: _to_sub(m.group(1)), text)
    # superscripts ^{...} and ^2
    text = re.sub(r"\^\{([^}]+)\}", lambda m: m.group(1).translate(SUPERSCRIPT), text)
    text = re.sub(r"\^([0-9])", lambda m: m.group(1).translate(SUPERSCRIPT), text)
    # macros (longest first so \Longrightarrow beats \to-like prefixes)
    for macro in sorted(MACROS, key=len, reverse=True):
        text = text.replace(macro, MACROS[macro])
    return re.sub(r"[ \t]+", " ", text).strip()


def demath(markdown: str) -> str:
    """Replace $$display$$ and $inline$ math with Unicode equivalents."""
    lines = markdown.splitlines()
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            # Display equation: own centered-ish line, set off with spacing.
            out.append("> " + latex_to_unicode(stripped[2:-2]))
            continue
        # Inline $...$
        line = re.sub(r"\$([^$]+)\$", lambda m: latex_to_unicode(m.group(1)), line)
        out.append(line)
    return "\n".join(out)


def load_builder():
    source = (HERE / "build_log_docx.py").read_text()
    source = source.replace('if __name__ == "__main__":\n    main()', "")
    spec = importlib.util.spec_from_file_location("blog", HERE / "build_log_docx.py")
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, "build_log_docx.py", "exec"), module.__dict__)
    return module


def add_blockquote(builder, document, text: str) -> None:
    """Render a display equation as an indented, emphasized line."""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x73)


def main() -> None:
    builder = load_builder()

    # Teach the converter to treat "> " lines as centered equations.
    original_convert = builder.convert

    def convert_with_equations(markdown, document):
        blocks = markdown.split("\n")
        buffer = []

        def flush():
            if buffer:
                original_convert("\n".join(buffer), document)
                buffer.clear()

        for line in blocks:
            if line.startswith("> "):
                flush()
                add_blockquote(builder, document, line[2:])
            else:
                buffer.append(line)
        flush()

    document = Document()
    builder.configure(document)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("CEOE — Sprint 3 Deliverable")
    run.font.size = Pt(20)
    run.bold = True
    run.font.color.rgb = builder.ACCENT
    for text in (
        "MILP Formulation & Logic — Methodology & Mathematical Justification",
        "Sharon · Operations Research Lead · Sections IV–V · Summer 2026",
    ):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub = paragraph.add_run(text)
        sub.font.size = Pt(10.5)
        sub.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        paragraph.paragraph_format.space_after = Pt(2)
    builder.add_bottom_border(document.paragraphs[-1])

    for name in SOURCES:
        markdown = demath((HERE / name).read_text(encoding="utf-8"))
        convert_with_equations(markdown, document)

    document.save(TARGET)
    print(f"wrote {TARGET.name}")
    print(f"  paragraphs {len(document.paragraphs)}  tables {len(document.tables)}  "
          f"headings {sum(p.style.name.startswith('Heading') for p in document.paragraphs)}")


if __name__ == "__main__":
    main()
