"""Verify slide geometry, source hashes and both document containers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pymupdf
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw
from pptx import Presentation

from slide_engine import table_cells

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main() -> None:
    spec = json.loads((HERE/"slides.json").read_text())
    sources = json.loads((HERE/"source_manifest.json").read_text())
    for path, digest in sources["sources"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    presentation = Presentation(HERE/"final_research.pptx")
    pdf = pymupdf.open(HERE/"final_research.pdf")
    assert len(spec) == len(presentation.slides) == len(pdf)
    assert sum(not s["appendix"] for s in spec) == 14
    assert sources["planned_duration_seconds"] == 800
    main = [s for s in spec if not s["appendix"]]
    assert [s["title"] for s in main[1:5]] == [
        "Проблема", "Цель исследования", "Постановка задачи", "Описание метода"]
    assert not any("Гипотеза:" in e.get("text", "") for s in main for e in s["elements"])
    # Font used on this Mac; catches unsupported superscripts before delivery.
    font = TTFont("/System/Library/Fonts/Supplemental/Arial.ttf")
    covered = set().union(*(set(table.cmap) for table in font["cmap"].tables))
    editable_tables = editable_text_boxes = equation_images = 0
    pdf_texts = []
    for definition, slide, page in zip(spec, presentation.slides, pdf):
        slide_number = definition["number"]
        expected = []
        for element in definition["rendered_elements"]:
            if element["type"] == "text":
                expected.append(element["text"])
            elif element["type"] == "table":
                expected += [cell["text"] for cell in table_cells(element)]
            elif element["type"] == "equation":
                equation_images += 1
        expected_characters = set("".join(expected))
        missing = {c for c in expected_characters if ord(c) > 32 and ord(c) not in covered}
        assert not missing, (slide_number, missing)
        actual = []
        for shape in slide.shapes:
            assert min(shape.left, shape.top) >= -12700, (slide_number, shape.name)
            assert shape.left+shape.width <= presentation.slide_width+12700, (slide_number, shape.name)
            assert shape.top+shape.height <= presentation.slide_height+12700, (slide_number, shape.name)
            if shape.has_text_frame:
                actual.append(shape.text)
                editable_text_boxes += bool(shape.text)
            if shape.has_table:
                editable_tables += 1
                actual += [cell.text for row in shape.table.rows for cell in row.cells]
        ppt_text = compact("\n".join(actual))
        pdf_text = compact(page.get_text())
        pdf_texts.append(page.get_text())
        for text in expected:
            assert compact(text) in ppt_text, (slide_number, "PPTX text mismatch", text)
            assert compact(text) in pdf_text, (slide_number, "PDF text mismatch", text)
        assert compact(definition["notes"]) in compact(slide.notes_slide.notes_text_frame.text)
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    x0, y0, x1, y1 = span["bbox"]
                    assert 0 <= x0 < x1 <= 960.1 and 0 <= y0 < y1 <= 540.1, (
                        slide_number, span["text"], span["bbox"])
    out = ROOT/"outputs/final_presentation/qa"
    out.mkdir(parents=True, exist_ok=True)
    for i, page in enumerate(pdf):
        page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False).save(out/f"slide_{i+1:02}.png")
    for start in range(0, len(pdf), 9):
        sheet = Image.new("RGB", (1440, 870), "#d0d5da")
        draw = ImageDraw.Draw(sheet)
        for i in range(start, min(start+9, len(pdf))):
            image = Image.open(out/f"slide_{i+1:02}.png")
            image.thumbnail((474, 267))
            x, y = ((i-start) % 3)*480, ((i-start)//3)*290
            sheet.paste(image, (x, y+20))
            draw.text((x+5, y+4), str(i+1), fill="#182535")
        sheet.save(out/f"contact_{start//9+1}.png")
    (out/"extracted_text.txt").write_text("\n\n".join(pdf_texts))
    report = dict(
        passed=True, slide_count=len(spec), main_slides=14,
        appendix_slides=len(spec)-14, planned_duration_seconds=800,
        verified_source_files=len(sources["sources"]),
        pilot_source_hashes_verified=sources["pilot_source_hashes_verified"],
        editable_tables=editable_tables, editable_text_boxes=editable_text_boxes,
        equation_images=equation_images,
        checks=["source hashes", "native PPTX and PDF text against slide specification",
                "PPTX shape bounds", "PDF glyph bounds", "Arial glyph coverage",
                "speaker notes on every slide", "slide counts and timing",
                "problem, goal, formal task and method precede experiments",
                "no per-experiment hypothesis blocks in the main narrative"],
        rendering_limit="PDF uses ReportLab; native PowerPoint/Keynote visual rendering was not available.",
        artifact_sha256={name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                         for name in ["final_research.pptx", "final_research.pdf",
                                      "speaker_notes_ru.md", "slides.json"]},
    )
    (HERE/"verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "artifact_sha256"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
