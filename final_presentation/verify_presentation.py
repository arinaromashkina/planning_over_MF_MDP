"""Verify the short defense and its separate supplementary documents."""
from __future__ import annotations

import csv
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


def verify_bundle(basename: str, spec_name: str, covered: set[int], out: Path) -> dict:
    spec = json.loads((HERE/spec_name).read_text())
    presentation = Presentation(HERE/(basename+".pptx"))
    pdf = pymupdf.open(HERE/(basename+".pdf"))
    assert len(spec) == len(presentation.slides) == len(pdf)
    assert presentation.core_properties.author == "Ромашкина Арина"
    editable_tables = editable_text_boxes = equation_images = source_images = words = 0
    per_slide_words = []
    pdf_texts = []
    for definition, slide, page in zip(spec, presentation.slides, pdf):
        words_before = words
        slide_number = definition["number"]
        expected = []
        source_image_hashes = []
        for element in definition["rendered_elements"]:
            if element["type"] == "text":
                expected.append(element["text"])
            elif element["type"] == "table":
                expected += [cell["text"] for cell in table_cells(element)]
            elif element["type"] == "equation":
                equation_images += 1
            elif element["type"] == "picture":
                source_images += 1
                source_image_hashes.append(hashlib.sha256((ROOT/element["path"]).read_bytes()).hexdigest())
        for element in definition["elements"]:
            if element["type"] == "text":
                words += len(element["text"].split())
            elif element["type"] == "table":
                words += len(" ".join(element["headers"]+sum(element["rows"],[])).split())
        per_slide_words.append(words-words_before)
        missing = {c for c in set("".join(expected)) if ord(c)>32 and ord(c) not in covered}
        assert not missing, (basename, slide_number, missing)
        actual, embedded_hashes = [], []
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
            if shape.shape_type == 13:
                embedded_hashes.append(hashlib.sha256(shape.image.blob).hexdigest())
        assert set(source_image_hashes) <= set(embedded_hashes), (slide_number, "source figure changed")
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
                    x0,y0,x1,y1=span["bbox"]
                    assert 0<=x0<x1<=960.1 and 0<=y0<y1<=540.1, (slide_number,span["text"],span["bbox"])
    out.mkdir(parents=True, exist_ok=True)
    for i, page in enumerate(pdf):
        page.get_pixmap(matrix=pymupdf.Matrix(1.25,1.25),alpha=False).save(out/f"slide_{i+1:02}.png")
    for start in range(0,len(pdf),9):
        sheet=Image.new("RGB",(1440,870),"#d0d5da")
        draw=ImageDraw.Draw(sheet)
        for i in range(start,min(start+9,len(pdf))):
            im=Image.open(out/f"slide_{i+1:02}.png")
            im.thumbnail((474,267))
            x,y=((i-start)%3)*480,((i-start)//3)*290
            sheet.paste(im,(x,y+20));draw.text((x+5,y+4),str(i+1),fill="#182535")
        sheet.save(out/f"contact_{start//9+1}.png")
    (out/"extracted_text.txt").write_text("\n\n".join(pdf_texts))
    if basename == "final_research":
        assert len(spec)==18 and all(not s["appendix"] for s in spec)
        assert [s["title"] for s in spec[1:5]] == [
            "Проблема","Цель исследования","Постановка задачи","Описание метода"]
        assert not any("Гипотеза:" in e.get("text","") for s in spec for e in s["elements"])
        title=compact(pdf_texts[0])
        for phrase in ["Ромашкина Арина","Максим Утушкин","Александр Дьяконов","Научная студия"]:
            assert compact(phrase) in title, phrase
        assert source_images==1
        assert "Trapeznikov" in pdf_texts[4] and "Utushkin" in pdf_texts[4]
        assert [s["title"] for s in spec[5:7]] == [
            "Fold-in iALS: от функции потерь к состоянию", "Fold-in iALS: вывод обновления"]
        assert [sum(e["type"] == "equation" for e in s["elements"]) for s in spec[5:7]] == [3, 4]
        assert compact("δ = α, κ = 1 + α") in compact(pdf_texts[6])
        assert [s["title"] for s in spec[9:15]] == [
            "Бейзлайны: рекомендации без планирования", "Обычные методы: результаты",
            "ALS и iALS: меняем только профиль", "Как сравниваем способы планирования",
            "Результаты планирования: GTS", "Результаты планирования: LLN"]
        assert words <= 1150 and max(per_slide_words) <= 110, (words, per_slide_words)
        verify_benchmark_tables(spec)
    else:
        assert len(spec)==19 and all(s["appendix"] for s in spec)
    return dict(slides=len(spec), body_words_including_tables=words,
                max_words_on_one_slide=max(per_slide_words),
                editable_tables=editable_tables,editable_text_boxes=editable_text_boxes,
                equation_images=equation_images,source_images=source_images)


def verify_benchmark_tables(spec: list[dict]) -> None:
    """Check that displayed comparisons use the same cohort and correct CSV methods."""
    with (ROOT/"research/als_vs_ials/aggregate.csv").open() as handle:
        records = list(csv.DictReader(handle))
    index = {(r["condition"], r["cohort"], r["method"]): r for r in records}
    datasets = ["ML-1M", "KuaiRec", "YAMBDA", "VK_UP", "VK_IP"]
    comparisons = [
        ("Обычные методы: результаты", "GTS",
         ["popularity", "item_norm", "fixed:C3:full:dot", "fixed:C3:full:cos"]),
        ("ALS и iALS: меняем только профиль", "GTS",
         ["fixed:A0:full:dot", "fixed:C3:full:dot", "fixed:C3-bin:full:dot"]),
        *[("Результаты планирования: "+protocol, protocol,
           ["fixed:C3:pool:"+m for m in ["cos", "plan1", "greedy", "mcts"]])
          for protocol in ["GTS", "LLN"]],
    ]
    for title, protocol, methods in comparisons:
        definition = next(s for s in spec if s["title"] == title)
        table, = [e for e in definition["elements"] if e["type"] == "table"]
        assert [r[0] for r in table["rows"]] == datasets
        for displayed, ds in zip(table["rows"], datasets):
            expected = []
            for method in methods:
                source = index[ds+"_"+protocol, "search", method]
                assert int(source["n_users"]) == 500 and int(source["n_seeds"]) == 3
                expected.append(f"{float(source['ndcg']):.5f}".replace(".", ","))
            assert displayed[1:] == expected, (title, ds, displayed, expected)


def main() -> None:
    sources=json.loads((HERE/"source_manifest.json").read_text())
    for path,digest in sources["sources"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    assert sources["planned_duration_seconds"]==900
    assert sources["formula_sources"] == ["ials_fold_in.pdf", "ials_fold_in.tex"]
    font=TTFont("/System/Library/Fonts/Supplemental/Arial.ttf")
    covered=set().union(*(set(table.cmap) for table in font["cmap"].tables))
    out=ROOT/"outputs/final_presentation/qa"
    main_result=verify_bundle("final_research","slides.json",covered,out/"main")
    backup_result=verify_bundle("appendix_research","appendix_research_slides.json",covered,out/"appendix")
    report=dict(passed=True,main=main_result,appendix=backup_result,
                planned_duration_seconds=900,verified_source_files=len(sources["sources"]),
                pilot_source_hashes_verified=sources["pilot_source_hashes_verified"],
                checks=["source hashes","PPTX and PDF text against slide specifications",
                        "PPTX shape bounds","PDF glyph bounds","Arial glyph coverage",
                        "speaker notes on every slide","main deck and separate appendix",
                        "baseline definitions precede result tables",
                        "75 benchmark values match the common 500-user, three-seed CSV records",
                        "author, supervisors and course on the title slide",
                        "problem, goal, formal task and method precede experiments",
                        "fold-in derivation and first-positive coefficients are in the main method",
                        "unchanged source figure embedded in PPTX with visible attribution"],
                rendering_limit="PDF uses ReportLab; native PowerPoint/Keynote visual rendering was not available.",
                artifact_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
                    ["final_research.pptx","final_research.pdf","speaker_notes_ru.md","slides.json",
                     "appendix_research.pptx","appendix_research.pdf","appendix_research_notes_ru.md",
                     "appendix_research_slides.json"]})
    (HERE/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="artifact_sha256"},ensure_ascii=False))


if __name__ == "__main__":
    main()
