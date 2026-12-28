"""Editable PowerPoint and vector PDF from the same slide geometry."""
from __future__ import annotations

from io import BytesIO
import json
import math
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/final_presentation/mpl_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W, H = 960.0, 540.0
COLORS = dict(
    ink="#171717", blue="#2C4E78", navy="#244576", orange="#2C4E78",
    teal="#167B73", red="#A94F59", gray="#626262", muted="#F2F2F2",
    line="#B7B7B7", white="#FFFFFF", pale_orange="#FCF2E9",
    pale_teal="#EAF5F2", pale_red="#FAEDEF",
)


def register_fonts() -> None:
    directory = Path("/System/Library/Fonts/Supplemental")
    for name, file in (("Arial", "Arial.ttf"), ("ArialBold", "Arial Bold.ttf"),
                       ("ArialItalic", "Arial Italic.ttf")):
        path = directory / file
        if not path.exists():
            from matplotlib import font_manager
            weight = "bold" if name.endswith("Bold") else "normal"
            style = "italic" if name.endswith("Italic") else "normal"
            path = Path(font_manager.findfont(FontProperties(family="DejaVu Sans", weight=weight, style=style)))
        pdfmetrics.registerFont(TTFont(name, str(path)))


register_fonts()


def color(value: str) -> str:
    return COLORS.get(value, value)


def wrap(text: str, width: float, size: float, bold: bool = False) -> list[str]:
    """Freeze line breaks for both renderers using the same font metrics."""
    font = "ArialBold" if bold else "Arial"
    result = []
    for paragraph in text.split("\n"):
        if not paragraph:
            result.append("")
            continue
        current = ""
        for word in paragraph.split():
            proposal = word if not current else current + " " + word
            if pdfmetrics.stringWidth(proposal, font, size) <= width + .01:
                current = proposal
            else:
                if current:
                    result.append(current)
                assert pdfmetrics.stringWidth(word, font, size) <= width + .01, (word, width, size)
                current = word
        result.append(current)
    return result


class Slide:
    def __init__(self, title: str, section: str = "", source: str = "",
                 notes: str = "", seconds: int = 45, appendix: bool = False) -> None:
        self.title, self.section, self.source = title, section, source
        self.notes, self.seconds, self.appendix = notes, seconds, appendix
        self.elements: list[dict[str, Any]] = []

    def text(self, text: str, x: float, y: float, w: float, size: float = 22,
             bold: bool = False, ink: str = "ink", leading: float | None = None,
             align: str = "left", max_h: float | None = None) -> float:
        leading = leading or size * 1.22
        lines = wrap(text, w, size, bold)
        height = leading * len(lines)
        if max_h is not None:
            assert height <= max_h + .1, (self.title, text, height, max_h)
        assert x >= 0 and y >= 0 and x+w <= W+.1 and y+height <= H+.1, (self.title, text)
        self.elements.append(dict(type="text", text="\n".join(lines), x=x, y=y, w=w,
                                  h=height, size=size, bold=bold, color=color(ink),
                                  leading=leading, align=align))
        return height

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "muted",
             stroke: str | None = None, line_width: float = .7) -> None:
        self.elements.append(dict(type="rect", x=x, y=y, w=w, h=h, fill=color(fill),
                                  stroke=color(stroke) if stroke else None, line_width=line_width))

    def line(self, x1: float, y1: float, x2: float, y2: float,
             ink: str = "line", width: float = 1.2) -> None:
        self.elements.append(dict(type="line", x=x1, y=y1, x2=x2, y2=y2,
                                  color=color(ink), line_width=width))

    def circle(self, x: float, y: float, diameter: float, fill: str = "blue") -> None:
        self.elements.append(dict(type="circle", x=x, y=y, w=diameter, h=diameter, fill=color(fill)))

    def arrow(self, x1: float, y1: float, x2: float, y2: float,
              ink: str = "blue", width: float = 2) -> None:
        self.line(x1, y1, x2, y2, ink, width)
        angle = math.atan2(y2-y1, x2-x1)
        self.elements.append(dict(type="triangle", x=x2, y=y2, size=7,
                                  angle=angle, fill=color(ink)))

    def label(self, text: str, x: float, y: float, w: float, tone: str = "blue") -> None:
        # Plain captions keep experimental scope visible without colored banners.
        self.text(text, x, y+3, w, 15, False, "gray", max_h=22)

    def panel(self, heading: str, body: str, x: float, y: float, w: float,
              h: float, tone: str = "blue", body_size: float = 21) -> None:
        self.rect(x, y, w, h, "pale_orange" if tone == "orange" else "muted")
        self.rect(x, y, 4, h, tone)
        head_h = self.text(heading, x+17, y+13, w-32, 20, True, tone)
        self.text(body, x+17, y+head_h+25, w-32, body_size, max_h=h-head_h-34)

    def takeaway(self, text: str, y: float = 454, tone: str = "blue", size: float = 20) -> None:
        self.text(text, 42, y, 876, size, False, "ink", max_h=49)

    def equation(self, latex: str, x: float, y: float, w: float, h: float,
                 size: float = 28) -> None:
        self.elements.append(dict(type="equation", latex=latex, x=x, y=y, w=w, h=h, size=size))

    def picture(self, path: str, x: float, y: float, w: float, h: float) -> None:
        """Place an unchanged extracted source figure; path is relative to the project."""
        assert (ROOT/path).is_file(), path
        self.elements.append(dict(type="picture", path=path, x=x, y=y, w=w, h=h))

    def table(self, headers: list[str], rows: list[list[str]], x: float, y: float,
              widths: list[float], row_h: float = 34, head_h: float = 42,
              size: float = 18, aligns: list[str] | None = None,
              accents: dict[tuple[int, int], str] | None = None) -> None:
        assert len(headers) == len(widths)
        assert all(len(r) == len(headers) for r in rows)
        assert y+head_h+len(rows)*row_h <= 501, (self.title, "table too tall")
        self.elements.append(dict(type="table", headers=headers, rows=rows, x=x, y=y,
            w=sum(widths), h=head_h+len(rows)*row_h, widths=widths, row_h=row_h, head_h=head_h,
            size=size, aligns=aligns or ["left"]+["center"]*(len(headers)-1),
            accents={f"{r},{c}":v for (r,c),v in (accents or {}).items()}))

    def forest(self, rows: list[dict[str, Any]], x: float, y: float, w: float,
               row_h: float, limits: tuple[float, float], labels: bool = True,
               numbers: bool = True) -> None:
        label_w = 166 if labels else 0
        number_w = 115 if numbers else 0
        left, right = x+label_w, x+w-number_w
        lo, hi = limits
        def at(value: float) -> float:
            return left+(value-lo)/(hi-lo)*(right-left)
        self.line(at(0), y-5, at(0), y+len(rows)*row_h-9, "gray", 1)
        for i, row in enumerate(rows):
            yy = y+i*row_h
            low, high, mean = row["low"], row["high"], row["mean"]
            assert lo <= low <= high <= hi, row
            tone = "teal" if low > 0 else ("red" if high < 0 else "gray")
            if labels:
                self.text(row["label"], x, yy, label_w-10, 17)
            center = yy+11
            self.line(at(low), center, at(high), center, tone, 2.2)
            for value in (low, high):
                self.line(at(value), center-4, at(value), center+4, tone, 1)
            self.circle(at(mean)-3.5, center-3.5, 7, tone)
            if numbers:
                self.text(f"{mean:+.5f}".replace(".", ","), right+13, yy, number_w-13, 17, False, tone)
        for value in (lo, 0, hi):
            self.text(f"{value:+.3f}".replace(".", ","), at(value)-30,
                      y+len(rows)*row_h+1, 60, 13, ink="gray", align="center")

    def serialize(self) -> dict[str, Any]:
        return dict(title=self.title, section=self.section, source=self.source,
                    notes=self.notes, seconds=self.seconds, appendix=self.appendix, elements=self.elements)


def equation_image(element: dict[str, Any], directory: Path) -> Path:
    import hashlib
    key = hashlib.sha256((element["latex"]+str(element["size"])).encode()).hexdigest()[:16]
    target = directory / (key+".png")
    if not target.exists():
        buffer = BytesIO()
        mathtext.math_to_image("$"+element["latex"]+"$", buffer,
                              prop=FontProperties(size=element["size"]), dpi=260, format="png", color="#202B38")
        target.write_bytes(buffer.getvalue())
    return target


def ppt_text(slide: Any, el: dict[str, Any]) -> None:
    shape = slide.shapes.add_textbox(Pt(el["x"]), Pt(el["y"]), Pt(el["w"]), Pt(el["h"]+2))
    frame = shape.text_frame
    frame.clear()
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    for i, line in enumerate(el["text"].split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.alignment = {"left":PP_ALIGN.LEFT, "center":PP_ALIGN.CENTER, "right":PP_ALIGN.RIGHT}[el["align"]]
        p.line_spacing = Pt(el["leading"])
        p.space_before = p.space_after = Pt(0)
        p.font.name = "Arial"
        p.font.size = Pt(el["size"])
        p.font.bold = el["bold"]
        p.font.color.rgb = RGBColor.from_string(el["color"][1:])


def pdf_text(pdf: canvas.Canvas, el: dict[str, Any]) -> None:
    font = "ArialBold" if el["bold"] else "Arial"
    pdf.setFont(font, el["size"])
    pdf.setFillColor(HexColor(el["color"]))
    ascent = pdfmetrics.getAscent(font)/1000*el["size"]
    for i, line in enumerate(el["text"].split("\n")):
        yy = H-el["y"]-ascent-i*el["leading"]
        if el["align"] == "center":
            pdf.drawCentredString(el["x"]+el["w"]/2, yy, line)
        elif el["align"] == "right":
            pdf.drawRightString(el["x"]+el["w"], yy, line)
        else:
            pdf.drawString(el["x"], yy, line)


def table_cells(el: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for r, row in enumerate([el["headers"], *el["rows"]]):
        yy = el["y"] if r == 0 else el["y"]+el["head_h"]+(r-1)*el["row_h"]
        height = el["head_h"] if r == 0 else el["row_h"]
        xx = el["x"]
        for c, (value, width) in enumerate(zip(row, el["widths"])):
            fill = color("white")
            accent = el["accents"].get(f"{r-1},{c}") if r else None
            size = el["size"]-1 if r == 0 else el["size"]
            lines = wrap(value, width-14, size, bool(r == 0 or accent))
            line_h = size*1.1
            assert len(lines)*line_h <= height-3, (value, height, size, width)
            result.append(dict(r=r, c=c, x=xx, y=yy, w=width, h=height, fill=fill,
                text="\n".join(lines), size=size, bold=bool(r == 0 or accent),
                color=color("ink"), leading=line_h,
                text_y=yy+(height-len(lines)*line_h)/2,
                align="center" if r == 0 else el["aligns"][c]))
            xx += width
    return result


def render(slides: list[Slide], output: Path, basename: str = "final_research") -> None:
    output.mkdir(parents=True, exist_ok=True)
    assets = output/"assets"
    assets.mkdir(exist_ok=True)
    main_count = sum(not s.appendix for s in slides)
    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = Inches(W/72), Inches(H/72)
    presentation.core_properties.title = "Планирование рекомендаций на основе iALS"
    presentation.core_properties.subject = "Согласованные переходы, модели среды и offline GRPO"
    presentation.core_properties.language = "ru-RU"
    presentation.core_properties.author = "Ромашкина Арина"
    pdf = canvas.Canvas(str(output/(basename+".pdf")), pagesize=(W,H))
    pdf.setTitle(presentation.core_properties.title)
    pdf.setSubject(presentation.core_properties.subject)
    pdf.setAuthor("Ромашкина Арина")
    timing = (f"Основной рассказ: {main_count} слайдов; плановый тайминг "
              f"{sum(s.seconds for s in slides if not s.appendix)//60} мин "
              f"{sum(s.seconds for s in slides if not s.appendix)%60} с.") if main_count else (
              f"Дополнительные материалы: {len(slides)} слайдов для ответов на вопросы.")
    notes = ["# Сценарий научной защиты" if main_count else "# Заметки к приложению", "", timing,
             "Приложение предназначено для вопросов; его не нужно читать подряд.", ""]
    manifests = []
    appendix_index = 0
    for index, content in enumerate(slides, 1):
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        elements = list(content.elements)
        if index != 1 or content.appendix:
            header = Slide("")
            header.rect(0,0,W,61,"muted")
            header.text(content.title,28,17,904,30,False,"blue",max_h=42)
            elements = header.elements+elements
        footer = Slide("")
        # Source paths belong in speaker notes, not in the audience's visual flow.
        if content.appendix:
            appendix_index += 1
            counter = f"A{appendix_index} / {len(slides)-main_count}"
        else:
            counter = f"{index} / {main_count}"
        footer.text(counter,856,519,72,12,ink="ink",align="right")
        elements += footer.elements
        pdf.bookmarkPage(f"slide{index}")
        pdf.addOutlineEntry(content.title,f"slide{index}",0)
        for el in elements:
            kind = el["type"]
            if kind == "text":
                ppt_text(slide,el);pdf_text(pdf,el)
            elif kind in ("rect","circle"):
                assert 0 <= el["x"] and 0 <= el["y"] and el["x"]+el["w"] <= W+.1 and el["y"]+el["h"] <= H+.1
                shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE if kind=="rect" else MSO_SHAPE.OVAL,
                    Pt(el["x"]),Pt(el["y"]),Pt(el["w"]),Pt(el["h"]))
                shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(el["fill"][1:])
                if el.get("stroke"):
                    shape.line.color.rgb=RGBColor.from_string(el["stroke"][1:])
                    shape.line.width=Pt(el["line_width"])
                else:shape.line.fill.background()
                pdf.setFillColor(HexColor(el["fill"]))
                pdf.setStrokeColor(HexColor(el.get("stroke") or el["fill"]))
                pdf.setLineWidth(el.get("line_width",.7))
                if kind=="rect":pdf.rect(el["x"],H-el["y"]-el["h"],el["w"],el["h"],stroke=bool(el.get("stroke")),fill=1)
                else:pdf.ellipse(el["x"],H-el["y"]-el["h"],el["x"]+el["w"],H-el["y"],stroke=0,fill=1)
            elif kind=="line":
                from pptx.enum.shapes import MSO_CONNECTOR
                shape=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(el["x"]),Pt(el["y"]),Pt(el["x2"]),Pt(el["y2"]))
                shape.line.color.rgb=RGBColor.from_string(el["color"][1:]);shape.line.width=Pt(el["line_width"])
                pdf.setStrokeColor(HexColor(el["color"]));pdf.setLineWidth(el["line_width"])
                pdf.line(el["x"],H-el["y"],el["x2"],H-el["y2"])
            elif kind=="triangle":
                angle,size=el["angle"],el["size"];xx,yy=el["x"],el["y"]
                points=[(xx,yy),(xx-size*math.cos(angle)+size*.45*math.sin(angle),yy-size*math.sin(angle)-size*.45*math.cos(angle)),
                        (xx-size*math.cos(angle)-size*.45*math.sin(angle),yy-size*math.sin(angle)+size*.45*math.cos(angle))]
                builder=slide.shapes.build_freeform(Pt(points[0][0]),Pt(points[0][1]),scale=1)
                builder.add_line_segments([(int(Pt(x)),int(Pt(y))) for x,y in points[1:]],close=True)
                shape=builder.convert_to_shape();shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(el["fill"][1:]);shape.line.fill.background()
                p=pdf.beginPath();p.moveTo(points[0][0],H-points[0][1])
                for x,y in points[1:]:p.lineTo(x,H-y)
                p.close();pdf.setFillColor(HexColor(el["fill"]));pdf.drawPath(p,stroke=0,fill=1)
            elif kind in ("equation", "picture"):
                path=equation_image(el,assets) if kind=="equation" else ROOT/el["path"]
                width,height=Image.open(path).size
                scale=min(el["w"]/width,el["h"]/height)
                ww,hh=width*scale,height*scale
                slide.shapes.add_picture(str(path),Pt(el["x"]),Pt(el["y"]+(el["h"]-hh)/2),Pt(ww),Pt(hh))
                pdf.drawImage(str(path),el["x"],H-el["y"]-(el["h"]+hh)/2,ww,hh,mask="auto")
            elif kind=="table":
                shape=slide.shapes.add_table(len(el["rows"])+1,len(el["headers"]),Pt(el["x"]),Pt(el["y"]),Pt(el["w"]),Pt(el["h"]))
                table=shape.table
                table.first_row = False
                table.horz_banding = False
                table.vert_banding = False
                for j,width in enumerate(el["widths"]):table.columns[j].width=Pt(width)
                table.rows[0].height=Pt(el["head_h"])
                for row in list(table.rows)[1:]:row.height=Pt(el["row_h"])
                for cell in table_cells(el):
                    target=table.cell(cell["r"],cell["c"])
                    target.fill.solid();target.fill.fore_color.rgb=RGBColor.from_string(cell["fill"][1:])
                    target.margin_left=target.margin_right=Pt(7);target.margin_top=target.margin_bottom=Pt(0)
                    target.vertical_anchor=MSO_ANCHOR.MIDDLE
                    frame=target.text_frame;frame.clear();frame.word_wrap=False
                    for j,line in enumerate(cell["text"].split("\n")):
                        p=frame.paragraphs[0] if j==0 else frame.add_paragraph()
                        p.text=line;p.font.name="Arial";p.font.size=Pt(cell["size"]);p.font.bold=cell["bold"]
                        p.font.color.rgb=RGBColor.from_string(cell["color"][1:])
                        p.alignment={"left":PP_ALIGN.LEFT,"center":PP_ALIGN.CENTER,"right":PP_ALIGN.RIGHT}[cell["align"]]
                        p.line_spacing=Pt(cell["leading"]);p.space_after=p.space_before=Pt(0)
                    tcPr=target._tc.get_or_add_tcPr()
                    for edge in ("lnL","lnR","lnT","lnB"):
                        ln=OxmlElement("a:"+edge)
                        rule = ((edge == "lnT" and cell["r"] == 0) or
                                (edge == "lnB" and cell["r"] in (0, len(el["rows"]))))
                        ln.set("w","12700" if rule else "0")
                        if rule:
                            fill=OxmlElement("a:solidFill");rgb=OxmlElement("a:srgbClr")
                            rgb.set("val",COLORS["gray"][1:]);fill.append(rgb);ln.append(fill)
                        else:
                            ln.append(OxmlElement("a:noFill"))
                        tcPr.append(ln)
                    pdf.setFillColor(HexColor(cell["fill"]))
                    pdf.rect(cell["x"],H-cell["y"]-cell["h"],cell["w"],cell["h"],fill=1,stroke=0)
                    pdf_text(pdf,{**cell,"x":cell["x"]+7,"y":cell["text_y"],"w":cell["w"]-14})
                pdf.setStrokeColor(HexColor(COLORS["gray"]));pdf.setLineWidth(.8)
                for yy in (el["y"], el["y"]+el["head_h"], el["y"]+el["h"]):
                    pdf.line(el["x"],H-yy,el["x"]+el["w"],H-yy)
            else:raise ValueError(kind)
        note=f"{content.title}\n\n{content.notes}\n\nИсточники: {content.source}\n"
        equations=[el["latex"] for el in elements if el["type"]=="equation"]
        if equations:note+="\nФормулы LaTeX:\n"+"\n".join(equations)
        slide.notes_slide.notes_text_frame.text=note
        notes += [f"## {index}. {content.title}", "",
                  f"{'Приложение' if content.appendix else str(content.seconds)+' секунд'}. {content.section}", "",
                  content.notes,"",f"Источник: {content.source}",""]
        manifests.append({**content.serialize(),"number":index,"rendered_elements":elements})
        pdf.showPage()
    pdf.save()
    presentation.save(output/(basename+".pptx"))
    notes_name = "speaker_notes_ru.md" if basename == "final_research" else basename+"_notes_ru.md"
    slides_name = "slides.json" if basename == "final_research" else basename+"_slides.json"
    (output/notes_name).write_text("\n".join(notes))
    (output/slides_name).write_text(json.dumps(manifests,ensure_ascii=False,indent=2)+"\n")
