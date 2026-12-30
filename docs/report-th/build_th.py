"""Build the Thai final report (.docx) from content/*.txt.

Formatting follows the CS498 Thai report: its helpers in report-th/build.py are imported
(not copied, not modified): TH SarabunPSK in every font slot, Thai text in its own
complex-script runs, Thai Distributed paragraphs, formatting kept in styles.

Content format: see the docstring of the CS498 build.py (= chapter, == section, TABLE, FIG, ...).
Cover details come from cover.local.json (gitignored: real name and student ID); without it,
cover.example.json is used. {{key}} in the content is replaced with that file's values.

Run with a Python that has python-docx:
    python docs/report-th/build_th.py
then let Word update the contents page and export the PDF:
    powershell -File docs/report-th/word_finish.ps1 -In <docx> -Out <docx> -Pdf <pdf>
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG_DIRS = [HERE / "fig", ROOT / "results" / "figures"]
OUT_DIR = HERE / "out"
CS498_BUILD = Path(r"C:\Users\PC\Downloads\Assignment\69_1\CS498 Computer Science Project II\report-th\build.py")

spec = importlib.util.spec_from_file_location("cs498_build", CS498_BUILD)
th = importlib.util.module_from_spec(spec)
spec.loader.exec_module(th)

BODY = th.BODY_SZ        # 16 pt
ORDER = ["front", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7", "refs", "appA", "appB"]


# ------------------------------------------------------------------ document setup

def page_setup(d):
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, side, Inches(1))
    # page number at the bottom centre; none on the cover
    s.different_first_page_header_footer = True
    par = s.footer.paragraphs[0]
    th.ppr(par, before=0, after=0, jc="center")
    for kind, text in (("begin", None), (None, " PAGE "), ("separate", None), (None, "1"), ("end", None)):
        r = par.add_run()
        th.set_run_font(r, BODY)
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._r.append(fc)
        elif text.strip() == "PAGE":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            r._r.append(it)
        else:
            r._r.append(parse_xml(f'<w:t {nsdecls("w")}>{text}</w:t>'))


def add_numbering(d):
    """A bullet list and a decimal list definition; returns the bullet's numId."""
    el = d.part.numbering_part.element
    first_num = el.find(qn("w:num"))

    def abstract(aid, fmt, text):
        return parse_xml(
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{aid}">'
            '<w:multiLevelType w:val="singleLevel"/>'
            f'<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/>'
            f'<w:lvlText w:val="{text}"/><w:lvlJc w:val="left"/>'
            '<w:pPr><w:ind w:left="1080" w:hanging="360"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="TH SarabunPSK" w:hAnsi="TH SarabunPSK" w:cs="TH SarabunPSK"/>'
            '<w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr></w:lvl></w:abstractNum>')

    for a in (abstract(900, "bullet", "•"), abstract(901, "decimal", "%1.")):
        if first_num is not None:
            first_num.addprevious(a)
        else:
            el.append(a)
    el.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="900"><w:abstractNumId w:val="900"/></w:num>'))
    return 900


def centred(d, text, size=BODY, bold=False, before=0, after=0, page_break=False):
    par = d.add_paragraph()
    th.ppr(par, before=before, after=after, jc="center", line=240, page_break_before=page_break)
    th.add_runs(par, text, size, bold)
    return par


def add_link(d, par, url):
    """Append url to par as a clickable link (Word's hyperlink blue, underlined)."""
    start = len(par.runs)
    th.add_text(par, url, BODY, False, "0563C1")
    runs = par.runs[start:]
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), d.part.relate_to(url, RT.HYPERLINK, is_external=True))
    for run in runs:
        run.font.underline = True
        link.append(run._r)
    par._p.append(link)


def cover(d, c):
    todo = lambda key, label: c.get(key) or f"[[TODO {label}]]"   # noqa: E731
    centred(d, "การจำแนกท่ามือด้วย Deep Learning (MLP + CNN)", 40, True, before=600)
    centred(d, "สำหรับระบบฝึกสะกดนิ้วมือภาษามือแบบเรียลไทม์", 40, True)
    centred(d, "Fingerspell: Real-time ASL Fingerspelling Practice with Hand Landmarks", 32, True, before=240)
    centred(d, "จัดทำโดย", BODY, True, before=1200)
    centred(d, f"{todo('name', 'ชื่อ-สกุล')} รหัสนักศึกษา {todo('student_id', 'รหัสนักศึกษา')}")
    centred(d, f"Section {todo('section', 'section')}  กลุ่ม {todo('group_name', 'ชื่อกลุ่ม')}")
    centred(d, "เสนอ", BODY, True, before=600)
    centred(d, todo("lecturer", "ชื่ออาจารย์"))
    centred(d, "รายงานนี้เป็นส่วนหนึ่งของการศึกษาวิชา CS461 Neural Networks and Deep Learning", before=1400)
    centred(d, "ภาคเรียนที่ 1 ปีการศึกษา 2569")
    for key in ("department", "faculty", "university"):
        if c.get(key):
            centred(d, c[key])
    link = c.get("video_link")
    par = centred(d, "ลิงก์คลิปนำเสนอ: " + ("" if link else "[[TODO ใส่ลิงก์คลิปหลังอัปโหลด]]"), before=360)
    if link:
        add_link(d, par, link)


def toc(d):
    centred(d, "สารบัญ", 40, True, after=240, page_break=True)
    par = d.add_paragraph()
    for kind, text in (("begin", None), (None, ' TOC \\o "1-3" \\h \\z \\u '), ("separate", None),
                       (None, "คลิกขวาแล้วเลือก Update Field เพื่อสร้างสารบัญ"), ("end", None)):
        r = par.add_run()
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._r.append(fc)
        elif text.startswith(" TOC"):
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            r._r.append(it)
        else:
            th.set_run_font(r, BODY)
            r._r.append(parse_xml(f'<w:t {nsdecls("w")}>{text}</w:t>'))


# ------------------------------------------------------------------ content

def figure_path(name):
    for folder in FIG_DIRS:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(name)


def render(d, blocks, labels, bullet_id):
    num = th.Numbering(d, abstract_id="901")
    list_id = None
    for b in blocks:
        t = b["t"]
        if t != "num":
            list_id = None
        if t == "chapter":
            th.heading(d, "Heading 1", b["num"], jc="center", size=40, before=0, after=80, page_break_before=True)
            if b["title"]:
                th.heading(d, "Heading 2", b["title"], jc="center", size=40, before=299, after=299)
        elif t == "title":       # front-matter page title: not a heading, so not in the contents
            centred(d, b["text"], 40, True, after=360, page_break=True)
        elif t == "h3":
            th.heading(d, "Heading 3", (b["no"] + " " if b.get("no") else "") + b["text"])
        elif t == "h4":
            th.heading(d, "Heading 4", f'{b["no"]} {b["text"]}', before=240, after=160, first=720)
        elif t == "para":
            par = d.add_paragraph()
            th.ppr(par, before=240, after=240, first=None if b.get("noindent") else 720, jc=th.BODY_JC)
            th.add_runs(par, th.resolve(b["text"], labels))
        elif t == "bullet":
            par = d.add_paragraph(style="List Paragraph")
            th.ppr(par, before=60, after=60, jc=th.LIST_JC)
            th.set_numbering(par, bullet_id)
            th.add_runs(par, th.resolve(b["text"], labels))
        elif t == "num":
            if list_id is None:
                list_id = num.new_list()
            par = d.add_paragraph(style="List Paragraph")
            th.ppr(par, before=60, after=60, jc=th.LIST_JC)
            th.set_numbering(par, list_id)
            th.add_runs(par, th.resolve(b["text"], labels))
        elif t == "table":
            th.render_table(d, b, labels)
        elif t == "fig":
            par = d.add_paragraph()
            th.ppr(par, before=240, after=0, jc="center", keep_next=True)
            par.add_run().add_picture(str(figure_path(b["src"])),
                                      width=Inches(float(b["opts"].get("width", 6.3))))
            th.caption(d, "รูป", b["no"], b["caption"], labels)
        elif t == "ref":
            par = d.add_paragraph()
            th.ppr(par, before=0, after=120, left=720, hanging=720, jc="left")
            th.add_runs(par, b["text"])
        elif t == "code":
            par = d.add_paragraph()
            th.ppr(par, before=0, after=0, left=360, jc="left", line=240)
            th.add_text(par, b["text"], 19, font="Consolas")
        elif t == "pagebreak":
            d.add_paragraph().add_run().add_break(docx.enum.text.WD_BREAK.PAGE)
        else:
            raise ValueError(f"block type {t} not supported here")


def load_cover():
    path = HERE / "cover.local.json"
    if not path.exists():
        print("cover.local.json not found: using cover.example.json")
        path = HERE / "cover.example.json"
    return json.loads(path.read_text(encoding="utf-8"))


def content_files(c):
    """content/*.txt with {{key}} replaced by the cover values, written to out/ (gitignored)."""
    OUT_DIR.mkdir(exist_ok=True)
    tmp = OUT_DIR / "content"
    tmp.mkdir(exist_ok=True)
    files = []
    for n in ORDER:
        src = HERE / "content" / f"{n}.txt"
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8")
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: c.get(m.group(1)) or f"[[TODO {m.group(1)}]]", text)
        (tmp / src.name).write_text(text, encoding="utf-8")
        files.append(tmp / src.name)
    return files


def main(out):
    c = load_cover()
    d = docx.Document()
    page_setup(d)
    th.style_fonts(d)
    bullet_id = add_numbering(d)
    # the default template's first paragraph is empty; reuse nothing from it
    cover(d, c)

    blocks = th.parse(content_files(c))
    labels = th.number(blocks)
    first_chapter = next(i for i, b in enumerate(blocks) if b["t"] == "chapter")
    render(d, blocks[:first_chapter], labels, bullet_id)     # abstracts
    toc(d)
    render(d, blocks[first_chapter:], labels, bullet_id)
    d.save(out)
    print("labels:", len(labels), "blocks:", len(blocks), "->", out)


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    main(sys.argv[1] if len(sys.argv) > 1 else OUT_DIR / "report_th_raw.docx")
