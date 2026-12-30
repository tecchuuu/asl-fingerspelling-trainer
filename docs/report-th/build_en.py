"""Build the English version of the final report (.docx) from content-en/*.txt.

Same layout and content format as build_th.py (Letter, 1-inch margins, same figures and
tables), but in Times New Roman with English labels (Chapter, Table, Figure, Contents).
TH SarabunPSK sizes are scaled by 0.75 (16 pt body becomes 12 pt), which keeps the text
about the same visual size.

Cover details come from cover.local.json (gitignored); its "en" entry overrides the Thai
values (name, lecturer, department, ...). Output goes to out/ (gitignored).

    python docs/report-th/build_en.py
    powershell -File docs/report-th/word_finish.ps1 -In <raw docx> -Out <docx> -Pdf <pdf>
"""

import re
import sys

import docx
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

import build_th as b
from build_th import th

EN_FONT = "Times New Roman"
SCALE = 0.75
BODY = 24   # half-points: 12 pt

# ------------------------------------------------------------------ swap the Thai settings

_orig_set_run_font = th.set_run_font


def set_run_font_en(run, size=th.BODY_SZ, bold=False, color=None, font=th.FONT,
                    italic_off=False, cs=False):
    if font == "TH SarabunPSK":
        font, size = EN_FONT, round(size * SCALE)
    _orig_set_run_font(run, size, bold, color, font, italic_off, cs)


def caption_en(doc, kind, no, text, labels, keep_next=False):
    word = {"ตาราง": "Table", "รูป": "Figure"}.get(kind, kind)
    par = doc.add_paragraph()
    th.ppr(par, before=120, after=240, jc="center", keep_next=keep_next)
    th.add_text(par, f"{word} {no} ", th.BODY_SZ, True)
    th.add_runs(par, th.resolve(text, labels))
    return par


def number_en(blocks):
    """th.number() with English chapter names: 'Chapter 3', 'Appendix A'."""
    labels = {}
    sec = sub = tab = fig = 0
    chap = None
    for blk in blocks:
        if blk["t"] == "chapter":
            m = re.search(r"Chapter\s+(\d+)", blk["num"])
            m2 = re.search(r"Appendix\s+(\S+)", blk["num"])
            chap = m.group(1) if m else (m2.group(1) if m2 else None)
            sec = sub = tab = fig = 0
        elif blk["t"] == "h3":
            sec += 1
            sub = 0
            blk["no"] = f"{chap}.{sec}" if chap else ""
        elif blk["t"] == "h4":
            sub += 1
            blk["no"] = f"{chap}.{sec}.{sub}"
        elif blk["t"] == "table":
            tab += 1
            blk["no"] = f"{chap}.{tab}"
        elif blk["t"] == "fig":
            fig += 1
            blk["no"] = f"{chap}.{fig}"
        if blk.get("label"):
            labels[blk["label"]] = blk.get("no", chap)
    return labels


th.set_run_font = set_run_font_en
th.caption = caption_en
th.FONT = EN_FONT            # read at run time by style_fonts()
th.BODY_JC = "both"          # plain justified instead of Thai Distributed
th.LIST_JC = "left"


# ------------------------------------------------------------------ English cover and contents

def cover_en(d, c):
    todo = lambda key: c.get(key) or f"[[TODO {key}]]"   # noqa: E731
    b.centred(d, "Hand Shape Classification with Deep Learning (MLP + CNN)", 40, True, before=600)
    b.centred(d, "for a Real-time Sign Language Fingerspelling Trainer", 40, True)
    b.centred(d, "Fingerspell: Real-time ASL Fingerspelling Practice with Hand Landmarks", 32, True, before=240)
    b.centred(d, "By", th.BODY_SZ, True, before=1200)
    b.centred(d, f"{todo('name')}  Student ID {todo('student_id')}")
    b.centred(d, f"Section {todo('section')}  Group {todo('group_name')}")
    b.centred(d, "Presented to", th.BODY_SZ, True, before=600)
    b.centred(d, todo("lecturer"))
    b.centred(d, "This report is part of CS461 Neural Networks and Deep Learning", before=1400)
    b.centred(d, "Semester 1, Academic Year 2026")
    for key in ("department", "faculty", "university"):
        if c.get(key):
            b.centred(d, c[key])
    b.centred(d, f"Presentation video: {c.get('video_link') or '[[TODO video link]]'}", before=360)


def toc_en(d):
    b.centred(d, "Contents", 40, True, after=240, page_break=True)
    par = d.add_paragraph()
    for kind, text in (("begin", None), (None, ' TOC \\o "1-3" \\h \\z \\u '), ("separate", None),
                       (None, "Right-click and choose Update Field to build the contents"), ("end", None)):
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
            th.set_run_font(r, th.BODY_SZ)
            r._r.append(parse_xml(f'<w:t {nsdecls("w")}>{text}</w:t>'))


def english_numbering(d):
    """The bullet/number list definitions from build_th carry TH SarabunPSK 16 pt."""
    el = d.part.numbering_part.element
    for rf in el.iter(qn("w:rFonts")):
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            if rf.get(qn(a)) == "TH SarabunPSK":
                rf.set(qn(a), EN_FONT)
    for tag in ("w:sz", "w:szCs"):
        for e in el.iter(qn(tag)):
            if e.get(qn("w:val")) == "32":
                e.set(qn("w:val"), str(BODY))


def english_headings(d):
    """style_fonts() sets Heading 1/2 at 20 pt (TH SarabunPSK); scale them like the body."""
    root = d.styles.element
    for sid in ("Heading1", "Heading2"):
        st = root.find(f"{qn('w:style')}[@{qn('w:styleId')}='{sid}']")
        for tag in ("w:sz", "w:szCs"):
            for e in st.iter(qn(tag)):
                e.set(qn("w:val"), str(round(40 * SCALE)))


def content_files_en(c):
    tmp = b.OUT_DIR / "content-en"
    tmp.mkdir(parents=True, exist_ok=True)
    files = []
    for n in b.ORDER:
        src = b.HERE / "content-en" / f"{n}.txt"
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8")
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: c.get(m.group(1)) or f"[[TODO {m.group(1)}]]", text)
        (tmp / src.name).write_text(text, encoding="utf-8")
        files.append(tmp / src.name)
    return files


def main(out):
    c = b.load_cover()
    c.update({k: v for k, v in c.get("en", {}).items() if not k.startswith("_")})
    d = docx.Document()
    b.page_setup(d)
    th.style_fonts(d, size=BODY)
    english_headings(d)
    bullet_id = b.add_numbering(d)
    english_numbering(d)
    cover_en(d, c)

    blocks = th.parse(content_files_en(c))
    labels = number_en(blocks)
    first_chapter = next(i for i, blk in enumerate(blocks) if blk["t"] == "chapter")
    b.render(d, blocks[:first_chapter], labels, bullet_id)     # abstract
    toc_en(d)
    b.render(d, blocks[first_chapter:], labels, bullet_id)
    d.save(out)
    print("labels:", len(labels), "blocks:", len(blocks), "->", out)


if __name__ == "__main__":
    b.OUT_DIR.mkdir(exist_ok=True)
    main(sys.argv[1] if len(sys.argv) > 1 else b.OUT_DIR / "report_en_raw.docx")
