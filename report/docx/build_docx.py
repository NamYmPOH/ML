"""Convert the report's LaTeX subset to Word, using editable OMML for math.

Số trang trong mục lục là trường PAGEREF: sau khi chạy, mở file trong Word, Ctrl+A rồi F9 để cập nhật.
"""
from datetime import date
from pathlib import Path
import re

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as Rel
from docx.shared import Cm, Pt, RGBColor

REPORT = Path(__file__).resolve().parents[1]
CMD = re.compile(r"\\([A-Za-z]+\*?|.)", re.S)


def group(text, i, opening="{", closing="}"):
    while text[i:i+1].isspace():
        i += 1
    if text[i:i+1] != opening:
        raise ValueError(f"Expected {opening}: {text[i:i+70]}")
    start, depth = i + 1, 1
    i += 1
    while depth and i < len(text):
        if text[i] == "\\" and text[i+1:i+2] in (opening, closing, "\\"):
            i += 2
            continue
        depth += (text[i] == opening) - (text[i] == closing)
        i += 1
    if depth:
        raise ValueError(text[start:start+70])
    return text[start:i-1], i


def optional(text, i):
    return group(text, i, "[", "]") if text[i:].lstrip().startswith("[") else ("", i)


def read_tex(path):
    return re.sub(r"(?<!\\)%[^\n]*", "", (REPORT / path).read_text(encoding="utf-8"))


def source(main="main.tex"):
    macros = {}
    for name in ("preamble.tex", "chapters/part_d_tables.tex"):
        text = read_tex(name)
        for match in re.finditer(r"\\newcommand\{\\(\w+)\}", text):
            count, end = optional(text, match.end())
            body, _ = group(text, end)
            macros[match[1]] = int(count or 0), body

    def include(match):
        name = match[1]
        return "" if name in ("preamble", "chapters/part_d_tables") else inputs(name + ".tex")

    def inputs(name):
        return re.sub(r"\\input\{([^}]+)\}", include, read_tex(name))

    pattern = re.compile(r"\\(" + "|".join(macros) + r")(?![A-Za-z0-9])")
    text = inputs(main)
    while match := pattern.search(text):
        end = match.end()
        count, body = macros[match[1]]
        for index in range(1, count + 1):
            arg, end = group(text, end)
            body = body.replace(f"#{index}", arg)
        if text[end:end+2] == "{}":
            end += 2
        text = text[:match.start()] + body + text[end:]
    return text


def el(name, *children, value=None):
    node = OxmlElement(name)
    if value is not None:
        node.set(qn(name.split(":")[0] + ":val"), value)
    node.extend(children)
    return node


def part(name, nodes):
    return el("m:" + name, *nodes)


def math_run(text, style="p"):
    node = el("m:t")
    node.set(qn("xml:space"), "preserve")
    node.text = text
    return el("m:r", el("m:rPr", el("m:sty", value=style)), node)


GREEK = dict(zip("ell Delta Omega alpha varepsilon lambda gamma sigma phi rho delta eta nu beta theta varphi Theta".split(),
                 "ℓ Δ Ω α ε λ γ σ φ ρ δ η ν β θ φ Θ".split()))
SYMBOL = dict(zip(
    "pm in le ge star to cdot approx ne propto times sim infty iff setminus equiv nabla notin partial Rightarrow subseteq cup".split(),
    "± ∈ ≤ ≥ ⋆ → ⋅ ≈ ≠ ∝ × ∼ ∞ ⇔ ∖ ≡ ∇ ∉ ∂ ⇒ ⊆ ∪".split(),
))
SYMBOL.update({"dots": "…", "|": "‖", "{": "{", "}": "}", "%": "%"})


class Math:
    def __init__(self, text, display=False):
        self.text, self.i, self.display = text, 0, display

    def skip(self):
        while self.text[self.i:self.i+1].isspace():
            self.i += 1

    def command(self):
        match = CMD.match(self.text, self.i)
        self.i = match.end()
        return match[1]

    def delimiter(self):
        self.skip()
        char = self.text[self.i]
        if char == "\\":
            return SYMBOL[self.command()]
        self.i += 1
        return char

    def atom(self):
        self.skip()
        char = self.text[self.i]
        if char == "{":
            self.i += 1
            return self.sequence("}")
        if char != "\\":
            self.i += 1
            return [math_run("−" if char == "-" else char, "i" if char.isalpha() and char.isascii() else "p")]
        cmd = self.command()
        if cmd in SYMBOL:
            return [math_run(SYMBOL[cmd])]
        if cmd in GREEK:
            return [math_run(GREEK[cmd], "i")]
        if cmd in ("frac", "tfrac"):
            numerator, denominator = self.atom(), self.atom()
            return [el("m:f", part("num", numerator), part("den", denominator))]
        if cmd == "sqrt":
            return [el("m:rad", el("m:radPr", el("m:degHide", value="1")), el("m:deg"), part("e", self.atom()))]
        if cmd in ("hat", "bar", "tilde"):
            accent = {"hat": "̂", "bar": "̄", "tilde": "̃"}[cmd]
            return [el("m:acc", el("m:accPr", el("m:chr", value=accent)), part("e", self.atom()))]
        if cmd in ("text", "mathrm", "operatorname", "mathbf", "mathbb", "mathcal"):
            self.skip()
            if cmd == "mathcal" and self.text[self.i] != "{":
                raw = self.text[self.i]
                self.i += 1
            else:
                raw, self.i = group(self.text, self.i)
            raw = re.sub(r"\s+", " ", raw.replace(r"\%", "%")).replace("--", "–")
            if cmd == "mathbb":
                raw = raw.translate(str.maketrans("ER", "𝔼ℝ"))
            if cmd == "mathcal":
                raw = raw.translate(str.maketrans("LX", "ℒ𝒳"))
            return [math_run(raw, "b" if cmd == "mathbf" else "p")]
        if cmd in ("Pr", "min", "max", "arg", "ln", "log", "exp", "sin", "cos", "arcsin"):
            return [math_run(cmd + (" " if cmd == "arg" else ""))]
        if cmd == "left":
            begin = self.delimiter()
            inner = self.sequence(r"\right")
            end = self.delimiter()
            prop = el("m:dPr", el("m:begChr", value=begin if begin != "." else ""),
                      el("m:endChr", value=end if end != "." else ""))
            return [el("m:d", prop, part("e", inner))]
        if cmd in ("Big", "big"):
            return [math_run(self.delimiter())]
        if cmd in (",", " ", "quad", "qquad"):
            return [math_run({",": " ", " ": " ", "quad": " ", "qquad": "  "}[cmd])]
        raise ValueError(f"Unsupported math command {cmd}: {self.text}")

    def scripts(self):
        result = {}
        self.skip()
        while self.text[self.i:self.i+1] in ("_", "^"):
            key = self.text[self.i]
            self.i += 1
            result[key] = self.atom()
            self.skip()
        return result

    def sequence(self, stop=None):
        nodes = []
        while True:
            self.skip()
            if stop and self.text.startswith(stop, self.i):
                self.i += len(stop)
                return nodes
            if self.i == len(self.text):
                if stop:
                    raise ValueError(f"Unclosed {stop}: {self.text}")
                return nodes
            nary = re.match(r"\\(sum|prod)(?![A-Za-z])", self.text[self.i:])
            if nary:
                self.i += len(nary[0])
                scripts = self.scripts()
                prop = el("m:naryPr", el("m:chr", value={"sum": "∑", "prod": "∏"}[nary[1]]),
                          el("m:limLoc", value="undOvr" if self.display else "subSup"),
                          el("m:subHide", value="0" if "_" in scripts else "1"),
                          el("m:supHide", value="0" if "^" in scripts else "1"))
                nodes.append(el("m:nary", prop, part("sub", scripts.get("_", [])),
                                part("sup", scripts.get("^", [])), part("e", self.scripted_atom())))
                continue
            nodes.extend(self.scripted_atom())

    def scripted_atom(self):
        base = self.atom()
        scripts = self.scripts()
        if not scripts:
            return base
        name = {("^",): "sSup", ("_",): "sSub", ("^", "_"): "sSubSup"}[tuple(sorted(scripts))]
        args = [part(tag, scripts[key]) for key, tag in [("_", "sub"), ("^", "sup")] if key in scripts]
        return [el("m:" + name, part("e", base), *args)]


def equation(text, display=False):
    return part("oMath", Math(text, display).sequence())


def link(paragraph, text, *, target=None, anchor=None):
    node = el("w:hyperlink")
    if target:
        node.set(qn("r:id"), paragraph.part.relate_to(target, Rel.HYPERLINK, is_external=True))
    else:
        node.set(qn("w:anchor"), anchor)
    label = el("w:t")
    label.text = text
    node.append(el("w:r", el("w:rPr", el("w:color", value="164F73")), label))
    paragraph._p.append(node)


def toc_entry(paragraph, title, anchor, level):
    """Dòng mục lục: tiêu đề (liên kết) + tab chấm + số trang (trường PAGEREF, Word cập nhật)."""
    def run(*children):
        props = el("w:rPr", *([el("w:b")] if level == 1 else []))
        return el("w:r", props, *children)
    def fld(kind):
        node = el("w:fldChar")
        node.set(qn("w:fldCharType"), kind)
        return node
    text = el("w:t")
    text.text = title
    node = el("w:hyperlink", run(text))
    node.set(qn("w:anchor"), anchor)
    paragraph._p.append(node)
    paragraph._p.append(run(el("w:tab")))
    instr = el("w:instrText")
    instr.text = f" PAGEREF {anchor} \\h "
    instr.set(qn("xml:space"), "preserve")
    number = el("w:t")
    number.text = "?"
    for child in (fld("begin"), instr, fld("separate"), number, fld("end")):
        paragraph._p.append(run(child))


def inline(paragraph, text, refs, *, bold=False, italic=False, mono=False):
    pattern = re.compile(r"(?<!\\)\$|\\|~")

    def run(value):
        value = re.sub(r"\s+", " ", value).replace("\x60\x60", "“").replace("''", "”").replace("--", "–")
        if value:
            r = paragraph.add_run(value)
            r.bold, r.italic = bold, italic
            if mono:
                r.font.name = "Consolas"
                r.font.size = Pt(10)

    i = 0
    while match := pattern.search(text, i):
        run(text[i:match.start()])
        i = match.end()
        if match[0] == "$":
            end = text.index("$", i)
            paragraph._p.append(equation(text[i:end]))
            i = end + 1
        elif match[0] == "~":
            paragraph.add_run("\u00a0")
        else:
            cmd = CMD.match(text, match.start())
            i = cmd.end()
            name = cmd[1]
            if name in ("texttt", "emph", "textbf", "url", "ref", "cite"):
                arg, i = group(text, i)
                if name == "url":
                    link(paragraph, arg, target=arg)
                elif name in ("ref", "cite"):
                    for key in arg.split(","):
                        label, anchor = refs[key.strip()]
                        link(paragraph, f"[{label}]" if name == "cite" else label, anchor=anchor)
                else:
                    inline(paragraph, arg, refs, bold=bold or name == "textbf",
                           italic=italic or name == "emph", mono=mono or name == "texttt")
            elif name in ("_", "&", "%", "{", "}", " ", ","):
                run(name if name != "," else " ")
            elif name == "\\":
                _, i = optional(text, i)
                paragraph.add_run().add_break()
            elif name != "large":
                raise ValueError(f"Unsupported inline command {name}: {text}")
    run(text[i:])


BLOCK = re.compile(r"\\(?:\[|begin\{(\w+)\}|end\{(\w+)\}|(chapter\*?|section\*?|paragraph|appendix|label|addcontentsline|item|bibitem)(?![A-Za-z]))")


def blocks(text):
    start = 0
    while match := BLOCK.search(text, start):
        yield "text", text[start:match.start()]
        start = match.end()
        env, end_env, cmd = match.groups()
        if match[0] == r"\[":
            end = text.index(r"\]", start)
            yield "equation", text[start:end]
            start = end + 2
        elif env in ("table", "figure", "center"):
            end = text.index(r"\end{" + env + "}", start)
            yield env, text[start:end]
            start = end + len(env) + 6
        elif env:
            arg, start = optional(text, start)
            yield "begin", (env, arg)
            if env == "thebibliography":
                _, start = group(text, start)
        elif end_env:
            yield "end", end_env
        elif cmd in ("item", "appendix"):
            yield cmd, ""
        elif cmd == "addcontentsline":
            for _ in range(3):
                _, start = group(text, start)
        else:
            arg, start = group(text, start)
            yield cmd, arg
    yield "text", text[start:]


def catalog(content):
    refs, headings, metadata = {}, [], {}
    chapter = section = proposition = table = figure = citation = 0
    appendix, label, anchor = False, "", ""
    for i, (kind, value) in enumerate(content):
        own = f"report_{i}"
        if kind == "appendix":
            appendix, chapter = True, 0
        elif kind in ("chapter", "chapter*", "section", "section*") or (kind == "begin" and value[0] == "thebibliography"):
            title = value if isinstance(value, str) else "Tài liệu tham khảo"
            level = 2 if kind.startswith("section") else 1
            if kind == "chapter":
                chapter += 1
                prefix = chr(64 + chapter) if appendix else str(chapter)
                section = proposition = table = figure = 0
                label = prefix
                title = ("Phụ lục " if appendix else "Chương ") + prefix + ". " + title
            elif kind == "section":
                section += 1
                label = f"{prefix}.{section}"
            else:
                label = title
            anchor = own
            headings.append((level, title, anchor))
            metadata[i] = level, title, anchor
        elif kind in ("table", "figure"):
            if kind == "table":
                table += 1
                label = f"{prefix}.{table}"
            else:
                figure += 1
                label = f"{prefix}.{figure}"
            anchor = own
            metadata[i] = label, anchor
            for key in re.findall(r"\\label\{([^}]+)\}", value):
                refs[key] = label, anchor
        elif kind == "begin" and value[0] == "menhde":
            proposition += 1
            label, anchor = f"{prefix}.{proposition}", own
            metadata[i] = label, anchor
        elif kind == "label":
            refs[value] = label, anchor
        elif kind == "bibitem":
            citation += 1
            refs[value] = str(citation), own
    return refs, headings, metadata


def mark(paragraph, anchor):
    ident = anchor.split("_")[-1]
    start, end = el("w:bookmarkStart"), el("w:bookmarkEnd")
    start.set(qn("w:name"), anchor)
    for node in (start, end):
        node.set(qn("w:id"), ident)
    paragraph._p.append(start)
    paragraph._p.append(end)


def tabular(doc, body, refs):
    spec = re.search(r"\\begin\{tabular\}", body)
    widths, start = group(body, spec.end())
    columns = re.findall(r"p\{[^}]+\}|[lcr]", widths)
    stop = body.index(r"\end{tabular}", start)
    data = re.sub(r"\\(?:toprule|midrule|bottomrule|cmidrule\(lr\)\{[\d-]+\})", "", body[start:stop])
    rows = [row.strip() for row in data.split(r"\\") if row.strip()]
    table = doc.add_table(rows=len(rows), cols=len(columns))
    table.style = "Light Shading Accent 1" if len(columns) > 1 else "Normal Table"
    table.autofit = False
    cm = [float(w) for w in re.findall(r"p\{([\d.]+)cm\}", widths)]
    unit = ([1] if len(columns) == 1 else [w / sum(cm) for w in cm] if len(cm) == len(columns) else
            [0.36] + [0.64 / (len(columns) - 1)] * (len(columns) - 1) if columns[0] == "l"
            else [0.09, 0.25, 0.115, 0.115, 0.18, 0.25] if len(columns) == 6
            else [1 / len(columns)] * len(columns))
    headers = 2 if r"\multicolumn" in rows[0] else 1
    for col, fraction in zip(table.columns, unit):
        col.width = Cm(15.9 * fraction)
    for ri, row in enumerate(rows):
        tr = table.rows[ri]._tr.get_or_add_trPr()
        tr.append(el("w:cantSplit"))
        if ri < headers and len(columns) > 1:
            tr.append(el("w:tblHeader"))
        ci = 0
        for value in re.split(r"(?<!\\)&", row):
            cell = table.cell(ri, ci)
            span = re.match(r"\s*\\multicolumn\{(\d+)\}\{.\}", value)
            if span:
                count = int(span[1])
                cell = cell.merge(table.cell(ri, ci + count - 1))
                value, _ = group(value, span.end())
            else:
                count = 1
            cell.width = sum(table.columns[k].width for k in range(ci, ci + count))
            p = cell.paragraphs[0]
            p.style = "Table Content"
            if ci > 0 and not widths.startswith("p"):
                p.alignment = Align.CENTER if ri < headers else Align.RIGHT
            p.paragraph_format.keep_with_next = ri < headers and len(columns) > 1
            inline(p, value.strip(), refs, bold=ri < headers and len(columns) > 1)
            ci += count
        if ci != len(columns):
            raise ValueError(f"Wrong column count: {row}")


def configure(doc):
    page = doc.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.left_margin = page.right_margin = page.top_margin = page.bottom_margin = Cm(2.5)
    page.different_first_page_header_footer = True
    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            style.font.name, style.font.size = "Times New Roman", Pt(12)
            style.font.color.rgb = RGBColor(0, 0, 0)
            fonts = style.element.get_or_add_rPr().rFonts
            for key in list(fonts.attrib):
                if key.lower().endswith("theme"):
                    del fonts.attrib[key]
    for name, size in (("Title", 23), ("Heading 1", 17), ("Heading 2", 14), ("Heading 3", 12)):
        doc.styles[name].font.size = Pt(size)
        doc.styles[name].font.bold = True
    normal = doc.styles["Normal"].paragraph_format
    normal.space_after, normal.line_spacing = Pt(4.5), 1.08
    doc.styles["Heading 1"].paragraph_format.page_break_before = True
    for name, size in (("Table Content", 10), ("Mục lục chương", 12), ("Mục lục mục", 11)):
        style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = doc.styles["Normal"]
        style.font.size = Pt(size)
        style.paragraph_format.space_after = Pt(2)
    doc.styles["Mục lục mục"].paragraph_format.left_indent = Cm(0.5)
    doc.styles["Mục lục chương"].font.bold = True
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/*"):
        border.set(qn("w:val"), "nil")
    doc.styles["Caption"].paragraph_format.space_before = Pt(5)
    doc.styles["Caption"].font.size = Pt(10)
    doc.styles["Caption"].font.italic = True
    footer = page.footer.paragraphs[0]
    footer.alignment = Align.CENTER
    field = el("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def display_rows(value):
    value = value.strip()
    # Keep paired statements readable and preserve scalable brackets across source line breaks.
    value = re.sub(r"\s+", " ", value)
    rows = re.split(r"\s*\\qquad\s*", value)
    if len(rows) == 1 and value.startswith(r"p_k(t)="):
        rows = re.split(r"(?==\\frac\{w_L\}|=\\lambda)", value)
    if len(rows) == 1 and value.startswith(r"\frac1n\sum_{i=1}^n"):
        rows = re.split(r"(?=\\le\\prod|\\le\\exp)", value, maxsplit=1)
    if len(rows) == 1 and value.startswith(r"D_2="):
        rows = re.split(r"(?=\\approx)", value)
    return rows


TOPIC = ("CÂY QUYẾT ĐỊNH, BAGGING, BOOSTING", "ỨNG DỤNG ĐỊNH GIÁ CĂN HỘ", "CHUNG CƯ TẠI HÀ NỘI")


def cover(doc, kind, group_text, advisor):
    """Trang bìa theo mẫu của trường: tên trường, logo, loại tài liệu, đề tài, giảng viên, nhóm, sinh viên."""
    def line(text, size, bold=True, before=0, after=0, align=Align.CENTER):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        r = p.add_run(text)
        r.bold, r.font.size = bold, Pt(size)
        return p

    line("TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI", 15, before=10)
    line("KHOA ĐÀO TẠO QUỐC TẾ", 15)
    line("-------------o0o-------------", 13, bold=False, before=14, after=14)
    p = doc.add_paragraph()
    p.alignment = Align.CENTER
    p.add_run().add_picture(str(REPORT / "figures" / "logo_utc.png"), width=Cm(4.2))
    line(kind[0], 19, before=12)
    line(kind[1], 17, after=26)
    line("ĐỀ TÀI 5", 15, after=10)
    for i, text in enumerate(TOPIC):
        line(text, 16, after=30 if i == len(TOPIC) - 1 else 2)
    number = re.match(r"Nhóm (\d+):", group_text)[1]
    members = re.findall(r"([^:,]+?) \((\d+)\)", group_text)
    indent = Cm(1.2)
    for text in (advisor, f"Nhóm: {number}", "Sinh viên thực hiện:"):
        line(text, 14, bold=False, after=8, align=Align.LEFT).paragraph_format.left_indent = indent
    table = doc.add_table(rows=len(members) + 1, cols=2)
    table.alignment = 1
    for k, (row, (name, sid)) in enumerate(zip(table.rows, [("Họ và tên", "Mã sinh viên"), *members])):
        for cell, value in zip(row.cells, (name.strip(), sid)):
            cell.width = Cm(5.5)
            r = cell.paragraphs[0].add_run(value)
            r.font.size, r.bold = Pt(14), k == 0
    p = line("Hà Nội, " + date.today().strftime("%Y"), 14, bold=False, before=60)
    p.paragraph_format.page_break_before = False


def build(main="main.tex", out="de5_bao_cao.docx", figures=6, tables=13,
          kind=("BÁO CÁO BÀI TẬP LỚN", "MÔN HỌC MÁY CƠ BẢN")):
    text = source(main)
    title, _ = group(text, text.index(r"\title") + len(r"\title"))
    author, _ = group(text, text.index(r"\author") + len(r"\author"))
    body = text.split(r"\tableofcontents", 1)[1].split(r"\end{document}", 1)[0]
    content = list(blocks(body))
    refs, headings, metadata = catalog(content)
    doc = Document()
    configure(doc)
    doc.core_properties.title = "Đề tài 5 – Định giá căn hộ chung cư tại Hà Nội"
    doc.core_properties.author = "Lê Quang Thọ, Đặng Phương Nam"
    cover(doc, kind, *re.split(r"\s*\\and\s*", author))
    p = doc.add_paragraph("MỤC LỤC", "Heading 1")
    p.alignment = Align.CENTER
    for level, title, anchor in headings:
        if title == "Mục lục":
            continue
        p = doc.add_paragraph(style="Mục lục chương" if level == 1 else "Mục lục mục")
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        toc_entry(p, title.replace(". ", ": ", 1) if level == 1 else title, anchor, level)
    current = None
    pending = None
    for i, (kind, value) in enumerate(content):
        if i in metadata and len(metadata[i]) == 3:
            level, title, anchor = metadata[i]
            p = doc.add_paragraph(title, f"Heading {level}")
            mark(p, anchor)
            current = None
        elif kind == "text":
            for line in re.split(r"\n\s*\n", value.strip()):
                if not line.strip():
                    continue
                p = current if current is not None else doc.add_paragraph()
                if p.style.name == "Normal" and not p.text:
                    p.paragraph_format.widow_control = True
                inline(p, line.strip(), refs)
                current = None
        elif kind == "paragraph":
            current = doc.add_paragraph()
            inline(current, value + " ", refs, bold=True)
        elif kind == "equation":
            current = None
            for line in display_rows(value):
                p = doc.add_paragraph()
                p.alignment = Align.CENTER
                p.paragraph_format.space_after = Pt(4)
                p._p.append(el("m:oMathPara", equation(line, True)))
        elif kind in ("table", "figure", "center"):
            current = None
            if kind != "center":
                label, anchor = metadata[i]
                cap = re.search(r"\\caption\s*\{", value)
                caption, _ = group(value, cap.end()-1)
                p = doc.add_paragraph(style="Caption")
                p.paragraph_format.keep_with_next = True
                mark(p, anchor)
                inline(p, ("Bảng " if kind == "table" else "Hình ") + label + ". ", refs, bold=True)
                inline(p, caption, refs)
            if kind == "figure":
                img = re.search(r"\\includegraphics(?:\[([^]]+)\])?\{([^}]+)\}", value)
                width = 12.8 if img[1] and img[1].startswith("width=0.8") else 15.9
                p = doc.add_paragraph()
                p.alignment = Align.CENTER
                picture = p.add_run().add_picture(str(REPORT / "figures" / img[2]), width=Cm(width))
                picture._inline.docPr.set("descr", img[2])
            else:
                tabular(doc, value, refs)
        elif kind == "begin":
            env, title = value
            if env in ("enumerate", "itemize"):
                pending = env, 0
            elif env == "menhde":
                label, anchor = metadata[i]
                p = doc.add_paragraph(style="Heading 3")
                mark(p, anchor)
                inline(p, "Mệnh đề " + label + (". " + title if title else ""), refs, bold=True)
            elif env in ("proof", "nhanxet"):
                current = doc.add_paragraph()
                inline(current, "Chứng minh. " if env == "proof" else "Nhận xét. ", refs, italic=True)
        elif kind == "item":
            env, n = pending
            pending = env, n + 1
            if env == "enumerate":
                current = doc.add_paragraph(f"{n + 1}. ")
                current.paragraph_format.left_indent = Cm(0.55)
                current.paragraph_format.first_line_indent = Cm(-0.42)
            else:
                current = doc.add_paragraph(style="List Bullet")
        elif kind == "end":
            current = None
            if value in ("enumerate", "itemize"):
                pending = None
        elif kind == "bibitem":
            n, anchor = refs[value]
            current = doc.add_paragraph(f"[{n}] ")
            current.paragraph_format.space_after = Pt(2)
            current.paragraph_format.keep_together = True
            mark(current, anchor)

    dest = REPORT / "docx" / out
    doc.save(dest)
    copy = Document(dest)
    assert len(copy.inline_shapes) == figures and len(copy.tables) == tables
    math_count = len(copy.element.xpath(".//m:oMath"))
    assert math_count > 100
    assert not [node.text for node in copy.element.xpath(".//w:t | .//m:t") if "\\" in (node.text or "")]
    print(f"{dest.name}: {len(headings)} headings, {len(copy.tables)} tables, "
          f"{len(copy.inline_shapes)} figures, {math_count} equations")


if __name__ == "__main__":
    build()
    build("cong_thuc.tex", "de5_cong_thuc.docx", figures=1, tables=4,
          kind=("SỔ TAY CÔNG THỨC", "MÔN HỌC MÁY CƠ BẢN"))
    build("luong_xu_ly.tex", "de5_luong_xu_ly.docx", figures=1, tables=2,
          kind=("LUỒNG XỬ LÝ THUẬT TOÁN", "MÔN HỌC MÁY CƠ BẢN"))
