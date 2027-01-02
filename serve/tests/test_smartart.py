"""The text of SmartArt in Word and PowerPoint files, which a part of its own keeps."""
import html
import io
import re
import unittest
import zipfile
from unittest import mock

from serve.api import documents

MAIN = "http://schemas.openxmlformats.org/"
D = f"{MAIN}drawingml/2006/diagram"
A = f'xmlns:a="{MAIN}drawingml/2006/main"'
R = f'xmlns:r="{MAIN}officeDocument/2006/relationships"'
DGM = f'xmlns:dgm="{D}"'
W = f'xmlns:w="{MAIN}wordprocessingml/2006/main" xmlns:mc="{MAIN}markup-compatibility/2006" {A} {R} {DGM}'
P = f'xmlns:p="{MAIN}presentationml/2006/main" xmlns:mc="{MAIN}markup-compatibility/2006" {A} {R} {DGM}'


def rels(links: dict) -> str:
    """A list of links {id: target}. An id without its digits is the link's kind, which the Word reader goes by."""
    return f'<Relationships xmlns="{MAIN}package/2006/relationships">' + "".join(
        f'<Relationship Id="{i}" Type="x/{i.rstrip("0123456789")}" Target="{target}"/>' for i, target in links.items()) + "</Relationships>"


def para(text: str, fonts: str = "") -> str:
    return "<a:p>" + "<a:br/>".join(f"<a:r><a:rPr>{fonts}</a:rPr><a:t>{html.escape(t)}</a:t></a:r>" for t in text.split("\n")) + "</a:p>"


def point(key: str, text: str = "", kind: str = "", fonts: str = "") -> str:
    return (f'<dgm:pt modelId="{key}"' + (f' type="{kind}"' if kind else "") + ">"
            + (f"<dgm:t><a:bodyPr/>{para(text, fonts)}</dgm:t>" if text else "") + "</dgm:pt>")


def link(source: str, target: str, order: int = 0, kind: str = "", more: str = "") -> str:
    return f'<dgm:cxn srcId="{source}" destId="{target}" srcOrd="{order}"' + (f' type="{kind}"' if kind else "") + f" {more}/>"


def model(points: list, links: list) -> str:
    return (f"<dgm:dataModel {DGM} {A}><dgm:ptLst>{point('0', kind='doc')}{''.join(points)}</dgm:ptLst>"
            f"<dgm:cxnLst>{''.join(links)}</dgm:cxnLst></dgm:dataModel>")


def chart(*texts: str, fonts: str = "") -> str:
    return model([point(str(k), t, fonts=fonts) for k, t in enumerate(texts, 1)], [link("0", str(k), k) for k in range(1, len(texts) + 1)])


def archive(files: dict, strict: bool = False) -> bytes:
    with zipfile.ZipFile(data := io.BytesIO(), "w") as z:
        for name, xml in files.items():
            if strict:
                xml = re.sub(r"http://schemas\.openxmlformats\.org/((?!package)\w+)/2006/", r"http://purl.oclc.org/ooxml/\1/", xml)
            z.writestr(name, xml)
    return data.getvalue()


def read(files: dict, strict: bool = False) -> str:
    kind, main = ("docx", "word/document.xml") if "word/document.xml" in files else ("pptx", "ppt/presentation.xml")
    return documents._read_office(archive(files, strict), "file", kind, main)[0]


NODE = '<w:drawing><a:graphic><dgm:relIds r:dm="{}"/></a:graphic></w:drawing>'


def run(inner: str) -> str:
    return f"<w:r>{inner}</w:r>"


def words(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def word(body: str, links: dict, **others: str) -> dict:
    """`others`: further parts of the Word folder by name; each that holds a diagram links to it as the body does."""
    section = "".join(f'<w:{kind}Reference r:id="{name}"/>' for name in others if (kind := name.rstrip("1")) in ("header", "footer"))
    files = {"word/document.xml": f"<w:document {W}><w:body>{words('Top')}{body}{words('End')}<w:sectPr>{section}</w:sectPr></w:body></w:document>",
             "word/_rels/document.xml.rels": rels(links | {name: f"{name}.xml" for name in others})}
    for name, xml in others.items():
        files |= {f"word/{name}.xml": xml, f"word/_rels/{name}.xml.rels": rels(links)}
    return files


def deck(*slides: str, links: dict = {}) -> dict:
    files = {"ppt/presentation.xml": f'<p:presentation {P}><p:sldIdLst>' + "".join(
        f'<p:sldId r:id="s{k}"/>' for k in range(len(slides))) + "</p:sldIdLst></p:presentation>",
        "ppt/_rels/presentation.xml.rels": rels({f"s{k}": f"slides/slide{k}.xml" for k in range(len(slides))})}
    for k, inner in enumerate(slides):
        files |= {f"ppt/slides/slide{k}.xml": f"<p:sld {P}><p:cSld><p:spTree>{inner}</p:spTree></p:cSld></p:sld>",
                  f"ppt/slides/_rels/slide{k}.xml.rels": rels(links)}
    return files


def frame(key: str) -> str:
    return f'<p:graphicFrame><a:graphic><a:graphicData uri="{D}"><dgm:relIds r:dm="{key}"/></a:graphicData></a:graphic></p:graphicFrame>'


def shape(text: str) -> str:
    return f"<p:sp><p:txBody>{para(text)}</p:txBody></p:sp>"


def alternate(choice: str) -> str:
    return (f'<mc:AlternateContent><mc:Choice Requires="x">{choice}</mc:Choice><mc:Fallback><p:pic/></mc:Fallback>'
            "</mc:AlternateContent>")


ONE = {"one": "../diagrams/data1.xml"}          # the link of a slide to its diagram


# ------------------------------------------------------------------------------------------------ the grid
def note(kind: str, inner: str) -> str:
    return f'<w:{kind}s {W}><w:{kind} w:id="1">{inner}</w:{kind}></w:{kind}s>'


def mark(kind: str) -> str:
    return f'<w:p><w:r><w:t>See</w:t></w:r><w:r><w:{kind}Reference w:id="1"/></w:r></w:p>'


def twice(at) -> str:
    return f"<w:p>{run(at)}{run('<w:t>Between</w:t>')}{run(at)}</w:p>"


# a place in a file: a function of the drawing (and of a second diagram's) -> the file's parts without their diagrams
WORD_PLACES = {
    "paragraph": lambda d, e, links: word(f"<w:p>{run('<w:t>Before</w:t>')}{run(d)}{run('<w:t>After</w:t>')}</w:p>", links),
    "text box": lambda d, e, links: word(f"<w:p>{run(f'<w:drawing><w:txbxContent><w:p>{run(d)}</w:p></w:txbxContent></w:drawing>')}</w:p>", links),
    "table cell": lambda d, e, links: word(f"<w:tbl><w:tr><w:tc><w:p>{run(d)}</w:p></w:tc><w:tc>{words('Beside')}</w:tc></w:tr></w:tbl>", links),
    "group": lambda d, e, links: word(f"<w:p>{run(f'<w:drawing><w:wgp>{d}{e}</w:wgp></w:drawing>')}</w:p>", links),
    "header": lambda d, e, links: word("", links, header1=f"<w:hdr {W}><w:p>{run(d)}</w:p></w:hdr>"),
    "footer": lambda d, e, links: word("", links, footer1=f"<w:ftr {W}><w:p>{run(d)}</w:p></w:ftr>"),
    "footnote": lambda d, e, links: word(mark("footnote"), links, footnotes=note("footnote", f"<w:p>{run(d)}</w:p>")),
    "comment": lambda d, e, links: word(mark("comment"), links, comments=note("comment", f"<w:p>{run(d)}</w:p>")),
    "tracked deletion": lambda d, e, links: word(f"<w:p><w:del>{run(d)}</w:del></w:p>", links),
    "alternate": lambda d, e, links: word(f"<w:p>{run(f'<mc:AlternateContent><mc:Choice>{d}</mc:Choice><mc:Fallback><w:pict/></mc:Fallback></mc:AlternateContent>')}</w:p>", links),
    "two diagrams": lambda d, e, links: word(f"<w:p>{run(d)}{run(e)}</w:p>", links),
    "one part twice": lambda d, e, links: word(twice(d), links),
}
SLIDE_PLACES = {
    "slide": lambda d, e, links: deck(shape("Before") + d + shape("After"), links=links),
    "group": lambda d, e, links: deck(f"<p:grpSp><p:grpSp>{d}</p:grpSp>{e}</p:grpSp>", links=links),
    "alternate": lambda d, e, links: deck(alternate(d), links=links),
    "two diagrams": lambda d, e, links: deck(d + e, links=links),
    "one part twice": lambda d, e, links: deck(d + shape("Between") + d, links=links),
    "two slides": lambda d, e, links: deck(d, d, links=links),
}

# a diagram: its data part and the paragraphs it must read as
SYMBOL = '<a:latin typeface="Symbol"/>'
WINGDINGS = '<a:sym typeface="Wingdings"/>'
DIAGRAMS = {
    "flat": (chart("Pilot", "Launch"), ["Pilot", "Launch"]),
    "levels against file order": (model(
        [point("c", "Clerk"), point("b", "Buyer"), point("a", "Chief"), point("d", "Helper", "asst")],
        [link("a", "c", 1), link("0", "a"), link("b", "d"), link("a", "b", 0), link("a", "0", 0, "presOf")]),
        ["Chief", "  Buyer", "    Helper", "  Clerk"]),
    "text on connections": (model(
        [point("1", "From"), point("2", "To"), point("p", "under", "parTrans"), point("s", "then", "sibTrans"), point("x", kind="pres")],
        [link("0", "1", 0, more='parTransId="p" sibTransId="s"'), link("0", "2", 1)]), ["under", "From", "then", "To"]),
    "soft break": (chart("Two\nlines", "Next"), ["Two\nlines", "Next"]),
    "Symbol": (chart("50 mg", fonts=SYMBOL), ["50 μγ"]),
    "Wingdings": (chart("go \uf0e0", fonts=WINGDINGS), ["go →"]),
    "unconnected": (model([point("1", "Kept"), point("2", "Loose")], [link("0", "1")]), ["Kept", "Loose"]),
}
VARIANTS = ("as saved", "strict", "renamed, absolute")


def native(paragraphs: list, slide: bool) -> str:
    """The same paragraphs written as a slide or Word itself writes them, which is what the diagram must read as."""
    if slide:
        return "".join(para(t) for t in paragraphs)
    return "".join('<w:p><w:r>' + "<w:br/>".join(f'<w:t xml:space="preserve">{html.escape(s)}</w:t>' for s in t.split("\n")) + "</w:r></w:p>"
                   for t in paragraphs)


def cases():
    for slide, places in ((False, WORD_PLACES), (True, SLIDE_PLACES)):
        for place in places:
            for diagram in DIAGRAMS:
                for variant in VARIANTS:
                    yield slide, place, diagram, variant


def check(slide: bool, place: str, diagram: str, variant: str) -> tuple[str, str]:
    """(what the file with the diagram reads as, what it must)."""
    build = (SLIDE_PLACES if slide else WORD_PLACES)[place]
    data, paragraphs = DIAGRAMS[diagram]
    folder = "ppt" if slide else "word"
    names = ("odd/Art_7", "odd/Art_8") if variant == "renamed, absolute" else ("diagrams/data1", "diagrams/data2")
    to = f"/{folder}/" if variant == "renamed, absolute" else "../" if slide else ""
    links = {key: f"{to}{name}.xml" for key, name in zip(("one", "two"), names)}
    draw = frame if slide else NODE.format
    files = build(draw("one"), draw("two"), links)
    files |= {f"{folder}/{names[0]}.xml": data, f"{folder}/{names[1]}.xml": chart("Second")}
    first, second = (native(p, slide) for p in (paragraphs, ["Second"]))
    plain = (f"<p:sp>{first}</p:sp>", f"<p:sp>{second}</p:sp>") if slide else (f"<w:x>{first}</w:x>", f"<w:x>{second}</w:x>")
    return read(files, variant == "strict"), read(build(*plain, {}), variant == "strict")


class SmartArt(unittest.TestCase):
    def test_grid(self):
        for case in cases():
            with self.subTest(case):
                got, want = check(*case)
                self.assertEqual(got, want)

    def test_order_and_levels(self):
        data = DIAGRAMS["levels against file order"][0]
        self.assertEqual(read(deck(frame("one"), links=ONE) | {"ppt/diagrams/data1.xml": data}),
                         "[slide 1]\nChief\n  Buyer\n    Helper\n  Clerk")
        files = word(f"<w:p>{run(NODE.format('one'))}</w:p>", {"one": "diagrams/data1.xml"})
        self.assertEqual(read(files | {"word/diagrams/data1.xml": data}), "Top\nChief\n  Buyer\n    Helper\n  Clerk\n\nEnd")

    def test_a_diagram_that_cannot_be_read_stops_nothing(self):
        good = {"two": "../diagrams/data2.xml"}
        files = deck(shape("Before") + frame("one") + frame("two"), links=good) | {"ppt/diagrams/data2.xml": chart("Second")}
        to = ONE["one"]
        for name, target, data in (("no such id", None, None), ("missing", to, None), ("damaged", to, "<dgm:dataModel"),
                                   ("external", to, chart("No")), ("outside", "../../../x.xml", None),
                                   ("the slide itself", "slide0.xml", None), ("empty", to, model([], [])),
                                   ("too large", to, chart("N" * 5000))):
            with self.subTest(name), mock.patch.object(documents, "MAX_PART_BYTES", 4000):
                own = rels(({"one": target} if target else {}) | good)
                if name == "external":
                    own = own.replace('Id="one"', 'Id="one" TargetMode="External"')
                case = files | {"ppt/slides/_rels/slide0.xml.rels": own} | ({"ppt/diagrams/data1.xml": data} if data else {})
                self.assertEqual(read(case), "[slide 1]\nBefore\nSecond")
        with self.subTest("no list of links"):
            self.assertEqual(read({k: v for k, v in files.items() if k != "ppt/slides/_rels/slide0.xml.rels"}), "[slide 1]\nBefore")

    def test_circles_and_depth(self):
        circle = model([point("1", "A"), point("2", "B")], [link("0", "1"), link("1", "2"), link("2", "1"), link("2", "0")])
        deep = model([point(str(k), f"n{k}") for k in range(1, 3000)], [link(str(k - 1), str(k)) for k in range(1, 3000)])
        self.assertEqual(read(deck(frame("one"), links=ONE) | {"ppt/diagrams/data1.xml": circle}), "[slide 1]\nA\n  B")
        lines = read(deck(frame("one"), links=ONE) | {"ppt/diagrams/data1.xml": deep}).split("\n")
        self.assertEqual((len(lines), lines[-1]), (3000, " " * 16 + "n2999"))

    def test_points_that_share_an_id_are_all_read(self):
        data = model([point("1", "First"), point("1", "Second"), point("2", "Third")], [link("0", "1"), link("0", "2", 1)])
        self.assertEqual(read(deck(frame("one"), links=ONE) | {"ppt/diagrams/data1.xml": data}), "[slide 1]\nFirst\nThird\nSecond")

    def test_diagrams_take_nothing_from_the_limits_of_the_text(self):
        body = f"<w:p>{run(NODE.format('one'))}</w:p>"
        for name, files, folder in (
                ("Word", word(body, {"one": "diagrams/data1.xml"}, header1=f"<w:hdr {W}>{words('Head')}</w:hdr>"), "word"),
                ("PowerPoint", deck(frame("one"), shape("Head"), links=ONE), "ppt")):
            files[f"{folder}/diagrams/data1.xml"] = chart("Art")
            text = [xml for part, xml in files.items() if "diagrams" not in part and "slides/_rels" not in part and "header1.xml.rels" not in part]
            with self.subTest(name), mock.patch.object(documents, "MAX_OFFICE_PARTS", len(text)), \
                    mock.patch.object(documents, "MAX_OFFICE_BYTES", sum(len(xml.encode()) for xml in text)):
                self.assertRegex(read(files), "(?s)Art.*Head|Head.*Art")
        for size, shown in ((8 << 20, True), ((8 << 20) + 1, False)):            # with the list of links
            links = files["ppt/slides/_rels/slide0.xml.rels"]
            data = chart("Art")
            files["ppt/diagrams/data1.xml"] = data + " " * (size - len(data) - len(links))
            with self.subTest(size=size):
                self.assertEqual("Art" in read(files), shown)

    def test_no_diagram_no_further_part(self):
        with mock.patch.object(documents, "_xml", wraps=documents._xml) as opened:
            self.assertEqual(read(deck(shape("Only"))), "[slide 1]\nOnly")
        self.assertEqual(opened.call_count, 3)                            # the list of slides, its links and the slide

    def test_a_list_number_stays_with_its_paragraph(self):
        settings = '<w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
        lists = (f'<w:numbering {W}><w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
                 '<w:lvlText w:val="%1."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')
        body = f"<w:p>{settings}{run(NODE.format('one'))}{run('<w:t>Steps</w:t>')}</w:p>"
        files = word(body, {"one": "diagrams/data1.xml"}, numbering=lists) | {"word/diagrams/data1.xml": chart("Art")}
        self.assertEqual(read(files), "Top\nArt\n1. Steps\nEnd")
        styles = f'<w:styles {W}><w:style w:type="paragraph" w:default="1" w:styleId="N">{settings}</w:style></w:styles>'
        files |= word(body, {"one": "diagrams/data1.xml"}, numbering=lists, styles=styles)
        self.assertEqual(read(files), "1. Top\nArt\n2. Steps\n3. End")          # every paragraph in a list, by the default style

    def test_excel_drawings_stay_out(self):
        s = f'xmlns="{MAIN}spreadsheetml/2006/main" {R}'
        files = {"xl/workbook.xml": f'<workbook {s}><sheets><sheet name="A" r:id="s"/></sheets></workbook>',
                 "xl/_rels/workbook.xml.rels": rels({"s": "sheet.xml"}),
                 "xl/sheet.xml": f'<worksheet {s}><sheetData><row><c><v>1</v></c></row></sheetData><drawing r:id="d"/></worksheet>',
                 "xl/drawings/drawing1.xml": f"<x {DGM} {R}><dgm:relIds r:dm='one'/></x>", "xl/diagrams/data1.xml": chart("No")}
        self.assertEqual(documents._read_office(archive(files), "file", "xlsx", "xl/workbook.xml")[0], "[sheet A]\n1")


if __name__ == "__main__":
    unittest.main()
