"""Transcripts as Word documents, which Google Docs opens too.

What the program needs to open one again just as it was (times, first hearings) is kept
inside the file, out of sight. If the document was changed in Word or Google Docs since,
the changed words are what opens.
"""
import datetime as dt
import difflib
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
OURS = "urn:church-captions:1"
KINDS = ("Service", "Devotions", "Sunday school", "Meeting")
MONTHS = ("January February March April May June July August September October November "
          "December").split()

TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/customXml/itemProps1.xml" ContentType="application/vnd.openxmlformats-officedocument.customXmlProperties+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>"""
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_P = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
RELS = (_P + f'<Relationship Id="rId1" Type="{_R}/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/'
        'relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>')
DOC_RELS = (_P + f'<Relationship Id="rId1" Type="{_R}/styles" Target="styles.xml"/>'
            f'<Relationship Id="rId2" Type="{_R}/customXml" Target="../customXml/item1.xml"/>'
            '</Relationships>')
ITEM_RELS = (_P + f'<Relationship Id="rId1" Type="{_R}/customXmlProps" '
             'Target="itemProps1.xml"/></Relationships>')
ITEM_PROPS = ('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n<ds:datastoreItem '
              'ds:itemID="{6B1C2C1E-53C4-4F0B-9E59-0C1B5A7D1E11}" xmlns:ds="http://schemas.'
              'openxmlformats.org/officeDocument/2006/customXml"><ds:schemaRefs><ds:schemaRef '
              f'ds:uri="{OURS}"/></ds:schemaRefs></ds:datastoreItem>')


def _styles(font):
    f = escape(font, {'"': "&quot;"})

    def style(name, title, size, extra="", para="", after=0):
        return (f'<w:style w:type="paragraph" w:styleId="{name}"><w:name w:val="{title}"/>'
                f'<w:basedOn w:val="Normal"/><w:qFormat/><w:pPr>{para}<w:spacing w:after="{after}"/>'
                f'</w:pPr><w:rPr>{extra}<w:sz w:val="{size}"/></w:rPr></w:style>')
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:styles xmlns:w="{W}">'
            f'<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{f}" w:hAnsi="{f}" '
            f'w:eastAsia="{f}" w:cs="{f}"/><w:sz w:val="24"/><w:lang w:val="en-US"/></w:rPr>'
            '</w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="200" w:line="320" '
            'w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name '
            'w:val="Normal"/><w:qFormat/></w:style>'
            + style("Title", "Title", 44, "<w:b/>", "<w:keepNext/>", 40)
            + style("Subtitle", "Subtitle", 26, '<w:color w:val="595959"/>', "<w:keepNext/>", 40)
            + style("Song", "Song", 24, "<w:i/>", '<w:jc w:val="center"/>', 200)
            + "</w:styles>")


def _para(text, style="", rule=False):
    line = ('<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="10" w:color="BFBFBF"/></w:pBdr>'
            '<w:spacing w:after="280"/>') if rule else ""
    p = f'<w:pPr>{f"<w:pStyle w:val={chr(34)}{style}{chr(34)}/>" if style else ""}{line}</w:pPr>'
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", text)
    return (f'<w:p>{p}<w:r><w:t xml:space="preserve">'
            + escape(clean).replace("\n", '</w:t><w:br/><w:t xml:space="preserve">')
            + "</w:t></w:r></w:p>")


def clock(at):
    try:
        t = dt.datetime.strptime(at, "%H:%M:%S")
    except ValueError:
        return ""
    return f"{t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"


def paragraphs(lines):
    """The lines joined the way they are on screen: [(text, [lines in it])]."""
    out = []
    for ln in lines:
        if not ln["text"]:
            continue
        if ln["gap"] == "\n" or not out:
            out.append([ln["text"], [ln]])
        else:
            out[-1][0] += (ln["gap"] or " ") + ln["text"]
            out[-1][1].append(ln)
    return out


def build(title, date, speaker, lines, kind="", began=None, font="Calibri"):
    """A transcript as the bytes of a .docx file."""
    said = [ln for ln in lines if ln["text"]]
    times = [clock(said[0]["at"]), clock(said[-1]["at"])] if said else []
    when = date + (f", {times[0]} to {times[1]}" if len(times) == 2 and all(times) else "")
    body = [_para(title, "Title"), _para(when, "Subtitle"),
            _para(f"Speaking: {speaker or 'not given'}", "Subtitle", rule=True)]
    for text, _ in paragraphs(lines):
        body.append(_para(text, "Song" if text.startswith("\u266a") else ""))
    keep = dict(kind=kind, speaker=speaker, began=began.isoformat() if began else "",
                lines=[[ln["at"], ln["gap"], ln["text"], ln["heard"], ln.get("by", "")]
                       for ln in lines])
    return _pack(title, body, font, json.dumps(keep, ensure_ascii=True))


def notes(title, items):
    """A plain document of (heading, text) pairs, such as the corrections."""
    body = [_para(title, "Title")]
    for text in items:
        body.append(_para(text))
    return _pack(title, body, "Calibri", "")


def _pack(title, body, font, data):
    doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document xmlns:w="{W}">'
           f'<w:body>{"".join(body)}<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar '
           'w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" '
           'w:footer="720" w:gutter="0"/></w:sectPr></w:body></w:document>')
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<cp:coreProperties '
            'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>' + escape(title)
            + "</dc:title><dc:creator>Church Captions</dc:creator></cp:coreProperties>")
    item = f'<?xml version="1.0" encoding="UTF-8"?>\n<captions xmlns="{OURS}">{escape(data)}</captions>'
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in (("[Content_Types].xml", TYPES), ("_rels/.rels", RELS),
                           ("word/document.xml", doc), ("word/styles.xml", _styles(font)),
                           ("word/_rels/document.xml.rels", DOC_RELS),
                           ("docProps/core.xml", core), ("customXml/item1.xml", item),
                           ("customXml/itemProps1.xml", ITEM_PROPS),
                           ("customXml/_rels/item1.xml.rels", ITEM_RELS)):
            z.writestr(name, text)
    return f.getvalue()


def _texts(z):
    """Every paragraph of a document."""
    raw = z.read("word/document.xml")
    if b"<!DOCTYPE" in raw[:2000] or b"<!ENTITY" in raw:
        raise ValueError("This isn't a transcript.")
    out = []
    for p in ET.fromstring(raw).iter(f"{{{W}}}p"):
        s = ""
        for e in p.iter():
            if e.tag == f"{{{W}}}t":
                s += e.text or ""
            elif e.tag == f"{{{W}}}tab":
                s += " "
            elif e.tag == f"{{{W}}}br":
                s += "\n"
        out.append(s)
    return out


def _head(texts):
    """Read the lines at the top. Returns (how many there are, details)."""
    info, n = dict(kind="Service", speaker="", began=None), 0
    for i, t in enumerate(texts[:8]):
        t = " ".join(t.split())
        m = re.match(rf"({'|'.join(MONTHS)}) (\d+), (\d{{4}})(?:, (\d+):(\d\d) ([AP])M)?", t)
        if m:
            h = int(m[4]) % 12 + (12 if m[6] == "P" else 0) if m[4] else 0
            try:
                info["began"] = dt.datetime(int(m[3]), MONTHS.index(m[1]) + 1, int(m[2]), h,
                                            int(m[5] or 0))
            except ValueError:
                pass
            n = i + 1
        elif re.match(r"(Speaking|Preaching): ", t):
            who = t.split(": ", 1)[1]
            info["speaker"] = "" if who in ("not given", "not set") else who
            n = i + 1
            break
        elif i == 0 and re.match(r"\w+day (morning|afternoon|evening)\b", t):
            info["kind"] = next((k for k in KINDS if t.lower().endswith(k.lower())), "Service")
            n = 1
    return n, info


def _line(text, gap, at=""):
    return dict(at=at, gap=gap, text=text, heard=text, by="")


def read(path):
    """Open a transcript. Returns dict(kind, speaker, began, lines)."""
    if str(path).lower().endswith(".txt"):
        return read_text(path.read_text(encoding="utf-8-sig", errors="replace"), path.stem)
    try:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > 80_000_000:
                raise ValueError("That file is too big to be a transcript.")
            texts = _texts(z)
            kept = {}
            for name in z.namelist():
                if re.fullmatch(r"customXml/item\d+\.xml", name):
                    raw = z.read(name)
                    if OURS.encode() in raw and b"<!ENTITY" not in raw:
                        kept = json.loads(ET.fromstring(raw).text or "{}")
    except (zipfile.BadZipFile, KeyError, ET.ParseError):
        raise ValueError("That file can't be opened. Pick a .docx transcript.") from None
    n, info = _head(texts)
    now = [" ".join(t.split()) for t in texts[n:]]
    now = [t for t in now if t]
    was = []
    if kept:
        lines = [dict(zip(("at", "gap", "text", "heard", "by"), x)) for x in kept["lines"]]
        was = paragraphs(lines)
        info.update(began=dt.datetime.fromisoformat(kept["began"]) if kept["began"]
                    else info["began"])
        if [" ".join(t.split()) for t, _ in was] == now:
            return dict(info, lines=lines)     # untouched: exactly as it was
    # Changed somewhere else: keep the paragraphs that are the same, take the others as text.
    out, old = [], [" ".join(t.split()) for t, _ in was]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, now, False).get_opcodes():
        if op == "equal":
            for i in range(i1, i2):
                out += [dict(ln) for ln in was[i][1]]
        else:
            for j in range(j1, j2):
                i = i1 + j - j1
                out.append(_line(now[j], "\n", was[i][1][0]["at"] if i < i2 else ""))
    if out:
        out[0]["gap"] = ""
    return dict(info, lines=out)


def read_text(raw, stem=""):
    """The older text files."""
    texts = raw.replace("\r\n", "\n").split("\n")
    n, info = _head(texts)
    lines, empty = [], False
    for t in texts[n:]:
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] ?(.*)", t)
        if m and m[2].strip():
            lines.append(_line(m[2].strip(), "" if not lines else "\n" if empty else " ", m[1]))
            empty = False
        elif not t.strip():
            empty = True
        elif lines:
            lines[-1]["text"] += " " + t.strip()
            lines[-1]["heard"] = lines[-1]["text"]
    m = re.match(r"(\d{4}-\d\d-\d\d)(?: (\d{6})\b)?", stem)
    if m:
        t = m[2] or (lines[0]["at"].replace(":", "") if lines else "000000")
        try:
            info["began"] = dt.datetime.strptime(m[1] + t, "%Y-%m-%d%H%M%S")
        except ValueError:
            pass
    return dict(info, lines=lines)
