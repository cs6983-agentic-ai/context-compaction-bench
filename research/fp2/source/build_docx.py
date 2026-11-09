"""Build FP2 .docx from markdown sources, using the FP1 .docx as the style template."""
import copy, re, sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FP1, OUT, HERE = sys.argv[1], sys.argv[2], sys.argv[3]
doc = docx.Document(FP1)
body = doc.element.body
P = doc.paragraphs
T = {k: copy.deepcopy(P[i]._p) for k, i in
     dict(title=0, authors=1, h2=4, body=5, bullet=10, sub=21, img=26, caption=27, ref=32).items()}
sect = body.find(qn('w:sectPr'))
for el in list(body):
    if el is not sect:
        body.remove(el)
try:
    doc.part.drop_rel('rIdArch')
except Exception:
    pass

def strip_runs(p):
    for el in list(p):
        if el.tag != qn('w:pPr'):
            p.remove(el)
    return p

def new_p(kind):
    p = strip_runs(copy.deepcopy(T[kind]))
    sect.addprevious(p)
    return docx.text.paragraph.Paragraph(p, doc._body)

TOKEN = re.compile(r'(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)')

def add_inline(par, text, size=None, color=None, bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        b, i, code = bold, False, False
        if part.startswith('**'):
            part, b = part[2:-2], True
        elif part.startswith('`'):
            part, code = part[1:-1], True
        elif part.startswith('*') and part.endswith('*') and len(part) > 2:
            part, i = part[1:-1], True
        r = par.add_run(part)
        r.bold = b or None
        r.italic = i or None
        if code:
            r.font.name = 'Courier New'
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn('w:hAnsi'), 'Courier New')
            r.font.size = Pt(9)
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)

def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement('w:tcBorders')
    for side, val in (('top', top), ('bottom', bottom)):
        if val:
            e = OxmlElement(f'w:{side}')
            e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(val)); e.set(qn('w:color'), '7f7f7f')
            b.append(e)
    tcPr.append(b)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), fill)
    tcPr.append(s)

def add_table(rows):
    hdr, data = rows[0], rows[1:]
    ncol = len(hdr)
    total = 9630  # text width in dxa (12240 - 1440 - 1170)
    widths = {3: [1500, 3200, 4930], 2: [2600, 7030], 4: [1300, 4400, 1300, 2630], 5: [1700, 1800, 1500, 2030, 2600]}[ncol]
    if ncol == 4:
        widths = [1250, 4880, 1150, 2350]
    tbl = doc.add_table(rows=len(rows), cols=ncol)
    sect.addprevious(tbl._tbl)
    tbl.autofit = False
    for ri, row in enumerate(rows):
        for ci, txt in enumerate(row):
            c = tbl.cell(ri, ci)
            c.width = docx.shared.Twips(widths[ci])
            p = c.paragraphs[0]
            pf = p.paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(2), Pt(2), 1.1
            p.alignment = 0
            add_inline(p, txt.strip(), size=8.5, bold=(ri == 0))
            if ri == 0:
                shade(c, 'EFEFEF'); set_cell_borders(c, top=8, bottom=8)
            elif ri == len(rows) - 1:
                set_cell_borders(c, bottom=8)
            else:
                set_cell_borders(c, bottom=2)
    # spacer after table
    sp = new_p('body'); sp.paragraph_format.space_after = Pt(2)

LAST = {'b': None}

def end_list():
    if LAST['b'] is not None:
        LAST['b'].paragraph_format.space_after = Pt(8)
        LAST['b'] = None

def render_md(path):
    lines = open(path, encoding='utf-8').read().splitlines()
    i, para = 0, []
    def flush():
        if para:
            end_list()
            p = new_p('body'); add_inline(p, ' '.join(para)); para.clear()
    while i < len(lines):
        ln = lines[i]
        if ln.startswith('## '):
            flush(); end_list(); p = new_p('h2'); add_inline(p, ln[3:])
        elif ln.startswith('### '):
            flush(); end_list(); p = new_p('sub'); add_inline(p, ln[4:], bold=True)
        elif re.match(r'^\s*- ', ln):
            flush()
            lvl = 1 if ln.startswith('  ') else 0
            p = new_p('bullet')
            pPr = p._p.pPr
            pPr.find(qn('w:numPr')).find(qn('w:ilvl')).set(qn('w:val'), str(lvl))
            ind = pPr.find(qn('w:ind'))
            ind.set(qn('w:left'), '1440' if lvl else '720')
            sp = pPr.find(qn('w:spacing')); sp.set(qn('w:before'), '40'); sp.set(qn('w:after'), '40')
            add_inline(p, ln.strip()[2:])
            LAST['b'] = p
        elif ln.startswith('|'):
            flush(); end_list()
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                cells = [c for c in lines[i].strip().strip('|').split('|')]
                if not re.match(r'^\s*:?-+:?\s*$', cells[0]):
                    rows.append(cells)
                i += 1
            add_table(rows); continue
        elif ln.strip() == '':
            flush()
        else:
            para.append(ln.strip())
        i += 1
    flush(); end_list()

# tighten body paragraph spacing slightly (FP1 default after=240)
from docx.oxml import parse_xml
_pPr = T['body'].find(qn('w:pPr'))
_sp = OxmlElement('w:spacing'); _sp.set(qn('w:after'), '150'); _pPr.insert(0, _sp)

# Title block
t = new_p('title')
r = t.add_run('FP2: Related Work and Method'); r.font.size = Pt(12)
r.add_break()
r2 = t.add_run('Group 3 - Mask or Summarize? How Context-Compaction Policies Change Late-Episode Actions in User-Facing Tool Agents')
r2.font.size = Pt(12)
a = new_p('authors')
add_inline(a, 'Subhiksha Muthukrishnan · Sai Karthikeyan Sura · Kushal Krishnappa · Sidhartha Yadav Vadlakonda', size=9.5, color='5f5f5f')

render_md(f'{HERE}/related_work.md')

# Method: insert the figure after section 2.3 heading content -> place figure right after the first method paragraph block
render_md(f'{HERE}/method_part1.md')
img = new_p('img')
img.add_run().add_picture(f'{HERE}/fig/arch2.png', width=Inches(6.5))
img.paragraph_format.keep_with_next = True  # keep figure and caption on the same page
cap = new_p('caption')
add_inline(cap, '**Figure 1.** System architecture. Only the context manager and its budget vary across conditions; each episode serves one customer whose account is preloaded at session start.', size=9, color='5f5f5f')
render_md(f'{HERE}/method_part2.md')

h = new_p('h2'); add_inline(h, 'References')
for ln in open(f'{HERE}/references.md', encoding='utf-8').read().splitlines():
    if ln.strip():
        p = new_p('ref'); add_inline(p, ln.strip(), size=9)
        p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(3)

doc.core_properties.title = 'FP2: Related Work and Method — Group 3'
doc.save(OUT)
print('saved', OUT)
