"""Build shareable prediction-report artifacts from the consolidated manuscript.

Reads article/ai_circularity_article.tex and produces, with pandoc:
  AI_Bubble_Burst_Prediction_Report.docx  (styles inherited from the
      technical-report .docx so both reports look like siblings;
      refreshable TOC field, one part per page, page numbers, H1 parts
      with H2 sections underneath)
  prediction.html  (standalone, embedded figures, MathJax, part-grouped
      clickable TOC, part banners, collapsible appendices, back-to-top
      links, dashboard-echo stylesheet)

One preprocessing step the .tex needs for pandoc: natbib \\citet/\\citep
commands are rewritten to literal APA author-date strings derived from the
paper's own bibliography (no external .bib), so citations survive in both
outputs. Section labels/refs, tables, and figures pass through natively.
python-docx demotes pandoc's Heading 3 sections to Heading 2 (parts stay H1).
BeautifulSoup reorganizes the HTML DOM (heading levels, grouped TOC,
appendix <details>, part banners).

Requires: pandoc>=3, python-docx, beautifulsoup4.
Run: python3 build_prediction_artifacts.py
"""
import os
import re
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(ROOT, "article", "ai_circularity_article.tex")
REFDOC = os.path.join(ROOT, "AI_Ecosystem_Game_Theory_Technical_Report.docx")
OUT_DOCX = os.path.join(ROOT, "AI_Bubble_Burst_Prediction_Report.docx")
OUT_HTML = os.path.join(ROOT, "prediction.html")

CSS = """html{scroll-behavior:smooth;background:linear-gradient(180deg,#E2E8F0 0%,#EEF2F6 360px)}
body{font-family:"Palatino Linotype","Book Antiqua",Palatino,"URW Palladio L",Georgia,serif;max-width:1040px;margin:28px auto 48px;padding:48px 56px;color:#0F172A;font-size:17px;line-height:1.72;background:#FFFFFF;border:1px solid #CBD5E1;border-top:6px solid #0F172A;border-radius:14px;box-shadow:0 14px 38px rgba(15,23,42,.08),0 2px 8px rgba(15,23,42,.04);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
header#title-block-header,header{text-align:center;border-bottom:2px solid #0F172A;margin-bottom:28px;padding-bottom:20px}
header h1.title{font-family:"Palatino Linotype","Book Antiqua",Palatino,Georgia,serif;font-size:30px;font-weight:700;line-height:1.25;letter-spacing:-.2px;margin:0 0 12px;color:#0B132B;border-bottom:none;padding-bottom:0}
header p.author,header p.date{font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:4px 0;color:#334155;font-size:14px;letter-spacing:.02em}
div.abstract{background:#F8FAFC;border-top:2px solid #0F172A;border-bottom:2px solid #0F172A;padding:18px 26px;margin:22px 0 30px;font-size:15.5px;line-height:1.66}
div.abstract .abstract-title{font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-weight:700;font-size:13px;letter-spacing:.1em;text-transform:uppercase;text-align:center;color:#0B132B;margin:0 0 10px}
#TOC{font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:linear-gradient(180deg,#FFFFFF 0%,#F8FAFC 100%);border:1px solid #CBD5E1;border-left:4px solid #0057B8;border-radius:10px;padding:18px 24px;box-shadow:0 4px 14px rgba(15,23,42,.05);margin-bottom:32px}
.toc-title{font-weight:700;font-size:13px;text-transform:uppercase;letter-spacing:.09em;margin:0 0 12px;color:#0B132B}
.toc-groups{columns:2;column-gap:36px}.toc-group{break-inside:avoid;margin-bottom:10px}
.toc-part{font-weight:700;margin:0 0 4px;font-size:14px}
.toc-group ul{margin:2px 0 6px 18px;padding:0}.toc-group li{margin:4px 0;font-size:13.5px;line-height:1.45}
h1.part{font-family:"Palatino Linotype","Book Antiqua",Palatino,Georgia,serif;color:#fff;background:linear-gradient(135deg,#0B132B 0%,#14425F 65%,#0057B8 100%);padding:14px 20px;border-radius:10px;font-size:22px;box-shadow:0 4px 12px rgba(15,23,42,.15)}
.part-eyebrow{font-family:"Inter",-apple-system,sans-serif;display:block;font-size:11px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#7DD3FC;margin-bottom:4px}
h1:not(.part){color:#0B132B;border-bottom:2px solid #0F172A;padding-bottom:6px}
h2{font-family:"Palatino Linotype","Book Antiqua",Palatino,Georgia,serif;color:#0B132B;font-size:22px;font-weight:700;margin-top:38px;margin-bottom:12px;padding-bottom:6px;border-bottom:1.5px solid #CBD5E1}
h3{font-family:"Palatino Linotype","Book Antiqua",Palatino,Georgia,serif;color:#14425F;font-size:18px;font-weight:700;margin-top:26px;margin-bottom:8px}
h4{font-family:"Inter",-apple-system,sans-serif;color:#1E293B;font-size:15px;font-weight:700;margin-top:20px}
p{margin:0 0 14px}
ul,ol{margin:0 0 16px;padding-left:26px}li{margin-bottom:5px}
details.appendix{background:#F8FAFC;border:1px solid #CBD5E1;border-radius:10px;padding:14px 20px;margin:20px 0;box-shadow:0 2px 8px rgba(15,23,42,.04)}
details.appendix summary{cursor:pointer;font-weight:700;color:#0B132B}
details.appendix summary h2{display:inline;font-size:19px;margin:0;border-bottom:none}
.totop{font-family:"Inter",-apple-system,sans-serif;text-align:right;font-size:12.5px;font-weight:600;margin:12px 0 0}
.totop a{display:inline-block;padding:4px 10px;background:#F1F5F9;border:1px solid #CBD5E1;border-radius:999px;color:#0F172A}
.totop a:hover{background:#E2E8F0;text-decoration:none}
img{max-width:100%!important;height:auto!important}
figure{background:linear-gradient(180deg,#FFFFFF 0%,#FAFCFF 100%);border:1px solid #CBD5E1;border-radius:12px;padding:18px 20px 14px;box-shadow:0 6px 20px rgba(15,23,42,.06);margin:26px 0;text-align:center;transition:box-shadow .18s,border-color .18s}
figure:hover{border-color:#0057B8;box-shadow:0 10px 26px rgba(0,87,184,.12)}
figure img{max-width:100%;height:auto;border-radius:6px;cursor:zoom-in}
figcaption{font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:13px;color:#334155;margin-top:12px;padding-top:10px;border-top:1px solid #E2E8F0;text-align:left;line-height:1.55}
table{font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;border-collapse:collapse;width:100%;margin:22px 0;font-size:13.5px;background:#FFFFFF;font-variant-numeric:tabular-nums;border-top:2px solid #0F172A;border-bottom:2px solid #0F172A}
th,td{border:none;border-bottom:1px solid #E2E8F0;padding:9px 12px;text-align:left;vertical-align:top}
thead th,tr.header th,th{background:#F4F7FB;color:#0B132B;font-weight:700;font-size:12.5px;letter-spacing:.02em;border-bottom:1.5px solid #0F172A}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#F4F7FB}
caption{font-family:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-weight:700;color:#0B132B;margin-bottom:8px;text-align:left;font-size:13.5px;line-height:1.45}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#F1F5F9;border:1px solid #E2E8F0;color:#0F172A;padding:1px 6px;border-radius:4px;font-size:.86em}
a{color:#14425F;text-decoration:none;border-bottom:1px solid rgba(20,66,95,.25)}
a:hover{color:#0057B8;border-bottom-color:#0057B8}
#TOC a,.totop a{border-bottom:none}
blockquote{border-left:4px solid #0057B8;background:#F4F7FB;margin:18px 0;padding:12px 18px;border-radius:0 8px 8px 0;color:#1E293B}
#refs div,#bibliography li{padding-left:1.6em;text-indent:-1.6em;margin-bottom:8px;font-size:15.5px;line-height:1.6}
#fig-lightbox{position:fixed;inset:0;background:rgba(11,19,43,.88);backdrop-filter:blur(4px);display:none;align-items:center;justify-content:center;z-index:999;padding:24px;cursor:zoom-out}
#fig-lightbox.open{display:flex}
#fig-lightbox .lb-inner{max-width:95vw;max-height:92vh;display:flex;flex-direction:column;align-items:center}
#fig-lightbox img{max-width:94vw!important;max-height:84vh!important;background:#fff;padding:10px;border-radius:10px;box-shadow:0 16px 48px rgba(0,0,0,.5)}
#fig-lightbox .lb-cap{font-family:"Inter",-apple-system,sans-serif;color:#E2E8F0;font-size:13px;margin-top:10px;max-width:860px;text-align:center;line-height:1.5}
@media (max-width:760px){body{margin:0;border-radius:0;padding:22px 18px;font-size:16px}.toc-groups{columns:1}}
@media print{html,body{background:#fff;margin:0;padding:0;border:none;box-shadow:none}#TOC{columns:1;box-shadow:none}#fig-lightbox,.totop{display:none!important}figure,table{box-shadow:none;break-inside:avoid}}
"""


def _norm_author(author: str) -> str:
    a = author.strip()
    a = re.sub(r"et([ ~])al\b\.?", r"et\1al.", a)
    return a.replace("et al..", "et al.").replace("et~al..", "et~al.")


def apa_short(optional_label):
    """'Agrawal et al.(2019)' -> 'Agrawal et al. (2019)'."""
    m = re.match(r"(.*?)\s*\((\d{4}[a-z]?)\)(.*)$", optional_label.strip(), flags=re.DOTALL)
    if not m:
        return _norm_author(optional_label)
    suffix = m.group(3).strip()
    base = f"{_norm_author(m.group(1))} ({m.group(2)})"
    return f"{base} {suffix}".strip() if suffix else base


def apa_paren(optional_label):
    """'Agrawal et al.(2019)' -> 'Agrawal et al., 2019' (for inside parentheses)."""
    m = re.match(r"(.*?)\s*\((\d{4}[a-z]?)\)(.*)$", optional_label.strip(), flags=re.DOTALL)
    if not m:
        return _norm_author(optional_label)
    suffix = m.group(3).strip()
    base = f"{_norm_author(m.group(1))}, {m.group(2)}"
    return f"{base} {suffix}".strip() if suffix else base


def rewrite_citations(src):
    keys = {}
    paren_keys = {}

    def bib(m):
        opt, key = m.group(1), m.group(2).strip()
        keys[key] = apa_short(opt)
        paren_keys[key] = apa_paren(opt)
        return m.group(0)
    src = re.sub(r"\\bibitem\[(.*?)\]\{(.*?)\}", bib, src, flags=re.DOTALL)

    unresolved = []

    def _lookup(k, table):
        if k not in table:
            unresolved.append(k)
            return k
        return table[k]

    def _sub_citet(m):
        post, body = m.group(1), m.group(2)
        parts = [_lookup(k.strip(), keys) for k in body.split(",") if k.strip()]
        out = "; ".join(parts)
        if post and post.strip():
            out = re.sub(r"\)$", f", {post.strip()})", out)
        return out

    def _sub_citep(m):
        opt1, opt2, body = m.group(1), m.group(2), m.group(3)
        pre = opt1.strip() if (opt1 is not None and opt2 is not None) else ""
        post = (opt2 if opt2 is not None else (opt1 or "")).strip()
        parts = [_lookup(k.strip(), paren_keys) for k in body.split(",") if k.strip()]
        inner = "; ".join(parts)
        if pre:
            inner = f"{pre} {inner}"
        if post:
            inner = f"{inner}, {post}"
        return f"({inner})"

    src = re.sub(r"\\citet(?:\[([^\]]*)\])?\{([^}]*)\}", _sub_citet, src)
    src = re.sub(r"\\cite(?:p|alp)?(?:\[([^\]]*)\])?(?:\[([^\]]*)\])?\{([^}]*)\}",
                 _sub_citep, src)
    if unresolved:
        print(f"WARNING: unresolved citation keys: {sorted(set(unresolved))}")
    return src, keys


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return r


def organize_docx(path, has_parts):
    """Normalize heading levels, page break before each part, page numbers.

    With \\parts: H3 sections -> H2, parts stay H1 with page breaks.
    Without (flat article layout): H1 sections -> H2, H2 subsections -> H3.
    """
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc = docx.Document(path)
    n_demoted = 0
    if has_parts:
        for p in doc.paragraphs:
            if p.style.name == "Heading 3":
                p.style = doc.styles["Heading 2"]
                n_demoted += 1
    else:
        # Demote bottom-up so Heading 1->2 doesn't collide with original Heading 2->3.
        for p in doc.paragraphs:
            if p.style.name == "Heading 3":
                p.style = doc.styles["Heading 4"]
                n_demoted += 1
            elif p.style.name == "Heading 2":
                p.style = doc.styles["Heading 3"]
                n_demoted += 1
            elif p.style.name == "Heading 1":
                p.style = doc.styles["Heading 2"]
                n_demoted += 1
    n_breaks = 0
    for p in doc.paragraphs:
        if has_parts and p.style.name == "Heading 1":
            pb = p.insert_paragraph_before()
            pb.add_run().add_break(WD_BREAK.PAGE)
            n_breaks += 1
    for tbl in doc.tables:
        if not tbl.rows:
            continue
        for r_idx, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            if trPr.find(qn("w:cantSplit")) is None:
                trPr.append(OxmlElement("w:cantSplit"))
            if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
                trPr.append(OxmlElement("w:tblHeader"))
            bg = "E8EEF3" if r_idx == 0 else ("F9FBFC" if r_idx % 2 == 0 else None)
            for cell in row.cells:
                if bg:
                    tcPr = cell._tc.get_or_add_tcPr()
                    for old in tcPr.findall(qn("w:shd")):
                        tcPr.remove(old)
                    shd = OxmlElement("w:shd")
                    shd.set(qn("w:val"), "clear")
                    shd.set(qn("w:color"), "auto")
                    shd.set(qn("w:fill"), bg)
                    tcPr.append(shd)
                if r_idx == 0:
                    for cp in cell.paragraphs:
                        for cr in cp.runs:
                            cr.bold = True
    for sect in doc.sections:
        footer = sect.footer
        footer.is_linked_to_previous = False
        fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        for tag, text in (("begin", None), (None, " PAGE "), ("separate", None), ("end", None)):
            el = OxmlElement("w:fldChar" if text is None else "w:instrText")
            if text is None:
                el.set(qn("w:fldCharType"), tag)
            else:
                el.set(qn("xml:space"), "preserve")
                el.text = text
            r._r.append(el)
    doc.save(path)
    print(f"docx organized: {n_demoted} headings adjusted, "
          f"{n_breaks} part page-breaks, page-number footer added")


def organize_html(path):
    """Fix heading levels, part banners, grouped TOC, appendix details."""
    from bs4 import BeautifulSoup
    with open(path, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    romans = ["I", "II", "III", "IV", "V", "VI", "VII"]
    parts = [h for h in soup.find_all("h1")
             if (h.get("id") or "").startswith("part:")]
    flat = not parts
    if flat:
        # No parts: pandoc emits sections as h1, subsections as h2, subsubsections as h3.
        # Demote bottom-up so nesting is preserved cleanly (h3->h4, h2->h3, h1->h2).
        for h in soup.find_all("h3"):
            h.name = "h4"
        for h in soup.find_all("h2"):
            h.name = "h3"
        for h in soup.find_all("h1"):
            if "title" not in h.get("class", []):
                h.name = "h2"
    else:
        for h in soup.find_all("h3"):
            h.name = "h2"

    def own_text(h):
        return " ".join(t.strip() for t in h.find_all(string=True, recursive=False)
                        if t.strip())

    for i, h in enumerate(parts):
        h["class"] = list(h.get("class", [])) + ["part"]
        eye = soup.new_tag("span", **{"class": "part-eyebrow"})
        eye.string = f"Part {romans[i]}" if i < len(romans) else f"Part {i + 1}"
        h.insert(0, eye)

    toc = soup.find("nav", id="TOC")
    n_links = 0
    if toc is not None:
        toc.clear()
        title = soup.new_tag("p", **{"class": "toc-title"})
        title.string = "Contents"
        toc.append(title)
        groups = soup.new_tag("div", **{"class": "toc-groups"})
        toc.append(groups)
        if not parts:
            g = soup.new_tag("div", **{"class": "toc-group"})
            groups.append(g)
            ul = soup.new_tag("ul")
            g.append(ul)
            for sib in soup.find_all("h2"):
                if sib.get("id"):
                    li = soup.new_tag("li")
                    sa = soup.new_tag("a", href="#" + sib["id"])
                    sa.string = own_text(sib) or sib.get_text(strip=True)
                    li.append(sa)
                    ul.append(li)
                    n_links += 1
        for h in parts:
            g = soup.new_tag("div", **{"class": "toc-group"})
            groups.append(g)
            pp = soup.new_tag("p", **{"class": "toc-part"})
            a = soup.new_tag("a", href="#" + h["id"])
            a.string = own_text(h) or h.get_text(strip=True)
            pp.append(a)
            g.append(pp)
            ul = soup.new_tag("ul")
            g.append(ul)
            sib = h.next_sibling
            while sib is not None and getattr(sib, "name", None) != "h1":
                if getattr(sib, "name", None) == "h2" and sib.get("id"):
                    li = soup.new_tag("li")
                    sa = soup.new_tag("a", href="#" + sib["id"])
                    sa.string = own_text(sib) or sib.get_text(strip=True)
                    li.append(sa)
                    ul.append(li)
                    n_links += 1
                sib = sib.next_sibling
            if not ul.find_all("li"):
                ul.decompose()

    n_app = 0
    for h in soup.find_all("h2"):
        if (h.get("id") or "").startswith("sec:appendix-"):
            det = soup.new_tag("details", **{"class": "appendix"})
            det["open"] = ""
            h.insert_before(det)
            summ = soup.new_tag("summary")
            det.append(summ)
            summ.append(h.extract())
            sib = det.next_sibling
            while sib is not None and getattr(sib, "name", None) not in ("h1", "h2"):
                nxt = sib.next_sibling
                det.append(sib.extract())
                sib = nxt
            n_app += 1

    def add_totop(anchor):
        p = soup.new_tag("p", **{"class": "totop"})
        a = soup.new_tag("a", href="#TOC")
        a.string = "Back to top \u2191"
        p.append(a)
        anchor.insert_before(p)

    n_top = 0
    if flat:
        secs = [h for h in soup.find_all("h2")
                if h.get("id") and not h.find_parent("details")]
        for h in secs[5::6]:
            add_totop(h)
            n_top += 1
    else:
        for h in parts[1:]:
            add_totop(h)
            n_top += 1
    if soup.body is not None:
        p = soup.new_tag("p", **{"class": "totop"})
        a = soup.new_tag("a", href="#TOC")
        a.string = "Back to top \u2191"
        p.append(a)
        soup.body.append(p)
        if soup.find("figure") is not None and soup.find(id="fig-lightbox") is None:
            lb = soup.new_tag("div", id="fig-lightbox")
            sc = soup.new_tag("script")
            sc.string = (
                "(function(){var lb=document.getElementById('fig-lightbox');"
                "if(!lb)return;"
                "lb.onclick=function(){lb.classList.remove('open');};"
                "document.addEventListener('keydown',function(e){if(e.key==='Escape')lb.classList.remove('open');});"
                "document.querySelectorAll('figure img').forEach(function(im){"
                "im.title='Click to enlarge figure';"
                "im.onclick=function(e){e.stopPropagation();"
                "var cap=im.closest('figure')&&im.closest('figure').querySelector('figcaption');"
                "lb.innerHTML='';var box=document.createElement('div');box.className='lb-inner';"
                "var big=document.createElement('img');big.src=im.src;big.alt=im.alt||'';"
                "box.appendChild(big);"
                "if(cap){var c=document.createElement('div');c.className='lb-cap';c.textContent=cap.textContent;box.appendChild(c);}"
                "lb.appendChild(box);lb.classList.add('open');};});})();"
            )
            soup.body.append(lb)
            soup.body.append(sc)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(soup))
    print(f"html organized: {len(parts)} part banners, {n_links} grouped TOC links, "
          f"{n_app} appendix <details>, {n_top + 1} back-to-top links")


def _extract_braced(s: str, start: int):
    """Return (content, next_index) for balanced {...} starting at s[start]=='{'."""
    while start < len(s) and s[start] in " \t\r\n%":
        if s[start] == "%":
            nl = s.find("\n", start)
            start = len(s) if nl == -1 else nl + 1
        else:
            start += 1
    if start >= len(s) or s[start] != "{":
        return None, start
    depth, i = 0, start
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:i], i + 1
        i += 1
    return None, start


def resolve_if_file_exists(src: str, tex_dir: str) -> str:
    """Resolve \\IfFileExists{path}{true}{false} macros for pandoc."""
    out = []
    pos = 0
    token = r"\IfFileExists"
    while True:
        idx = src.find(token, pos)
        if idx == -1:
            out.append(src[pos:])
            break
        out.append(src[pos:idx])
        path_arg, p1 = _extract_braced(src, idx + len(token))
        true_arg, p2 = _extract_braced(src, p1)
        false_arg, p3 = _extract_braced(src, p2)
        if path_arg is None or true_arg is None or false_arg is None:
            out.append(token)
            pos = idx + len(token)
            continue
        cand = os.path.normpath(os.path.join(tex_dir, path_arg.strip()))
        out.append(true_arg if os.path.isfile(cand) else false_arg)
        pos = p3
    return "".join(out)


def number_equations(src: str) -> str:
    """Assign sequential (1)..(N) equation tags and resolve \\ref{eq:...} for pandoc."""
    eq_map = {}
    counter = [0]

    def _tag_eq(m):
        body = m.group(1)
        counter[0] += 1
        num = counter[0]
        lm = re.search(r"\\label\{(eq:[^}]+)\}", body)
        if lm:
            eq_map[lm.group(1).strip()] = str(num)
            body = re.sub(r"\\label\{eq:[^}]+\}", "", body)
        if r"\tag{" not in body:
            body = body.rstrip() + f" \\qquad ({num})\n"
        return f"\\begin{{equation}}\n{body.strip()}\n\\end{{equation}}"

    src = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", _tag_eq, src, flags=re.DOTALL)
    if eq_map:
        src = re.sub(
            r"\\(?:eq)?ref\{(eq:[^}]+)\}",
            lambda m: eq_map.get(m.group(1).strip(), m.group(0)),
            src,
        )
    return src


def main():
    with open(TEX, encoding="utf-8") as f:
        src = f.read()
    src = resolve_if_file_exists(src, os.path.dirname(os.path.abspath(TEX)))
    src = number_equations(src)
    src, keys = rewrite_citations(src)
    print(f"citations mapped: {len(keys)} keys")
    assert len(keys) > 0, "no bib keys found in manuscript"
    has_parts = bool(re.search(r"(?m)^[^%\n]*\\part\{", src))
    with tempfile.TemporaryDirectory(prefix="pred_artifacts_") as tmp:
        pre = os.path.join(tmp, "prediction_pandoc.tex")
        with open(pre, "w", encoding="utf-8") as f:
            f.write(src)

        run(["pandoc", pre, "-o", OUT_DOCX, "--reference-doc=" + REFDOC,
             "--toc", "--toc-depth=2"],
            cwd=os.path.join(ROOT, "article"))
        organize_docx(OUT_DOCX, has_parts=has_parts)

        css = os.path.join(tmp, "prediction.css")
        with open(css, "w", encoding="utf-8") as f:
            f.write(CSS)
        run(["pandoc", pre, "-s", "--toc", "--toc-depth=2", "--mathjax",
             "--embed-resources", "--css=" + css,
             "-o", OUT_HTML], cwd=os.path.join(ROOT, "article"))
        organize_html(OUT_HTML)
    print(f"wrote {OUT_HTML} ({os.path.getsize(OUT_HTML) / 1024:.0f} KB)")
    print(f"wrote {OUT_DOCX} ({os.path.getsize(OUT_DOCX) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()