#!/usr/bin/env python3
"""Build docs/Dynemol-Agent-user-guide.pdf from the Markdown guide.

    python3 utils/build_user_guide_pdf.py [--md docs/Dynemol-Agent-user-guide.md] [--pdf OUT.pdf]

Markdown -> HTML (python-markdown) -> PDF (headless Chrome), then a footer with the
guide title, version and page numbers is stamped on every page but the title page.
Mermaid flowcharts are drawn as vector SVG with `mmdc` (mermaid-cli) when it is on the
PATH; without it they stay as code blocks and a note is printed.

Needs: python packages markdown, pypdf, reportlab; a Chrome or Chromium executable
(google-chrome, chromium, chromium-browser or $CHROME). Not needed to use the agent.
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import markdown
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]

CSS = """
@page { size: A4; margin: 22mm 20mm 20mm 20mm; }
html { font-family: 'DejaVu Serif', Georgia, serif; font-size: 10pt; line-height: 1.45; color: #1d1d1d; }
h1, h2, h3, h4 { font-family: 'DejaVu Sans', Helvetica, Arial, sans-serif; color: #1f3a5f; line-height: 1.25; }
h2 { font-size: 15pt; border-bottom: 1.2px solid #1f3a5f; padding-bottom: 4px; margin: 0 0 14px 0;
     page-break-before: always; }
h3 { font-size: 11.5pt; margin: 20px 0 8px 0; page-break-after: avoid; }
h4 { font-size: 10.5pt; margin: 16px 0 6px 0; page-break-after: avoid; }
p { margin: 0 0 9px 0; text-align: left; }
a { color: #2b5797; text-decoration: none; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.3pt; background: #f2f4f7;
       padding: 0 2px; border-radius: 2px; }
pre { background: #f5f7fa; border: 1px solid #dde3ea; border-radius: 3px; padding: 8px 10px;
      font-size: 8.1pt; line-height: 1.35; white-space: pre-wrap; word-wrap: break-word;
      page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px 0; font-size: 8.6pt;
        page-break-inside: auto; }
tr { page-break-inside: avoid; }
th { background: #e8edf3; color: #1f3a5f; font-family: 'DejaVu Sans', sans-serif; text-align: left;
     font-weight: bold; }
th, td { border: 1px solid #cfd8e3; padding: 4px 6px; vertical-align: top; }
blockquote { margin: 10px 0; padding: 8px 12px; background: #f5f7fa; border-left: 3px solid #2b5797;
             font-size: 9pt; }
ul, ol { margin: 0 0 9px 0; padding-left: 22px; }
li { margin-bottom: 3px; }
.mermaid-svg { text-align: center; margin: 10px 0 14px 0; page-break-inside: avoid; }
.mermaid-svg svg { max-width: 100%; max-height: 210mm; height: auto; }
.title-page { height: 245mm; display: flex; flex-direction: column; justify-content: center; }
.title-page h1 { font-size: 30pt; margin: 0 0 10px 0; }
.title-page .subtitle { font-family: 'DejaVu Sans', sans-serif; font-size: 13pt; color: #333; margin: 0 0 6px 0; }
.title-page .version { font-family: 'DejaVu Sans', sans-serif; font-size: 11pt; color: #333; margin: 0 0 34px 0; }
.title-page .group { font-size: 9.5pt; color: #444; margin: 0 0 16px 0; }
.title-page .url { font-size: 9.5pt; color: #444; margin: 0 0 30px 0; }
.toc-page h2 { page-break-before: always; }
"""


def find_chrome():
    for name in (os.environ.get('CHROME'), 'google-chrome', 'chromium', 'chromium-browser', 'chrome'):
        if name and shutil.which(name):
            return shutil.which(name)
    sys.exit('No Chrome/Chromium found: install one or set $CHROME')


def render_mermaid(code, workdir, k):
    """SVG text for one mermaid block, or None when mmdc is unavailable or fails."""
    mmdc = shutil.which('mmdc')
    if not mmdc:
        return None
    src, out, cfg = workdir / f'm{k}.mmd', workdir / f'm{k}.svg', workdir / 'puppeteer.json'
    src.write_text(code)
    cfg.write_text('{"args": ["--no-sandbox"]}')
    run = subprocess.run([mmdc, '-i', str(src), '-o', str(out), '-p', str(cfg), '-b', 'white', '-q'],
                         capture_output=True, text=True)
    if run.returncode or not out.exists():
        print(f'mermaid block {k}: mmdc failed, kept as code\n{run.stderr[-400:]}', file=sys.stderr)
        return None
    svg = out.read_text()
    return re.sub(r'^<\?xml[^>]*>', '', svg).strip()


def split_front(md):
    """Title, subtitle, version, group, scope and the rest (from the Contents heading on)."""
    lines = md.splitlines()
    title = re.sub(r'^#\s*', '', lines[0]).strip()
    name, _, sub = title.partition(' — ')
    version = next(l for l in lines if l.startswith('**Version')).strip('* ')
    group = next(l for l in lines if 'research group' in l).strip()
    scope = next(l for l in lines if l.startswith('> ')).lstrip('> ').strip()
    rest = md[md.index('## Contents'):]
    return name.strip(), sub.strip() or 'User guide', version, group, scope, rest


def build_html(md_path, workdir):
    md = md_path.read_text()
    name, sub, version, group, scope, body = split_front(md)
    blocks = []

    def mermaid(m):
        svg = render_mermaid(m.group(1), workdir, len(blocks))
        blocks.append(svg)
        if svg is None:
            return m.group(0)
        return f'\n\n<div class="mermaid-svg">MERMAID{len(blocks) - 1}</div>\n\n'
    body = re.sub(r'```mermaid\n(.*?)```', mermaid, body, flags=re.S)
    if any(b is None for b in blocks):
        print('note: mmdc (mermaid-cli) not found or failed; flowcharts kept as code', file=sys.stderr)
    html_body = markdown.markdown(body, extensions=['extra', 'toc', 'sane_lists'],
                                  extension_configs={'toc': {'permalink': False}})
    for k, svg in enumerate(blocks):
        if svg is not None:
            html_body = html_body.replace(f'MERMAID{k}', svg)
    html_body = html_body.replace('<h2 id="contents">', '<h2 id="contents" class="toc">', 1)
    title_page = f"""
<div class="title-page">
  <h1>{html.escape(name)}</h1>
  <p class="subtitle">{html.escape(sub)}</p>
  <p class="version">{html.escape(version)}</p>
  <p class="group">{html.escape(group)}</p>
  <p class="url"><a href="https://github.com/lgcrego/Dynemol-Agent">https://github.com/lgcrego/Dynemol-Agent</a></p>
  <blockquote>{markdown.markdown(scope)}</blockquote>
</div>"""
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>{html.escape(name)} user guide</title><style>{CSS}</style></head>
<body>{title_page}{html_body}</body></html>"""
    return doc, name, version


def stamp_footer(raw_pdf, out_pdf, label):
    reader = PdfReader(raw_pdf)
    writer = PdfWriter()
    total = len(reader.pages)
    for i, page in enumerate(reader.pages):
        if i > 0:
            w, h = float(page.mediabox.width), float(page.mediabox.height)
            buf = BytesIO()
            c = canvas.Canvas(buf, pagesize=(w, h))
            c.setFont('Helvetica', 7)
            c.setFillGray(0.35)
            margin = 20 / 25.4 * 72
            c.drawString(margin, 28, label)
            c.drawRightString(w - margin, 28, f'{i + 1} / {total}')
            c.save()
            buf.seek(0)
            page.merge_page(PdfReader(buf).pages[0])
        writer.add_page(page)
    return writer, total


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--md', type=Path, default=ROOT / 'docs' / 'Dynemol-Agent-user-guide.md')
    ap.add_argument('--pdf', type=Path, default=None, help='default: the .md path with .pdf')
    a = ap.parse_args()
    out = a.pdf or a.md.with_suffix('.pdf')
    chrome = find_chrome()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        doc, name, version = build_html(a.md, tmp)
        page = tmp / 'guide.html'
        page.write_text(doc)
        raw = tmp / 'raw.pdf'
        run = subprocess.run([chrome, '--headless=new', '--no-sandbox', '--disable-gpu',
                              '--no-pdf-header-footer', '--run-all-compositor-stages-before-draw',
                              f'--print-to-pdf={raw}', page.as_uri()], capture_output=True, text=True)
        if run.returncode or not raw.exists():
            sys.exit(f'Chrome failed:\n{run.stderr[-800:]}')
        number = re.search(r'Version\s+(\S+)', version)
        label = f'{name} user guide · v{number.group(1) if number else version}'
        writer, total = stamp_footer(raw, out, label)
        writer.add_metadata({'/Title': f'{name} user guide', '/Author': 'Luis G. C. Rego',
                             '/Subject': f'{name} {number.group(1) if number else ""}'.strip()})
        for page in writer.pages:          # the footer overlay repeats a font on every page:
            page.compress_content_streams()   # compress and drop the duplicates (3.4 MB -> 0.5 MB)
        writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
        with open(out, 'wb') as f:
            writer.write(f)
    print(f'{out}: {total} pages')


if __name__ == '__main__':
    main()
