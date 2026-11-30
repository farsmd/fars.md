#!/usr/bin/env python3
"""استخراج متن فارسی تمیز از دامپ ویکی‌پدیای فارسی (.xml.bz2) ← fa_corpus.txt
به‌صورت جریانی: bz2 و iterparse؛ فقط مقاله‌های فضای نام اصلی نگه داشته می‌شوند،
نشانه‌گذاری ویکی حذف می‌شود و فقط خطوطی با نویسه‌های فارسیِ کافی می‌مانند."""
import bz2, re, sys
import xml.etree.ElementTree as ET

SRC = sys.argv[1] if len(sys.argv) > 1 else 'data/fawiki.xml.bz2'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/fa_corpus.txt'

NS = '{http://www.mediawiki.org/xml/export-0.11/}'
FA = re.compile(r'[\u0600-\u06FF]')

def clean(text):
    if not text:
        return ''
    text = re.sub(r'<ref[^>]*>.*?</ref>', ' ', text, flags=re.S)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\{\{[^{}]*(\{\{[^{}]*\}\}[^{}]*)*\}\}', ' ', text)  # templates (2 levels)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)      # links -> label
    text = re.sub(r"\[https?://\S+(?:\s+([^\]]*))?\]", r'\1', text)   # ext links
    text = re.sub(r"'{2,3}", '', text)                                  # bold/italic
    text = re.sub(r'^=+\s*(.*?)\s*=+$', r'\1', text, flags=re.M)       # headings
    text = re.sub(r'^\*+\s*', '', text, flags=re.M)
    text = re.sub(r'\[\[(?:رده|پرونده|تصویر):[^\]]*\]\]', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text

pages = kept = lines_out = 0
with bz2.open(SRC, 'rt', encoding='utf-8', errors='ignore') as f, \
     open(OUT, 'w', encoding='utf-8') as out:
    context = ET.iterparse(f, events=('end',))
    title = ns = None
    for event, elem in context:
        tag = elem.tag.replace(NS, '')
        if tag == 'title':
            title = elem.text or ''
        elif tag == 'ns':
            ns = elem.text
        elif tag == 'text':
            if ns == '0' and elem.text and not (title or '').startswith(('رده:', 'الگو:', 'پرونده:', 'ویکی‌پدیا:', 'راهنما:', 'مدیاویکی:')):
                body = clean(elem.text)
                good = []
                for line in body.split('\n'):
                    line = line.strip()
                    if len(line) >= 40 and len(FA.findall(line)) >= 20:
                        good.append(line)
                if good:
                    out.write('\n'.join(good) + '\n')
                    kept += 1
                    lines_out += len(good)
            pages += 1
            if pages % 50000 == 0:
                print(f'pages={pages} kept={kept} lines={lines_out}', flush=True)
        if tag in ('page', 'revision', 'text', 'title', 'ns'):
            elem.clear()
print(f'DONE pages={pages} kept={kept} lines={lines_out}')
