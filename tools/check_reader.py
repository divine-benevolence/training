#!/usr/bin/env python3
"""The owner's rules, checked in the sources and in the built site.

    python3 tools/check_reader.py _site /BASE

"Sources & Further Reading" is the last page of the navigation; the appearance button is a paint palette without text;
every chapter ends with a summary for a ten-year-old (_data/ten.yml); every internal link leads somewhere.
"""
import pathlib, re, sys, urllib.parse
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
site, base = pathlib.Path(sys.argv[1]), sys.argv[2].rstrip('/')
err = []
nav = [i for i in yaml.safe_load((ROOT / '_config.yml').read_text(encoding='utf-8'))['navigation'] if i.get('url')]
if nav[-1]['url'].strip('/') != 'sources': err.append(f"_config.yml: sources must be the last page of the navigation, not {nav[-1]['url']}")
if 'big_picture' not in nav[1]['url']: err.append('_config.yml: the Big Picture must be the first page after the home page')
b = re.search(r'<button[^>]*id="prefsOpen".*?</button>', (ROOT / '_layouts/default.html').read_text(encoding='utf-8'), re.S)
if not b or 'palette-ic' not in b[0] or re.sub(r'<[^>]+>', '', b[0]).strip(): err.append('_layouts/default.html: #prefsOpen must hold the palette icon only')
ten = yaml.safe_load((ROOT / '_data/ten.yml').read_text(encoding='utf-8'))
chapters = [p.stem for p in ROOT.glob('[0-9][0-9]_*.md')]
for c in chapters + ['big_picture'] + list(ten):
    e = ten.get(c)
    if not e or len(e.get('a') or []) < 2 or not e.get('t'): err.append(f'_data/ten.yml: no complete summary for {c}')
    if not (list(ROOT.glob(c + '.md')) or (ROOT / (c + '.html')).exists() or list(ROOT.glob('*/' + c + '.md'))): err.append(f'_data/ten.yml: {c} is not a page')
pages = {p.relative_to(site).as_posix(): p.read_text(encoding='utf-8') for p in site.rglob('*.html')}
ids = {k: set(re.findall(r'\b(?:id|name)="([^"]+)"', v)) | {'lab-' + x for x in re.findall(r'\bdata-lab="([^"]+)"', v)} for k, v in pages.items()}  # the labs get their ids in the browser
for name, html in pages.items():
    stem = name.split('/')[-1][:-5]
    if stem in ten and 'http-equiv="refresh"' not in html and html.count('class="ten"') != 1: err.append(f'{name}: the summary is not on the page')
    body = re.sub(r'<(script|style)\b.*?</\1>|<pre\b.*?</pre>|<!--.*?-->', '', html, flags=re.S)
    for h in re.findall(r'<a\s[^>]*?href="([^"]*)"', body):
        h = h.replace('&amp;', '&')
        if re.match(r'(https?:|mailto:|javascript:|//)', h): continue
        path, _, frag = h.partition('#'); path = urllib.parse.unquote(path.split('?')[0]); frag = urllib.parse.unquote(frag)
        if not path: t = name
        elif path.startswith('/'):
            if not (path + '/').startswith(base + '/'): continue
            t = path[len(base):].lstrip('/')
        else: t = (pathlib.PurePosixPath(name).parent / path).as_posix()
        parts = []
        for x in t.split('/'):
            if x == '..': parts = parts[:-1]
            elif x not in ('.', ''): parts.append(x)
        t = '/'.join(parts); hit = next((c for c in (t, t + '.html', (t + '/index.html').lstrip('/')) if c in pages), None)
        if not hit:
            if not (site / t).is_file(): err.append(f'{name}: broken link {h}')
        elif frag and frag.split('?')[0] not in ids[hit] and frag not in ('top',) and 'data-ids-from-js' not in pages[hit]: err.append(f'{name}: no #{frag} on {hit}')
err = sorted(set(err)); print('\n'.join(err) or f'{len(pages)} pages, {len(chapters)} chapters: all rules hold'); sys.exit(bool(err))
