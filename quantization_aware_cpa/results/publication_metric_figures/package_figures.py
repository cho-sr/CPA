"""Validate and package publication artifacts; no experiment or metric evaluation."""
from pathlib import Path
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qacpa.result_validity import require_valid_no_cpa_control
require_valid_no_cpa_control()

OUT = Path(__file__).resolve().parent
captions = []
for number in range(1, 6):
    text = (OUT / f'fig{number:02d}_caption.md').read_text(encoding='utf-8').split('\n## Sources')[0].strip()
    captions.append(f'## Figure {number}\n\n{text}')
(OUT / 'captions.md').write_text('\n\n'.join(captions) + '\n', encoding='utf-8')

artifacts = []
for png in sorted(OUT.glob('fig*.png')):
    with Image.open(png) as im:
        dimensions, dpi = list(im.size), im.info.get('dpi')
        assert im.format == 'PNG' and dpi and all(abs(x - 300) < .1 for x in dpi)
        im.verify()
    pdf, svg = png.with_suffix('.pdf'), png.with_suffix('.svg')
    assert pdf.read_bytes().startswith(b'%PDF-')
    root = ET.parse(svg).getroot()
    visible = '\n'.join(''.join(node.itertext()) for node in root.iter()
                        if node.tag.rsplit('}', 1)[-1] == 'text')
    assert not re.search(r'\b(?:M[0-9]+|TASK\s*[0-9]+|run_tag)\b', visible, re.I), png.name
    assert '4-bit model' not in visible, png.name
    artifacts.append({'png':png.name, 'pixels':dimensions, 'dpi':list(dpi),
                      'formats':['png','pdf','svg']})
assert len(artifacts) == 5
files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != 'artifact_manifest.json')
manifest = {'figures':artifacts, 'file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(OUT / 'artifact_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
archive = OUT.parent / 'publication_metric_figures.zip'
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            z.write(path, arcname=OUT.name + '/' + path.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(json.dumps({'archive':str(archive), 'figures':artifacts}, indent=2))
