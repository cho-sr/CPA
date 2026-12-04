"""Package only the completed client-update experiment and its paired FP32 reference."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import statistics
import zipfile
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
SOURCE = RESULTS / 'publication_metric_figures'
STEM = 'client_update_fp32_vs_4bit'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


rows = read_csv(SOURCE / 'fig01_image_metrics.csv')
expected = {'FP32': ('m6_uia_fp32_B16_fia', 79),
            '4-bit observation model': ('m7_uia_4bit_B16', 53)}
assert len(rows) == 160 and {r['precision'] for r in rows} == set(expected)
means, source_hashes = {}, {}
for precision, (folder, recovered) in expected.items():
    group = [r for r in rows if r['precision'] == precision]
    assert len(group) == len({r['global_index'] for r in group}) == 80
    assert {r['observation'] for r in group} == {'Client update'}
    assert {r['method'] for r in group} == {'CPA + FIA'}
    assert sum(float(r['source_abs_cosine']) > .9 for r in group) == recovered
    raw_path = RESULTS / folder / 'per_image_metrics.csv'
    raw = {r['global_index']: r for r in read_csv(raw_path)}
    for row in group:
        for metric in ('lpips', 'psnr', 'ssim', 'source_abs_cosine'):
            assert float(row[metric]) == float(raw[row['global_index']][metric])
    means[precision] = {metric:statistics.mean(float(r[metric]) for r in group)
                        for metric in ('lpips', 'psnr', 'ssim')}
    means[precision]['measured_embedding_recovery_count'] = recovered
    source_hashes[precision] = hashlib.sha256(raw_path.read_bytes()).hexdigest()

mapping = {f'fig01_client_update_reconstruction.{ext}':f'{STEM}.{ext}' for ext in ('png','pdf','svg')}
mapping.update({'fig01_caption.md':'caption.md', 'fig01_image_metrics.csv':'per_image_metrics.csv',
                'fig01_summary.csv':'metric_summary.csv'})
for src, dest in mapping.items():
    shutil.copyfile(SOURCE / src, OUT / dest)
svg = ET.parse(OUT / f'{STEM}.svg').getroot()
visible = '\n'.join(''.join(n.itertext()) for n in svg.iter() if n.tag.rsplit('}',1)[-1] == 'text')
for unrelated in ('M7', 'M6', 'Source-count prediction', 'cross-entropy', 'shuffled', 'random embeddings', 'observed gradient rows'):
    assert unrelated.lower() not in visible.lower()

manifest = {'scope':'CPA + FIA on client updates: 4-bit observation model versus paired FP32 only',
            'client_size':16, 'local_steps':10, 'independent_updates':5, 'images_per_condition':80,
            'metrics':means, 'source_csv_sha256':source_hashes,
            'output_sha256':{name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in mapping.values()}}
(OUT/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
files = list(mapping.values()) + ['README.md', 'manifest.json', 'prepare_bundle.py']
archive = RESULTS / f'{STEM}.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(OUT / name, arcname=f'{STEM}/{name}')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist()) == len(files)
print(f'Validated 80 paired images per condition; focused PNG/PDF/SVG and archive: {archive}')
