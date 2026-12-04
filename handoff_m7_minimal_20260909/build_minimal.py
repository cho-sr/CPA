"""Select unchanged files from the already audited full handoff manifest."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile

OUT = Path(__file__).resolve().parent
FULL = OUT.parent / 'handoff_m7_20260909'
source = json.loads((FULL/'source_manifest.json').read_text(encoding='utf8'))['files']
batch_names = {'inputs.pt','inputs.meta.json','quantized.pt','quantized.meta.json','summary.json',
               'per_image_metrics.csv','source_cosines.csv','rec.pt','fia_log.json'}
root_names = {'input_manifest.json','summary.json','per_image_metrics.csv','source_cosines.csv','report.md'}

def selected(e):
    r=Path(e['relative_path'])
    parts=r.parts
    if parts[0]=='codex':return True
    if len(parts)==2:return True
    if parts[1] in ('qacpa','configs','scripts'):return True
    if parts[1]=='results':
        if parts[2]=='m7_uia_4bit_B16':
            return (len(parts)==4 and r.name in root_names) or (len(parts)==5 and r.name in batch_names)
        if parts[2]=='m6_uia_fp32_B16_fia':return len(parts)==4 and r.name in root_names
        if parts[2]=='v7_m3_fallback_5batch':return r.name=='per_image_metrics_aggregated.csv'
    return False

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

entries=[dict(e,source_archive=e['archive'],archive='01_minimal_m7.zip') for e in source if selected(e)]
tensor_inventory=json.loads((FULL/'tensor_inventory.json').read_text(encoding='utf8'))
selected_names={e['relative_path'] for e in entries}
(OUT/'tensor_inventory.json').write_text(json.dumps([e for e in tensor_inventory if e['relative_path'] in selected_names],ensure_ascii=False,indent=2)+'\n',encoding='utf8')
for filename in ('README_KO.md','tensor_inventory.json','build_minimal.py'):
    p=OUT/filename
    entries.append({'original_path':str(p),'relative_path':'minimal_handoff_docs/'+filename,'size_bytes':p.stat().st_size,
                    'sha256':digest(p),'archive':'01_minimal_m7.zip','generated':True})
for filename in ('REPORT_KO.md','environment_snapshot.json','requirements_environment_snapshot.txt'):
    p=FULL/filename
    label='FULL_ARCHIVE_REPORT_KO.md' if filename=='REPORT_KO.md' else filename
    entries.append({'original_path':str(p),'relative_path':'minimal_handoff_docs/'+label,'size_bytes':p.stat().st_size,
                    'sha256':digest(p),'archive':'01_minimal_m7.zip'})
(OUT/'manifest.json').write_text(json.dumps({'schema_version':1,'files':entries,
    'note':'Selected transfer subset. Model and M6 observation tensors deliberately excluded; see README_KO.md. Manifest itself excluded from self-hashing.'},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
with (OUT/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['original_path','relative_path','size_bytes','sha256','archive'],extrasaction='ignore')
    w.writeheader();w.writerows(entries)
target=OUT/'01_minimal_m7.zip'
if target.exists():raise RuntimeError('Refuse overwrite')
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for e in entries:
        p=Path(e['original_path'])
        if 'source_archive' in e:
            # Preserve the original verified snapshot even if the working project has since changed.
            with zipfile.ZipFile(FULL/e['source_archive']) as srczip:
                with srczip.open(e['relative_path']) as src, z.open(e['relative_path'],'w',force_zip64=True) as dest:
                    shutil.copyfileobj(src,dest,length=8*1024*1024)
        else:
            if p.stat().st_size != e['size_bytes']:raise RuntimeError('Source size changed: '+str(p))
            z.write(p,e['relative_path'])
        if p.name=='quantized.pt':print('Packed '+e['relative_path'],flush=True)
    for name in ('manifest.json','manifest.csv'):z.write(OUT/name,'minimal_handoff_docs/'+name)
print('Verifying every archived entry SHA-256...',flush=True)
with zipfile.ZipFile(target) as z:
    for e in entries:
        h=hashlib.sha256()
        with z.open(e['relative_path']) as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest()!=e['sha256']:raise RuntimeError('Hash mismatch: '+e['relative_path'])
    for name in ('manifest.json','manifest.csv'):
        assert z.read('minimal_handoff_docs/'+name)==(OUT/name).read_bytes()
result={'archive':str(target),'size_bytes':target.stat().st_size,'sha256':digest(target),
        'file_count':len(entries)+2,'all_archived_entry_sha256_verified':True,
        'optional_model_archive':str(FULL/'07_model_weights.zip'),
        'model_download_url':'https://download.pytorch.org/models/vgg16-397923af.pth',
        'model_required_sha256':'397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'}
(OUT/'archives.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(OUT/'SHA256SUMS.txt').write_text(result['sha256']+'  '+target.name+'\n',encoding='ascii')
print(json.dumps(result,ensure_ascii=False),flush=True)
