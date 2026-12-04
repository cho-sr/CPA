"""Read-only experiment audit and transfer packaging; never imports qacpa."""
from pathlib import Path
import ast
import csv
import hashlib
import importlib.metadata as im
import json
import os
import platform
import sys
import time
import zipfile

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
PROJECT = BASE / 'quantization_aware_cpa'
M7 = PROJECT / 'results/m7_uia_4bit_B16'
M6 = PROJECT / 'results/m6_uia_fp32_B16_fia'
MODEL = Path.home() / '.cache/torch/hub/checkpoints/vgg16-397923af.pth'
entries = {}
checks = []
missing = []
hashes = {}

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

def sha(p):
    p = p.resolve()
    if p not in hashes:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                h.update(block)
        hashes[p] = h.hexdigest()
    return hashes[p]

def add(p, archive, relative=None, required=True):
    p = p.resolve()
    if not p.is_file():
        missing.append({'original_path': str(p), 'required': required, 'reason': '파일 없음'})
        return
    if relative is None:
        relative = p.relative_to(BASE).as_posix()
    if relative in entries:
        assert entries[relative]['original_path'] == str(p)
        return
    stat = p.stat()
    entries[relative] = {'original_path': str(p), 'relative_path': relative, 'size_bytes': stat.st_size,
                         'sha256': sha(p), 'archive': archive, 'mtime_ns': stat.st_mtime_ns}

def check(p, expected, reason):
    ok = p.is_file() and sha(p) == expected
    checks.append({'path': str(p), 'reason': reason, 'expected_sha256': expected,
                   'actual_sha256': sha(p) if p.is_file() else None, 'match': ok})

def pt_description(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        return {'shape': list(obj.shape), 'dtype': str(obj.dtype)}
    if isinstance(obj, dict):
        return {str(k): pt_description(v) for k,v in obj.items()}
    if isinstance(obj, (tuple,list)):
        if obj and isinstance(obj[0], dict):
            return {'type': type(obj).__name__, 'length': len(obj), 'item_schema': pt_description(obj[0])}
        if any(isinstance(v, torch.Tensor) for v in obj):
            return {'type': type(obj).__name__, 'items': [pt_description(v) for v in obj]}
        return {'type': type(obj).__name__, 'length': len(obj)}
    return {'type': type(obj).__name__}

def inspect():
    import torch
    print('Collecting code/configs and hashing original files...', flush=True)
    for subdir in ('qacpa', 'configs', 'scripts'):
        for p in sorted((PROJECT/subdir).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
                add(p, '01_code_config_reports.zip')
    for name in ('README.md','requirements.txt','pyproject.toml'):
        add(PROJECT/name, '01_code_config_reports.zip')
    cfg = read(PROJECT/'configs/m7_uia_4bit_B16.json')
    for value in (cfg['source_fp32_config'], cfg['followup_protocol'], cfg['gia_reference_csv']):
        add(PROJECT/value, '01_code_config_reports.zip')
    cfg6 = read(PROJECT/cfg['source_fp32_config'])
    add(PROJECT/cfg6['paths']['published_protocol'], '01_code_config_reports.zip')
    summary = read(M7/'summary.json')
    summary6 = read(M6/'summary.json')
    candidates = []
    for p in sorted((PROJECT/'results').glob('*m7*/summary.json')):
        data = read(p)
        candidates.append({'path': str(p.parent), 'run_tag': data.get('run_tag'), 'status': data.get('status','미확인'),
                           'n_images': data.get('n_images','미확인'), 'selected': p.parent == M7,
                           'reason': '완료된 B16/T10/5batch/80장 UIA4bit 실행' if p.parent == M7 else '해당 UIA4bit 원실행이 아닌 후속 분석 또는 별도 대조군',
                           'batch_quantized_files': len(list(p.parent.glob('batch*/quantized.pt')))})
    for folder in (M7,M6):
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.name != '.execution.lock':
                add(p, '01_code_config_reports.zip')
    batch_evidence = []
    tensor_summaries = []
    for b in range(5):
        archive = f'{b+2:02d}_batch{b:02d}_m7_m6.zip'
        print(f'Inspecting batch{b:02d}...', flush=True)
        for folder in (M7/f'batch{b:02d}',M6/f'batch{b:02d}'):
            required = ['inputs.pt','inputs.meta.json','summary.json','rec.pt','source_cosines.csv']
            required += ['quantized.pt','quantized.meta.json'] if folder.parent == M7 else ['observation.pt','observation.meta.json']
            for name in required:
                add(folder/name, archive)
            for p in sorted(folder.iterdir()):
                if p.is_file():
                    add(p, archive)
            data = read(folder/'summary.json')
            for name,digest in data.get('output_hashes',{}).items():
                check(folder/name,digest,'batch summary.output_hashes')
            for p in folder.glob('*.meta.json'):
                meta = read(p)
                if 'file_sha256' in meta:
                    check(p.with_name(p.name.replace('.meta.json','.pt')),meta['file_sha256'],'checkpoint metadata')
        bsum = read(M7/f'batch{b:02d}/summary.json')
        with (M7/f'batch{b:02d}/per_image_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        batch_evidence.append({'batch': b, 'n_images': bsum['n_images'], 'metric_rows':len(rows),
                               'n': sorted(set(r['n'] for r in rows)), 'T': sorted(set(r['T'] for r in rows)),
                               'bits': sorted(set(r['bits'] for r in rows)), 'unique_labels':len(set(r['label'] for r in rows)),
                               'completed_at_utc':bsum['completed_at_utc'],
                               'update_collection_executed': bsum['update_collection_executed'],
                               'quantization_seed':bsum['quantization']['quantization_seed']})
    add(MODEL, '07_model_weights.zip', 'torch_home/hub/checkpoints/'+MODEL.name)
    identity = summary['identity']
    for rel,digest in identity['code_sha256'].items():
        check(PROJECT/rel,digest,'M7 registered code')
    for rel,digest in summary6['identity']['code_sha256'].items():
        check(PROJECT/'qacpa'/rel,digest,'M6 registered code')
    for original,digest in identity['input_sha256'].items():
        check(Path(original),digest,'M7 registered input')
    for folder,data in ((M7,summary),(M6,summary6)):
        for name,digest in data.get('output_hashes',{}).items():
            check(folder/name,digest,'run summary.output_hashes')
    check(MODEL,identity['weights_sha256'],'M7 initial model identity')
    check(PROJECT/'configs/m7_uia_4bit_B16.json',identity['protocol_sha256'],'M7 config identity')
    check(PROJECT/cfg['followup_protocol'],identity['followup_sha256'],'M7 followup identity')
    with (M7/'per_image_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    metadata=read(M7/'input_manifest.json')['metadata']
    # Tensor metadata inspection only: map all storages to meta, weights_only prevents arbitrary pickle objects.
    for e in entries.values():
        p=Path(e['original_path'])
        if p.suffix not in ('.pt','.pth'):
            continue
        try:
            obj=torch.load(p,map_location='meta',weights_only=True)
            tensor_summaries.append({'relative_path':e['relative_path'],'load_mode':'weights_only=True, map_location=meta',
                                     'structure':pt_description(obj)})
            del obj
        except Exception as exc:
            tensor_summaries.append({'relative_path':e['relative_path'],'status':'미확인','error':str(exc)})
    external_refs=[]
    for b in range(5):
        obj=torch.load(M7/f'batch{b:02d}/inputs.pt',map_location='meta',weights_only=True)
        for kind in ('feature','victim'):
            p=Path(obj[f'{kind}_cache_path'])
            external_refs.append({'path':str(p),'exists':p.is_file(),'packaged':False,
                                  'role':'legacy cache; inputs.pt에 필요한 이미지와 평가용 임베딩이 있음'})
    raw_image_exists=sum(Path(r['image_path']).is_file() for r in metadata)
    modules=set()
    unresolved=[]
    for p in (PROJECT/'qacpa').rglob('*.py'):
        tree=ast.parse(p.read_text(encoding='utf-8-sig'))
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):
                modules.update(x.name.split('.')[0] for x in n.names)
            elif isinstance(n,ast.ImportFrom):
                if n.level==0 and n.module:
                    modules.add(n.module.split('.')[0])
                elif n.level and n.module:
                    target=p.parent.joinpath(*n.module.split('.'))
                    if not target.with_suffix('.py').exists() and not (target/'__init__.py').exists():
                        unresolved.append({'file':str(p),'module':n.module})
    distributions=sorted(({'name':d.metadata.get('Name',''),'version':d.version} for d in im.distributions()),key=lambda x:x['name'].lower())
    environment={'captured_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'python':sys.version,'executable':sys.executable,
                 'platform':platform.platform(),'torch_cuda_build':torch.version.cuda,'registered_versions':identity['versions'],
                 'distributions':distributions,'static_import_roots':sorted(modules),'unresolved_local_imports':unresolved,
                 'note':'현재 설치 환경의 읽기 전용 스냅샷. 실행 당시 전체 환경과 동일함은 미확인. GPU 초기화/모델 실행 없음.'}
    write('environment_snapshot.json',environment)
    (OUT/'requirements_environment_snapshot.txt').write_text('# Current installed environment; historical complete environment not verified\n'+'\n'.join(f"{d['name']}=={d['version']}" for d in distributions if d['name'])+'\n',encoding='utf8')
    audit={'project':str(PROJECT),'selected_m7':str(M7),'source_m6':str(M6),'candidates':candidates,
           'm7_status':summary['status'],'m6_status':summary6.get('status'),'n_images':summary['n_images'],
           'metrics_row_count':len(rows),'manifest_metadata_count':len(metadata),'unique_originals':len(set(r['image_path'] for r in metadata)),
           'config_matches_embedded_summary':cfg==summary['config'],'batch_evidence':batch_evidence,
           'checks':checks,'failed_checks':[c for c in checks if not c['match']], 'model':str(MODEL),
           'model_sha256':sha(MODEL),'external_cache_references':external_refs,'raw_originals_present_count':raw_image_exists,
           'scope':'기존 파일 읽기/해시/텐서 메타데이터 확인 및 압축만 수행. qacpa import, 학습, 양자화, ICA, FIA, 지표 재계산 없음.'}
    write('audit.json',audit)
    write('tensor_inventory.json',tensor_summaries)
    write('missing_files.json',{'required_missing':missing,'unverified':[{'item':'별도 초기 classifier 체크포인트','status':'미확인 / 사용 근거 없음; 코드와 저장 해시는 VGG16 전체 체크포인트 사용을 가리킴'}, {'item':'실행 당시 전체 pip/conda 환경','status':'미확인; 저장된 torch/numpy/python 버전과 현재 환경 스냅샷 제공'}],
           'intentionally_not_packaged':['__pycache__, .pyc, 실행 잠금 파일', '원본 ImageNet 전체 및 80 JPEG (inputs.pt에 정규화된 80장 포함)', 'legacy victim/UIA feature caches (절대경로 참고용; observation.pt와 inputs.pt를 직접 사용할 대조군에 불필요)']})
    write('source_manifest.json',{'schema_version':1,'relative_root':'extract all archives into one directory','files':list(entries.values())})
    print(json.dumps({'source_files':len(entries),'source_bytes':sum(e['size_bytes'] for e in entries.values()),'failed_checks':audit['failed_checks'],'required_missing':missing,'tensor_failures':[t for t in tensor_summaries if t.get('status')=='미확인'],'batches':batch_evidence},ensure_ascii=False),flush=True)

def package():
    manifest=read(OUT/'source_manifest.json')
    files=manifest['files']
    # Reporting artifacts are generated in the delivery directory, never in the source project.
    generated=['REPORT_KO.md','audit.json','tensor_inventory.json','missing_files.json','environment_snapshot.json',
               'requirements_environment_snapshot.txt','inspect_and_package.py','source_manifest.json']
    for name in generated:
        p=OUT/name
        files.append({'original_path':str(p),'relative_path':'handoff_docs/'+name,'size_bytes':p.stat().st_size,'sha256':sha(p),
                      'archive':'01_code_config_reports.zip','generated':True})
    write('manifest.json',{'schema_version':1,'files':files,'note':'manifest.json itself excluded from self-hashing; archive hashes recorded in archives.json'})
    with (OUT/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['original_path','relative_path','size_bytes','sha256','archive'],extrasaction='ignore')
        w.writeheader();w.writerows(files)
    archive_rows=[]
    for archive in sorted(set(e['archive'] for e in files)):
        target=OUT/archive
        if target.exists():
            raise RuntimeError(f'Refuse overwrite: {target}')
        subset=[e for e in files if e['archive']==archive]
        print(f'Packaging {archive}: {len(subset)} files...',flush=True)
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for e in subset:
                p=Path(e['original_path'])
                if p.stat().st_size != e['size_bytes'] or ('mtime_ns' in e and p.stat().st_mtime_ns != e['mtime_ns']):
                    raise RuntimeError(f'Source changed during packaging: {p}')
                z.write(p,e['relative_path'])
            if archive=='01_code_config_reports.zip':
                z.write(OUT/'manifest.json','handoff_docs/manifest.json')
                z.write(OUT/'manifest.csv','handoff_docs/manifest.csv')
        print(f'Verifying all uncompressed entry SHA-256: {archive}...',flush=True)
        with zipfile.ZipFile(target) as z:
            for e in subset:
                h=hashlib.sha256()
                with z.open(e['relative_path']) as f:
                    for block in iter(lambda:f.read(8*1024*1024),b''):
                        h.update(block)
                if h.hexdigest()!=e['sha256']:
                    raise RuntimeError(f'Archive SHA mismatch: {e["relative_path"]}')
            if archive=='01_code_config_reports.zip':
                for name in ('manifest.json','manifest.csv'):
                    assert z.read('handoff_docs/'+name)==(OUT/name).read_bytes()
        archive_rows.append({'path':str(target),'name':archive,'size_bytes':target.stat().st_size,
                             'sha256':sha(target),'file_count':len(subset)+(2 if archive=='01_code_config_reports.zip' else 0),
                             'uncompressed_entry_sha256_verified':True})
        write('archives.json',archive_rows)
        print(f'Completed {archive}: {target.stat().st_size} bytes',flush=True)
    (OUT/'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['name']}\n" for r in archive_rows),encoding='ascii')
    print('ALL ARCHIVES VERIFIED',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='inspect':inspect()
    elif sys.argv[1]=='package':package()
    else:raise ValueError('inspect or package')
