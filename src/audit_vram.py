"""Audit completed runs and save a sortable table. Pure standard library."""
from pathlib import Path
import csv,json,hashlib,math
root=Path(__file__).resolve().parents[1]
base=root/'experiments/vram'
sets=[set((root/'data/coco128'/f'{k}.txt').read_text(encoding='utf8').splitlines()) for k in ('train','val')]
assert list(map(len,sets))==[112,16] and not sets[0]&sets[1]
assert all(Path(f).is_file() for f in sets[0]|sets[1])
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp,skipinitialspace=True))
out=[]
for f in sorted(base.glob('*/result.json')):
    r=json.loads(f.read_text(encoding='utf8'))
    if r['status']!='pass':
        print('Not a completed run:',f.parent.name)
        continue
    p=f.parent
    assert hashlib.sha256((root/'models'/(r['model']+'.pt')).read_bytes()).hexdigest()==r['sha256']
    g=rows(p/'gpu.csv')
    assert len(g)==r['samples'] and {'train','validate'}<={x['phase'] for x in g}
    assert r['peak_used_MiB']==max(float(x['used_MiB']) for x in g)
    assert r['min_free_MiB']==min(float(x['free_MiB']) for x in g)
    assert all((p/'run/weights'/k).stat().st_size>1000000 for k in ('last.pt','best.pt'))
    metrics=rows(p/'run/results.csv')
    ep=r['epochs_done']
    assert len(metrics)==r['epochs']==len(ep)
    assert all(math.isfinite(float(v)) for row in metrics for v in row.values())
    assert all(x['amp'] and x['steps']>0 and x['batch']==r['batch'] for x in ep)
    out.append(dict(model=r['model'],size=r['size'],batch=r['batch'],epochs=r['epochs'],baseline_MiB=int(r['baseline_MiB']),torch_reserved_MiB=r['all_reserved_MiB'],gpu_peak_MiB=int(r['peak_used_MiB']),gpu_min_free_MiB=int(r['min_free_MiB']),train_img_s=round(r['train']*len(ep)/sum(x['seconds'] for x in ep),1),optimizer_steps=sum(x['steps'] for x in ep),max_temp_C=int(r['max_temp_C']),run=r['tag']))
out.sort(key=lambda x:(x['size'],'nsm'.index(x['model'][-1]),x['batch']))
assert out
with (base/'summary.csv').open('w',encoding='utf-8-sig',newline='') as fh:
    writer=csv.DictWriter(fh,fieldnames=out[0].keys())
    writer.writeheader();writer.writerows(out)
print('Verified',len(out),'runs')
