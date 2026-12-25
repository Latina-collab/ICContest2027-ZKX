"""Windows/CUDA detector capacity probe, not the competition's accuracy evaluation."""
import os,sys,time,threading,subprocess,json,hashlib,random,argparse,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT/'models')
os.environ.update(YOLO_CONFIG_DIR=str(ROOT),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',MPLCONFIGDIR=str(ROOT/'.cache/mpl'),PYTHONDONTWRITEBYTECODE='1')
cfg=ROOT/'Ultralytics/settings.json'
if cfg.exists():
    opts=json.loads(cfg.read_text(encoding='utf8'))
    for k,v in opts.items():
        if isinstance(v,bool): opts[k]=False
    opts.update(datasets_dir=str(ROOT/'data'),weights_dir=str(ROOT/'models'),runs_dir=str(ROOT/'experiments'))
    cfg.write_text(json.dumps(opts,indent=2),encoding='utf8')
ap=argparse.ArgumentParser()
ap.add_argument('model',choices=['yolo11n','yolo11s','yolo11m'])
ap.add_argument('batch',type=int)
ap.add_argument('--epochs',type=int,default=1)
ap.add_argument('--size',type=int,default=640)
args=ap.parse_args()
folder=ROOT/'experiments'/'vram'
folder.mkdir(parents=True,exist_ok=True)
tag=f"{args.model}_{args.size}_b{args.batch}_e{args.epochs}_"+time.strftime('%m%d_%H%M%S')
out=folder/tag
out.mkdir()
print(out,flush=True)
timing=time.perf_counter
start=timing()
phase='init'
records=[]
def monitor():
    with (out/'gpu.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['sec','phase','used_MiB','free_MiB','total_MiB','util_pct','temp_C','power_W'])
        for line in proc.stdout:
            try: row=[round(timing()-start,3),phase]+[float(v.strip()) for v in line.split(',')]
            except ValueError:continue
            if len(row)==8:records.append(row);w.writerow(row);f.flush()
proc=subprocess.Popen(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw','-i','0','--format=csv,noheader,nounits','-lms','150'],stdout=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
th=threading.Thread(target=monitor,daemon=True);th.start()
res=dict(vars(args),tag=tag,status='failed',train=112,val=16,epochs_done=[])
try:
    import torch,torchvision,ultralytics,yaml
    from ultralytics import YOLO
    assert torch.cuda.is_available()
    res.update(gpu=torch.cuda.get_device_name(),torch=torch.__version__,vision=torchvision.__version__,ultra=ultralytics.__version__,python=sys.version.split()[0])
    data=ROOT/'data/coco128'
    files=sorted((data/'images/train2017').glob('*.jpg'))
    assert len(files)==128
    random.Random(42).shuffle(files)
    meta=yaml.safe_load((Path(ultralytics.__file__).parent/'cfg/datasets/coco128.yaml').read_text(encoding='utf8'))
    dataset={'path':data.as_posix(),'names':meta['names']}
    for split,items in [('train',files[:112]),('val',files[112:])]:
        lst=data/(split+'.txt');lst.write_text(''.join(str(f)+'\n' for f in items),encoding='utf8')
        dataset[split]=lst.name
    spec=data/'probe.yaml';spec.write_text(yaml.safe_dump(dataset),encoding='utf8')
    weight=ROOT/'models'/(args.model+'.pt')
    res['sha256']=hashlib.sha256(weight.read_bytes()).hexdigest()
    net=YOLO(str(weight))
    state={'steps':0}
    def on_start(t):
        global phase
        assert t.amp and t.device.type=='cuda' and t.batch_size==args.batch
        torch.cuda.synchronize();phase='train'
        state.update(begin=timing(),n=0,steps=0)
        def counted(*a):state['steps']+=1
        if not hasattr(t,'stepcount_hook'):t.stepcount_hook=t.optimizer.register_step_post_hook(counted)
    def batch_end(t):
        state['n']+=1
        assert t.batch_size==args.batch and torch.isfinite(t.loss_items).all().item()
        if state['n']==2:
            torch.cuda.synchronize();state['warm']=timing()
    def train_end(t):
        global phase
        torch.cuda.synchronize();end=timing();phase='validate'
        assert state['steps']>0 and state['n']*args.batch==112
        rec=dict(epoch=t.epoch+1,amp=t.amp,batch=t.batch_size,steps=state['steps'],loss=t.tloss.tolist(),seconds=round(end-state['begin'],3),warm_img_s=round((112-2*args.batch)/(end-state['warm']),2),peak_alloc_MiB=round(torch.cuda.max_memory_allocated()/2**20),peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20))
        res['epochs_done'].append(rec);print('EPOCH',rec,flush=True)
    for name,fn in [('on_train_epoch_start',on_start),('on_train_batch_end',batch_end),('on_train_epoch_end',train_end)]:net.add_callback(name,fn)
    net.train(data=str(spec),project=str(out),name='run',device=0,epochs=args.epochs,imgsz=args.size,batch=args.batch,workers=0,amp=True,optimizer='AdamW',lr0=0.0001,nbs=args.batch,warmup_epochs=0,seed=42,deterministic=False,plots=False,save=True,cache='ram',close_mosaic=0,verbose=False,val=True)
    torch.cuda.synchronize()
    assert len(res['epochs_done'])==args.epochs and (out/'run/weights/last.pt').is_file()
    res.update(status='pass',all_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20))
finally:
    proc.terminate();proc.wait();th.join(3)
    if records:
        res.update(baseline_MiB=records[0][2],peak_used_MiB=max(r[2] for r in records),min_free_MiB=min(r[3] for r in records),max_temp_C=max(r[6] for r in records),samples=len(records))
    (out/'result.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8')
    print('SUMMARY',res,flush=True)
