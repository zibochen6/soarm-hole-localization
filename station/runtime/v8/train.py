"""Jetson training on stable-label v7 photographs plus the reviewed hard angles."""
import hashlib
import json
import os
from pathlib import Path
import torch
from ultralytics import YOLO
import yaml

ROOT=Path('/trial')
V7=Path('/work')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def link(source,dest):
    if dest.is_symlink() and dest.resolve()==source.resolve():return
    if dest.exists() or dest.is_symlink():raise ValueError(f'Conflicting link {dest}')
    dest.symlink_to(source)
def prepare():
    data=ROOT/'dataset'
    legacy=json.loads((V7/'lowlatency/data-manifest.json').read_text())['images']
    added=json.loads((ROOT/'field-training/manifest.json').read_text())
    if any(r['usage']!='train' for r in added):raise ValueError('Non-training frame')
    val_hashes={r['image_sha256'] for r in legacy if r['split'] in ('val','test')}
    if any(r['parent'] in val_hashes for r in added):raise ValueError('Validation leakage')
    for split in ('train','val'):
        for t in ('images','labels'):(data/t/split).mkdir(parents=True,exist_ok=True)
    roll=[]
    for r in legacy:
        split=r['split']
        if split not in ('train','val'):continue
        img=V7/r['source']/r['file'];lab=V7/'lowlatency/pose-data/labels'/split/Path(r['file']).with_suffix('.txt')
        if sha(img)!=r['image_sha256'] or sha(lab)!=r['label_sha256']:raise ValueError(f'Original checksum {img}')
        link(img,data/'images'/split/img.name); link(lab,data/'labels'/split/lab.name);roll.append((split,img.name))
    for r in added:
        for t,ext in [('images','.jpg'),('labels','.txt')]:
            name=r['name']+ext
            src=ROOT/'field-training'/t/name
            if not src.is_file():raise FileNotFoundError(src)
            link(src,data/t/'train'/name)
        roll.append(('train',r['name']+'.jpg'))
    cfg=yaml.safe_load((V7/'lowlatency/data.yaml').read_text())
    cfg.update(path=str(data),train='images/train',val='images/val');cfg.pop('test',None)
    (data/'data.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    return data,roll
if __name__=='__main__':
    torch.set_num_threads(2)
    data,roll=prepare()
    init=V7/'best.pt'
    assert sha(init)=='37dbe6bad61d365ede9806ae52a6b7a2b84bfa3810adaee2ac75371c8703aa7b'
    project=ROOT/'training'
    if (project/'hardcases').exists():raise FileExistsError('A training run already exists')
    print('GPU',torch.cuda.get_device_name(0),'train',sum(s=='train' for s,n in roll),'val',sum(s=='val' for s,n in roll),flush=True)
    model=YOLO(str(init),task='pose')
    model.train(data=str(data/'data.yaml'),project=str(project),name='hardcases',epochs=40,patience=12,save_period=5,
                device=0,imgsz=640,batch=4,workers=0,cache=False,optimizer='AdamW',lr0=.0003,seed=41,deterministic=True,amp=False,
                fliplr=0,flipud=0,mosaic=0,degrees=12,shear=4,perspective=.00022,translate=.08,scale=.22,plots=False)
