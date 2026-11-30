"""Continue the selected 19-epoch run to the original limit, with fresh AdamW moments."""
import csv
import json
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO
root=Path('/trial')
original=root/'training/hardcases'
cfg=yaml.safe_load((original/'args.yaml').read_text())
stats=list(csv.DictReader((original/'results.csv').open()))
completed=int(stats[-1]['epoch'])
limit=int(cfg['epochs'])
if not 0<completed<limit:raise ValueError((completed,limit))
resume_lr=float(stats[-1]['lr/pg0'])
dest=root/'training/hardcases-40'
if dest.exists():raise FileExistsError(dest)
params={k:cfg[k] for k in ('data','imgsz','batch','workers','optimizer','seed','deterministic','amp','fliplr','flipud','mosaic','degrees','shear','perspective','translate','scale','save_period','cache','plots')}
params.update(project=str(original.parent),name=dest.name,epochs=limit-completed,patience=0,device=0,lr0=resume_lr,
    lrf=cfg['lr0']*cfg['lrf']/resume_lr,warmup_epochs=1,warmup_bias_lr=resume_lr)
(root/'continuation.json').write_text(json.dumps(dict(completed=completed,remaining=limit-completed,source='round19/best.pt',train=params)))
torch.set_num_threads(2)
YOLO(str(root/'round19/best.pt'),task='pose').train(**params)
