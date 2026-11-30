"""Export the corrected 53-target labels from the reviewed v7 dataset, preserving frozen splits and slot order."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from scope import HERE, ROOT, write_json


def export():
    spec = json.loads((HERE/'schema.json').read_text())
    active = {n for g in spec['classes'].values() for n in g['slots'] if n}
    rows=json.loads((ROOT/'review/audit.json').read_text())
    labels=HERE/'pose-data'
    manifest=[]
    for row in rows:
        truth={n:t for n,t in row['truth'].items() if n in active}
        boxes=dict(row['boxes'])
        xy=[truth[n]['xy'] for n in spec['classes']['0']['slots'] if n in truth and truth[n]['state']=='visible']
        if xy:
            rect=[max(0,min(v[k] for v in xy)-37/3.2) for k in (0,1)]
            rect += [min(limit,max(v[k] for v in xy)+37/3.2) for k,limit in enumerate((450,800))]
            boxes['L_G01']=rect
        else:
            boxes.pop('L_G01',None)
        sample={k:row[k] for k in ('number','source','file','side','session','split','image_sha256')}
        sample.update(truth=truth,boxes=boxes)
        part=row['split']
        if part in ('train','val','test'):
            name=Path(row['file']).with_suffix('.txt').name
            parent=(ROOT/'pose-data/labels'/part/name).read_text().splitlines()
            lines=[]
            for line in parent:
                f=line.split()
                if f[0] != '0':
                    lines.append(line)
                    continue
                if not xy: continue
                a,b,A,B=rect
                f[1:5]=[f'{v:.8f}' for v in ((a+A)/900,(b+B)/1600,(A-a)/450,(B-b)/800)]
                f[11:17]=['0']*6
                assert len(f)==20
                lines.append(' '.join(f))
            dest=labels/'labels'/part/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text('\n'.join(lines)+'\n')
            sample['label_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
            path=ROOT/row['source']/row['file']
            if not path.is_file():
                path=ROOT/'review/native'/(f"{row['number']:03d}"+Path(row['file']).suffix.lower())
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['image_sha256']:
                raise ValueError(f"Unverified native photo {row['number']}")
            alias=labels/'images'/part/row['file']
            alias.parent.mkdir(parents=True,exist_ok=True)
            if not alias.is_symlink(): alias.symlink_to(os.path.relpath(path,alias.parent))
            assert alias.resolve()==path.resolve()
        manifest.append(sample)
    write_json(HERE/'data-manifest.json',dict(counts=dict(Counter(r['split'] for r in rows)),images=manifest))
    (HERE/'data.yaml').write_text((ROOT/'data.yaml').read_text().replace('/work/pose-data','/work/lowlatency/pose-data'))
    print(len(rows), dict(Counter(r['split'] for r in rows)), len(active))


if __name__=='__main__':
    export()
