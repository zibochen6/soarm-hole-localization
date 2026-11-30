"""Train on reviewed crops and qualify a classifier using real independent station bursts."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np

import presence_samples as samples
import right_inspection as base
import screw_benchmark as bench
import screw_classification as clf
import screw_validation as valid


PILOT = Path(os.environ.get('SOARM_HOLE_PILOT',samples.PROJECT/'data-collection/pilots/hole-v1'))
RECIPE = samples.PROJECT/'data-collection/presence-recipe.json'


def slot_map(path):
    content=path.read_text()
    try:
        data=json.loads(content)
    except json.JSONDecodeError:
        import yaml  # Included in the pose training and inference image.
        data=yaml.safe_load(content)
    if 'classes' in data:
        classes=data['classes']
    else:
        classes={str(i):dict(name=name,slots=data['slots'][name]) for i,name in data['names'].items()}
    expected=[f'{s}_G{i:02d}' for s in 'LR' for i in range(1,10)]
    try:
        if [classes[str(i)]['name'] for i in range(18)]!=expected:
            raise ValueError('新权重的孔组顺序与试检定位器不符')
        holes=[h for g in classes.values() for h in g['slots'] if h]
        if (len(classes)!=18 or any(len(g['slots'])!=5 for g in classes.values()) or
                len(set(holes))!=len(holes) or not set(holes)<=set(samples.HOLES)):
            raise ValueError('孔槽清单有未知或重复编号')
    except KeyError as error:
        raise ValueError('缺少孔组或孔槽定义') from error
    return classes


def configuration(recipe=RECIPE):
    spec = json.loads(recipe.read_text())
    holes = spec['holes']
    ids = [row['id'] for row in holes]
    if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(samples.HOLES):
        raise ValueError('检查清单包含未知或重复孔号')
    if any(not r.get('physical') or not r.get('part') or not r.get('guide') for r in holes):
        raise ValueError('每个检查位需要物理孔号、部件和复扫指引')
    for side in 'LR':
        members=[r['physical'] for r in holes if r['id'].startswith(side)]
        if len(set(members))!=len(members):
            raise ValueError('同一面不能重复指派同一颗物理螺丝')
    # Evidence belongs to one exact locator, slot map, reference set and crop implementation.
    weight = Path(os.environ.get('SOARM_POSE_WEIGHTS',PILOT/'runs/groups/weights/best.pt'))
    slots = Path(os.environ.get('SOARM_POSE_SCHEMA',PILOT/'schema.json'))
    inputs = [weight, slots, *(PILOT/n for n in ('annotations.json','locator.py','left_plates.py','live_predict.py'))]
    inputs.extend(PILOT/'images'/f['file'] for f in json.loads((PILOT/'annotations.json').read_text())['images'])
    signature = hashlib.sha256()
    for p in inputs:
        signature.update(hashlib.sha256(p.read_bytes()).digest())
    profile = dict(locator=signature.hexdigest(),crop=samples.CROP_VERSION,
                   groups=[dict(holes=[dict(id=r['id'],state='required',physical=r['physical']) for r in holes])])
    return spec,dict(version='soarm-presence-v1',profile=profile)


def photos(archives):
    training, specimens, batches, frames, ids = [], set(), set(), set(), set()
    partitions={}
    held={key:set() for key in ('specimens','batches','frames')}
    for file in archives:
        with ZipFile(file) as archive:
            rows = csv.DictReader(io.StringIO(archive.read('manifest.csv').decode('utf-8-sig')))
            for r in rows:
                split=r.get('split','train')
                if split not in clf.MINIMUM:
                    raise ValueError('照片包含无效集合')
                for key,value in [('specimens',r['specimen']),('batches',r['batch']),('frames',r['pixel_sha'])]:
                    if partitions.setdefault((key,value),split)!=split:
                        raise ValueError('导出包在不同集合中重复使用了工件、批次或原图')
                    if split!='train':
                        held[key].add(value)
                if split!='train':
                    continue
                if r['use'] not in valid.LABELS:
                    continue
                if (r['visibility']!='2' or r['truth']!=r['vote'] or r['vote']!=r['use']
                        or not r['reviewed_at'] or not r['specimen'] or not r['batch'] or not r['sha']):
                    raise ValueError('导出包中有缺少真值或可判读证据的样本')
                if r['id'] in ids:
                    continue
                patch=cv2.imdecode(np.frombuffer(archive.read(r['crop']),np.uint8),cv2.IMREAD_COLOR)
                if patch is None:
                    raise ValueError('导出包的裁图无法解码')
                ids.add(r['id'])
                training.append((patch,int(r['truth']=='installed')))
                specimens.add(r['specimen'])
                batches.add(r['batch'])
                frames.add(r['pixel_sha'])
    provenance = dict(samples=len(training),specimens=sorted(specimens),batches=sorted(batches),frames=sorted(frames),
                      held={k:sorted(v) for k,v in held.items()})
    return training,provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--recipe',type=Path,default=RECIPE)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('fit-photos','compare'):
        p=sub.add_parser(name)
        p.add_argument('--photos',nargs='+',type=Path,required=name=='fit-photos',default=[])
        p.add_argument('--epochs',type=int,default=12)
    sub.add_parser('test')
    sub.add_parser('enable-pilot')
    args=parser.parse_args()
    folder=args.data/'roi-classification'
    try:
        if args.command=='fit-photos':
            data, provenance=photos(args.photos)
            if args.epochs<1 or len(Counter(y for _,y in data))!=2:
                raise ValueError('需要经复核的已装和空孔两类裁图，以及正数训练轮数')
            folder.mkdir(parents=True,exist_ok=True)
            temp=folder/f'.{uuid4().hex}.onnx'
            try:
                bench.fit_mobilenet(data,temp,args.epochs)
                digest=hashlib.sha256(temp.read_bytes()).hexdigest()
                name=f'photo-candidate-{digest[:16]}.onnx'
                temp.replace(folder/name)
            finally:
                temp.unlink(missing_ok=True)
            result=dict(file=name,sha256=digest,photo_training=provenance,automatic_holes=[])
            base.write_json(folder/'photo-fit.json',result)
        else:
            _,active=configuration(args.recipe)
            with valid.lock_records(args.data):
                if args.command=='compare':
                    if args.epochs<1:
                        raise ValueError('训练轮数必须为正')
                    data, provenance=photos(args.photos)
                    bench.check_photo_holdout(folder,valid.identity(active),provenance)
                    result=bench.compare(folder,active,['mobilenet'],args.epochs,extra_train=data,
                                         provenance=provenance if data else None)
                elif args.command=='test':
                    result=bench.test_selection(folder,active)
                else:
                    record=bench.previous_selection(folder,valid.identity(active))
                    if not record.get('tested'):
                        raise ValueError('需要对应定位版本的独立实物测试结果')
                    candidate=record['manifest']
                    model=clf.Classifier(folder,candidate,active)
                    thresholds={n:t for n,t in model.thresholds.items() if clf.qualified(candidate['test'][n])}
                    if not thresholds:
                        raise ValueError('独立实物测试中没有达标的孔')
                    manifest=dict(candidate,thresholds=thresholds,scope='presence-pilot')
                    base.write_json(folder/'approved.json',manifest)
                    result=dict(automatic_holes=sorted(thresholds),scope='presence-pilot',sha256=model.digest)
        print(json.dumps(result,ensure_ascii=False))
    except (OSError,ValueError,KeyError,ImportError) as error:
        parser.exit(2,str(error)+'\n')


if __name__=='__main__':
    main()
