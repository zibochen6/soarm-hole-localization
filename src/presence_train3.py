"""Jetson worker. Fit one three-way classifier to an immutable review snapshot."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import time
from zipfile import ZipFile

import cv2
import numpy as np


def write_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def train(folder, epochs):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    import screw_classification as base

    torch.manual_seed(27)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with ZipFile(folder/'dataset.zip') as archive:
        manifest = json.loads(archive.read('manifest.json'))
        rows = manifest['samples']
        patches = []
        for row in rows:
            buf = archive.read('crops/'+row['id']+'.png')
            patch = cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            if patch is None:
                raise ValueError('无法读取快照裁图 '+row['id'])
            patches.append(patch)
    codes = [c['id'] for c in manifest['classes']]
    if codes != ['installed','unclear','missing']:
        raise ValueError('快照类别顺序与三分类协议不符')
    targets = [codes.index(r['label']) for r in rows]
    train_ids = [i for i,r in enumerate(rows) if r['split']=='train']
    counts = np.bincount([targets[i] for i in train_ids],minlength=3)
    if min(counts)==0:
        raise ValueError('训练集缺少已安装、无法确定或未安装的人工标注')
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    for block in model.features[:-3]:
        for parameter in block.parameters():
            parameter.requires_grad_(False)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,3)
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/(3*counts),dtype=torch.float32,device=device))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0003)
    def inputs(indices):
        return torch.from_numpy(base.cnn_inputs([patches[int(i)] for i in indices])).to(device)
    losses = []
    best_loss, best_state = float('inf'), None
    val_ids = [i for i,r in enumerate(rows) if r['split']=='validation']
    for epoch in range(epochs):
        model.train()
        for layer in model.modules():
            if isinstance(layer,nn.BatchNorm2d):
                layer.eval()
        total_loss = 0.
        for indices in DataLoader(train_ids,batch_size=24,shuffle=True):
            truth = torch.tensor([targets[int(i)] for i in indices],device=device)
            optimizer.zero_grad()
            loss = loss_fn(model(inputs(indices)),truth)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())*len(indices)
        item = {'epoch':epoch+1,'loss':total_loss/len(train_ids)}
        if val_ids:
            model.eval()
            with torch.inference_mode():
                nll = 0.
                for ids in DataLoader(val_ids,batch_size=24):
                    truth = torch.tensor([targets[int(i)] for i in ids],device=device)
                    nll += float(nn.functional.cross_entropy(model(inputs(ids)),truth,reduction='sum'))
            item['validation_loss'] = nll/len(val_ids)
            if item['validation_loss'] < best_loss:
                best_loss = item['validation_loss']
                best_state = {key:v.detach().cpu().clone() for key,v in model.state_dict().items()}
        losses.append(item)
        print(json.dumps(item),flush=True)
        write_json(folder/'state.json',dict(status='running',epoch=epoch+1,epochs=epochs))
    if best_state is not None:
        model.load_state_dict(best_state)
    exported = nn.Sequential(model.cpu().eval(), nn.Softmax(dim=1)).eval()
    out = folder/'model.onnx'
    example = torch.from_numpy(base.cnn_inputs(patches[:1]))
    torch.onnx.export(exported,example,str(out),opset_version=13,dynamo=False,input_names=['holes'],
                      output_names=['probabilities'],dynamic_axes={'holes':{0:'batch'},'probabilities':{0:'batch'}})
    net = cv2.dnn.readNetFromONNX(str(out))
    net.setInput(example.numpy())
    with torch.inference_mode():
        np.testing.assert_allclose(net.forward(), exported(example).numpy(), atol=2e-4, rtol=2e-4)
    classfile = dict(classes=manifest['classes'], input=[3,base.SIZE,base.SIZE],layout='NCHW',
                     output='probabilities',color='RGB',resize='bilinear',scale='1/255',
                     preprocessing='screw_classification.cnn_inputs',mean=base.NORMAL_MEAN.tolist(),
                     std=base.NORMAL_STD.tolist(),mask_radius_fraction=.47,
                     outside_mask='replace with the per-channel median of pixels inside the circle')
    write_json(folder/'classes.json',classfile)
    evaluations = {}
    for subset in ('validation','test'):
        ids = [i for i,r in enumerate(rows) if r['split']==subset]
        if not ids:
            continue
        matrix = np.zeros((3,3),dtype=int)
        errors = []
        for start in range(0,len(ids),24):
            batch = ids[start:start+24]
            net.setInput(base.cnn_inputs([patches[i] for i in batch]))
            probs = net.forward().reshape(len(batch),3)
            for i,prob in zip(batch,probs):
                actual,predicted = targets[i],int(prob.argmax())
                matrix[actual,predicted] += 1
                if actual != predicted:
                    item = {k:rows[i][k] for k in ('id','hole','batch','file','x','y','diameter')}
                    errors.append(dict(item,actual=codes[actual],predicted=codes[predicted],
                                       probability=float(prob[predicted])))
        evaluations[subset] = dict(matrix=matrix.tolist(),errors=errors,
                                   false_installed=int(matrix[2,0]),missing_total=int(matrix[2].sum()))
    write_json(folder/'report.json',dict(classes=manifest['classes'],counts=manifest['counts'],
               groups=manifest['groups'],epochs=epochs,losses=losses,device=str(device),
               model_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),evaluations=evaluations))
    write_json(folder/'state.json',dict(status='completed',epoch=epochs,epochs=epochs,finished=time()))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    try:
        epochs = int(sys.argv[2])
        write_json(folder/'state.json',dict(status='running',epoch=0,epochs=epochs))
        train(folder,epochs)
    except Exception as error:
        write_json(folder/'state.json',dict(status='failed',error=str(error)))
        raise
