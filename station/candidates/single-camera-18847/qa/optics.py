"""Stage an empty-bench reference for a human-identified, fixed camera/light setting."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import cv2
import numpy as np
sys.path.insert(0,'/trial')
from station_scene import BenchScene

def validate(folder):
    empty, occupied=(sorted((folder/v).glob('*.jpg')) for v in ('empty','occupied'))
    if len(empty)!=12 or len(occupied)!=12:
        raise ValueError('需要同一摆位的 12 张空台和 12 张有工件的新画面')
    meta=[json.loads((folder/v/'source.json').read_text()) for v in ('empty','occupied')]
    if (meta[0]['stream']!=meta[1]['stream'] or set(meta[0]['seq'])&set(meta[1]['seq'])
        or any(len(set(m['seq']))!=12 or not m['observer'].strip() for m in meta)):
        raise ValueError('原帧或见证人无效')
    bench=BenchScene(folder/'unused')
    frames=[bench.thumbnail(f.read_bytes()) for f in empty]
    bench.reference=np.median(frames[:8],axis=0).astype(np.uint8)
    good=sum(bench.empty(image) for image in frames[8:])
    false_empty=sum(bench.empty(bench.thumbnail(f.read_bytes())) for f in occupied)
    if good!=4 or false_empty:
        raise ValueError(f'空台识别 {good}/4，有工件误判为空台 {false_empty}/12。请保留这一轮并另建设置复测。')
    ok,png=cv2.imencode('.png',bench.reference)
    if not ok:raise ValueError('参考图生成失败')
    (folder/'reference.png').write_bytes(png.tobytes())
    report=dict(empty_recognized=int(good),occupied_as_empty=int(false_empty),sha256=sha256(png.tobytes()).hexdigest(),
                scope='empty-bench recognition, not hole classification or release')
    (folder/'validation.json').write_text(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('setting',help='例如 B01，每次独立试验新建设置')
    p.add_argument('action',choices=['empty','occupied','validate'])
    p.add_argument('--observer',default='')
    a=p.parse_args()
    if not a.setting.isascii() or not a.setting.isalnum():p.error('设置名只用英文字母数字')
    folder=Path('/inspection-state/optics')/a.setting
    if a.action=='validate':
        print(json.dumps(validate(folder)));return
    if not a.observer.strip():p.error('请现场确认当前确为空台或放有工件，并填写见证人')
    dest=folder/a.action
    dest.mkdir(parents=True,exist_ok=False)
    version=-1;stream=None;seqs=[]
    for i in range(12):
        with urlopen(f"http://127.0.0.1:{os.environ.get('SOARM_PORT','18847')}/video?after={version}",timeout=3) as r:
            seq=int(r.headers['X-Camera-Seq']);version=int(r.headers['X-Hole-Frame'])
            if stream and stream!=r.headers['X-Stream-ID'] or seqs and seq<=seqs[-1]:
                raise RuntimeError('相机中断或重复原帧，换一个设置名重新采样')
            stream=r.headers['X-Stream-ID'];seqs.append(seq)
            (dest/f'{seq:016d}.jpg').write_bytes(r.read())
        time.sleep(.13)
    (dest/'source.json').write_text(json.dumps(dict(observer=a.observer,stream=stream,seq=seqs),ensure_ascii=False))
    print(a.setting,a.action,len(seqs))
if __name__=='__main__':main()
