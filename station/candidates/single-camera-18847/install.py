"""Install/verify this dated candidate on its Jetson, without modifying 18781 or 18846."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

PACKAGE=Path(__file__).resolve().parent
SHARED_RUNTIME = {
    Path('runtime/station_scene.py'): PACKAGE.parents[1]/'runtime/v8/station_scene.py',
    Path('runtime/continuous_preview.py'): PACKAGE.parents[1]/'runtime/v7/lowlatency/live.py',
}
STATE=Path.home()/'.local/state/soarm-hole-v8'
PORT = os.environ.get('SOARM_FIELD_PORT', '18847')
if PORT not in ('18847','18848'):
    raise ValueError('Unsupported inspection port')
DEST=STATE/'candidates'/('single-camera-18847-20261130' if PORT=='18847' else 'fixed-view-18848')
SOURCE=STATE/'candidates/single-camera-18847-20261130'
PROD='soarm-hole-v8-realtime-fp32-18781'
BASE_PINS={'v8_live_presence.py':'ac95836a736907e9da907e8fa114304c1f4b560010db12573d80122dd0ce9bf2',
           'binary_trial.py':'8ef2d43cf903409e6cd959f008966011d95a423b0eb6fc2822ca5c626f598a0d',
           'continuous_inspection.py':'f070ffca2f459d838226156f83371fc9afe93044ac77cd59badd7b7b3d5a42b7',
           'station_scene.py':'9d99d40e637a0a9b5b263fc0e52d2075d5c48032cee016bc7e5b597b21a256e0',
           'inspection.js':'3c06974cd4ebe11d71318f1ea899598a48174cfb532d6b42fd6498c02ae292f6',
           'binary-candidate/model.json':'ce85987261a15cfa78108f2693a857ddf716066935db2b21bfc7cf70fb2a7124',
           'binary-candidate/model.onnx':'6d42329233a98a2df8b04f9ead3ca3fd6e583cbbf19d6d952300e06fc3a01318'}
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def source_files():
    return [f.relative_to(PACKAGE) for sub in ('runtime','qa') for f in sorted((PACKAGE/sub).iterdir()) if f.is_file()] + list(SHARED_RUNTIME)
def source(rel):return SHARED_RUNTIME.get(rel,PACKAGE/rel)
def install():
    prod=json.loads(sp.check_output(['docker','inspect',PROD]))[0]
    mounts={m['Destination']:Path(m['Source']) for m in prod['Mounts']}
    if mounts['/inspection-state']!=STATE/'18781':raise ValueError('Unexpected production state mount')
    if DEST.exists():
        changes=[str(f) for f in source_files() if not (DEST/f).exists() or digest(DEST/f)!=digest(source(f))]
        if changes:raise ValueError('已存在的候选文件与交付不同，保留原现场记录：'+', '.join(changes))
    else:
        for name,want in BASE_PINS.items():
            if digest(mounts['/trial']/name)!=want:raise ValueError('现场基线已变 '+name)
        DEST.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST.parent,prefix='.prepare-18847-') as scratch:
            tmp=Path(scratch)/'bundle';tmp.mkdir(); (tmp/'qa').mkdir()
            sp.run(['cp','-a','--reflink=auto',str(mounts['/trial']),str(tmp/'baseline')],check=True)
            sp.run(['cp','-a','--reflink=auto',str(tmp/'baseline'),str(tmp/'runtime')],check=True)
            field=tmp/'field-state';(field/'binary-pilot').mkdir(parents=True)
            for rel in ('station-mode','binary-pilot/trial-config.sha256'):
                shutil.copy2(mounts['/inspection-state']/rel,field/rel)
            for rel in source_files():
                shutil.copy2(source(rel),tmp/rel)
            parser = PACKAGE.parents[1]/'runtime/faces/src/inspection_debug_ui/video.js'
            shutil.copy2(parser,tmp/'runtime/preview-packets.js')
            if PORT == '18848' and (SOURCE/'qa').is_dir():
                # Reuse the board-only archived replay inputs.
                archive = SOURCE/'qa'
            else:
                archive=STATE/'candidates/pace-20261127-Zj7RKC/qa'
            for name in ('field','native','held-out.json','dataset.zip'):
                src=archive/name
                if src.exists():sp.run(['cp','-a','--reflink=auto',str(src),str(tmp/'qa'/name)],check=True)
            tmp.rename(DEST)
    for name,want in BASE_PINS.items():
        if digest(DEST/'baseline'/name)!=want:raise ValueError('冻结基线校验失败 '+name)
    return dict(root=str(DEST),baseline=BASE_PINS,files={str(f):digest(DEST/f) for f in source_files()},
                production_container=prod['Id'],production_started=prod['State']['StartedAt'],image=prod['Image'])
if __name__=='__main__':print(json.dumps(install(),indent=2))
