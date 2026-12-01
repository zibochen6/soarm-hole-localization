"""Run the frozen 18847 trial or a disposable replay/test on the Jetson."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'field-state'
PROD = 'soarm-hole-v8-realtime-fp32-18781'
IMAGE = 'sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069'
WEIGHTS = '6d42329233a98a2df8b04f9ead3ca3fd6e583cbbf19d6d952300e06fc3a01318'
CONFIG = 'ce85987261a15cfa78108f2693a857ddf716066935db2b21bfc7cf70fb2a7124'
PORT = 18848 if ROOT.name == 'fixed-view-18848' else 18847
REPLAY_PORT = int(os.environ.get('SOARM_REPLAY_PORT', '18849' if PORT == 18848 else '18848'))
LIVE = f'soarm-single-camera-{PORT}'
LABEL = 'soarm.single-camera'
ENV = {'HOME','MPLCONFIGDIR','YOLO_CONFIG_DIR','PYTHONDONTWRITEBYTECODE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'}

def docker(name):
    p = subprocess.run(['docker','container','inspect',name], capture_output=True,text=True)
    return json.loads(p.stdout)[0] if p.returncode == 0 else None

def owned(name):
    cfg = docker(name)
    if not cfg or cfg['Config']['Labels'].get(LABEL) != str(ROOT):
        raise ValueError('Container does not belong to this release: '+name)
    return cfg

def state_mount(cfg):
    return Path(next(m['Source'] for m in cfg['Mounts'] if m['Destination']=='/inspection-state'))

def checked_live():
    cfg = owned(LIVE)
    trial = next(m for m in cfg['Mounts'] if m['Destination']=='/trial')
    if trial['Source']!=str(ROOT/'runtime') or trial['RW'] or state_mount(cfg)!=STATE or cfg['Image']!=IMAGE:
        raise ValueError('Unexpected live mount or image')
    preview = ROOT/'runtime/continuous_preview.py'
    if preview.is_file() and not any(
        m['Destination']=='/work/lowlatency/live.py' and m['Source']==str(preview) and not m['RW']
        for m in cfg['Mounts']
    ):
        raise ValueError('Unexpected inspection preview source')
    return cfg

def launch(action, variant, side):
    source = docker(PROD)
    if not source or source['Image']!=IMAGE:
        raise ValueError('Station image differs from the benchmark')
    runtime = ROOT / ('baseline' if variant=='baseline' else 'runtime')
    if variant=='baseline' and PORT==18848:
        runtime = ROOT.parent/'single-camera-18847-20261130/runtime'
    for file, expected in [('model.onnx',WEIGHTS),('model.json',CONFIG)]:
        if hashlib.sha256((runtime/'binary-candidate'/file).read_bytes()).hexdigest()!=expected:
            raise ValueError('Model differs from the frozen field trial')
    if action=='live' and docker(LIVE):
        if not checked_live()['State']['Running']:
            subprocess.run(['docker','start',LIVE],check=True,stdout=subprocess.DEVNULL)
        return {'container':LIVE,'port':PORT}
    if action=='live':
        state, name, port = STATE, LIVE, PORT
    else:
        runs = ROOT/'runs'
        runs.mkdir(exist_ok=True)
        state = Path(tempfile.mkdtemp(prefix=f'{action}-{variant}-{side}-',dir=runs))
        (state/'binary-pilot').mkdir()
        (state/'station-mode').write_text('binary-pilot\n')
        (state/'binary-pilot'/'trial-config.sha256').write_text(CONFIG+'\n')
        name, port = 'soarm-'+state.name, REPLAY_PORT
    if ((state/'station-mode').read_text().strip()!='binary-pilot'
            or (state/'binary-pilot'/'trial-config.sha256').read_text().strip()!=CONFIG):
        raise ValueError('Pilot configuration mismatch')
    online = action in ('live','replay')
    args = ['docker','run','-d' if online else '--rm','--init','--runtime=nvidia',
            '--network=host' if online else '--network=none','--cpus=4','--shm-size=256m','--name',name,
            '--user',f'{os.getuid()}:{os.getgid()}','--label',f'{LABEL}={ROOT}']
    for m in source['Mounts']:
        dest=m['Destination']
        if m['RW'] and dest!='/inspection-state':
            raise ValueError('Unexpected writable source mount')
        path={'/trial':runtime,'/inspection-state':state}.get(dest,m['Source'])
        args+=['-v',f'{path}:{dest}:'+('rw' if dest=='/inspection-state' else 'ro')]
    preview = runtime/'continuous_preview.py'
    if preview.is_file():
        args+=['-v',f'{preview}:/work/lowlatency/live.py:ro']
    for env in source['Config']['Env']:
        key=env.partition('=')[0]
        if key.startswith('SOARM_') or key in ENV:
            args+=['-e',f'SOARM_PORT={port}' if key=='SOARM_PORT' else env]
    args+=['-v',f'{ROOT}/qa:/qa:ro','-w','/trial','--entrypoint','/opt/venv/bin/python',IMAGE,'-u']
    if action=='live': args+=['candidate_live.py']
    elif action=='replay': args+=['/qa/replay_station.py',side]
    elif action=='test': args+=['-m','unittest','discover','-v','-s','/trial']
    else: args+=['/qa/challenges.py']
    if online:
        cid=subprocess.check_output(args,text=True).strip()
        return dict(container=name,port=port,id=cid,state=str(state))
    subprocess.run(args,check=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['live','stop-live','replay','test','challenges','go','remove-replay','select-reference'])
    parser.add_argument('--variant',choices=['baseline','candidate'],default='candidate')
    parser.add_argument('--side',choices=['L','R'],default='L')
    parser.add_argument('--name')
    parser.add_argument('--setting')
    a=parser.parse_args()
    if a.action=='stop-live':
        checked_live()
        subprocess.run(['docker','stop','-t','5',LIVE],check=True)
    elif a.action=='select-reference':
        cfg=docker(LIVE)
        if cfg and checked_live()['State']['Running']:
            raise ValueError('先结束本轮 18847 试验，再选择参考图')
        dst=STATE/'field-empty-station.png'
        key=a.setting or ''
        if key=='original':
            dst.unlink(missing_ok=True)
        else:
            if not key.isascii() or not key.isalnum():raise ValueError('Invalid setting')
            folder=STATE/'optics'/key
            data=(folder/'reference.png').read_bytes()
            validation=json.loads((folder/'validation.json').read_text())
            if (validation.get('sha256')!=hashlib.sha256(data).hexdigest()
                    or validation.get('empty_recognized')!=4 or validation.get('occupied_as_empty')!=0):
                raise ValueError('空台参考图未通过校验')
            tmp=dst.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(dst)
        print(json.dumps({'setting':key}))
    elif a.action in ('go','remove-replay'):
        cfg=owned(a.name)
        state=state_mount(cfg)
        if state.parent!=ROOT/'runs' or not a.name.startswith('soarm-replay-'):
            raise ValueError('Only disposable replays may be started or removed')
        if a.action=='go':
            if not (state/'ready').is_file(): raise ValueError('Replay is not warm')
            start=time.monotonic()+.6
            tmp=state/'go.tmp'
            tmp.write_text(str(start));tmp.replace(state/'go')
            print(json.dumps({'start': start}))
        else:
            subprocess.run(['docker','rm','-f',a.name],check=True)
    else:
        result=launch(a.action,a.variant,a.side)
        if result: print(json.dumps(result))
if __name__=='__main__':
    main()
