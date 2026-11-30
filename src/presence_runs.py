"""Freeze manual labels and manage a detached three-class training job on Jetson."""
from collections import Counter, defaultdict
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from time import sleep, time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import presence_samples as samples
from presence_workbench import CLASSES, TITLES, SAMPLE_ROWS, atomic_write, Conflict

REMOTE = os.getenv('SOARM_TRAIN_HOST','seeed@192.168.3.166')
APP = '/home/seeed/workspace/soarm-screw-inspection/presence-pilot'
BASE = APP+'/training-three'
IMAGE = os.getenv('SOARM_TRAIN_IMAGE','sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069')
SSH = ['-o','BatchMode=yes','-o','ConnectTimeout=6','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2']
TERMINAL = ('completed','failed')


def write_json(path, obj):
    atomic_write(path,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode())


def split_groups(rows):
    # Any shared session or original pixels weld the two batches into one split.
    parent = {r['batch']:r['batch'] for r in rows}
    def leader(batch):
        while parent[batch] != batch:
            parent[batch] = parent[parent[batch]]
            batch = parent[batch]
        return batch
    seen = {}
    for r in rows:
        for key in [('session',r['session']),('pixels',r['pixel_sha'])]:
            other = seen.setdefault(key,r['batch'])
            parent[leader(r['batch'])] = leader(other)
    grouped = defaultdict(list)
    for r in rows:
        grouped[leader(r['batch'])].append(r)
    remaining = Counter(r['label'] for r in rows)
    if set(remaining) != set(CLASSES):
        absent = '、'.join(TITLES[k] for k in CLASSES if not remaining[k])
        raise ValueError('还需人工标注「'+absent+'」，三类齐后即可训练')
    assignments = dict.fromkeys(grouped,'train')
    splits = iter(('test','validation'))
    for key, group in reversed(sorted(grouped.items())):
        if any(r['session']==samples.SEED_SESSION for r in group):
            continue
        counts = Counter(r['label'] for r in group)
        if all(remaining[k]-counts[k]>0 for k in CLASSES):
            split = next(splits,None)
            if split is None:
                break
            assignments[key] = split
            remaining.subtract(counts)
    for r in rows:
        r['split'] = assignments[leader(r['batch'])]
    return {b:assignments[leader(b)] for b in sorted(parent)}


def snapshot(path, folder):
    with closing(samples.connect(path)) as db:
        db.execute('BEGIN')
        cols = ('s.id,s.hole,s.file,s.batch,s.vote AS label,s.revision,s.x,s.y,s.diameter,'
                'b.session,b.specimen,f.number,f.pixel_sha,f.sha')
        rows = [dict(r) for r in db.execute('SELECT '+cols+' '+SAMPLE_ROWS+
                "WHERE s.vote IN ('installed','unclear','missing') AND s.png IS NOT NULL "
                "ORDER BY s.batch,f.number,s.hole")]
        groups = split_groups(rows)
        counts = {s:{k:0 for k in CLASSES} for s in ('train','validation','test')}
        for r in rows:
            counts[r['split']][r['label']] += 1
        manifest = dict(classes=[dict(id=k,title=TITLES[k]) for k in CLASSES],
                        counts=counts,groups=groups,samples=rows)
        folder.mkdir()
        with ZipFile(folder/'dataset.zip','w',compression=ZIP_DEFLATED) as z:
            z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False))
            for row in rows:
                z.writestr('crops/'+row['id']+'.png',
                           db.execute('SELECT png FROM samples WHERE id=?',(row['id'],)).fetchone()[0])
        write_json(folder/'manifest.json',manifest)
    return counts,groups


def folders(path):
    root = path.parent/'训练记录'
    root.mkdir(parents=True,exist_ok=True)
    return root


def validated_folder(path, ident):
    if not re.fullmatch('[0-9a-f]{32}',ident or ''):
        raise ValueError('无效的训练编号')
    return folders(path)/ident


def history(path):
    result = []
    for file in folders(path).glob('*/run.json'):
        if re.fullmatch('[0-9a-f]{32}',file.parent.name):
            result.append(json.loads(file.read_bytes()))
    return sorted(result,key=lambda r:r['created'],reverse=True)


def run_command(args, timeout=180):
    proc = subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=timeout)
    if proc.returncode:
        raise OSError((proc.stderr.strip() or proc.stdout.strip() or 'Jetson 命令执行失败')[-1200:])
    return proc.stdout.strip()


def ssh(command):
    return run_command(['ssh',*SSH,REMOTE,command],timeout=45)


def dispatch(folder):
    run = json.loads((folder/'run.json').read_bytes())
    def change(**values):
        run.update(values)
        write_json(folder/'run.json',run)
    ident = folder.name
    remote = BASE+'/'+ident
    name = 'soarm-presence3-'+ident
    try:
        change(status='running',message='正在连接 Jetson')
        ssh('mkdir -p '+remote+' '+BASE+'/cache')
        remote_state = ssh('test ! -f '+remote+'/state.json || cat '+remote+'/state.json')
        if not remote_state:
            run_command(['scp','-q',*SSH,str(folder/'dataset.zip'),REMOTE+':'+remote+'/dataset.zip'])
            run_command(['scp','-q',*SSH,str(Path(__file__).with_name('presence_train3.py')),REMOTE+':'+remote+'/worker.py'])
            owner = ssh('id -u')+':'+ssh('id -g')
            args = ['docker','run','-d','--rm','--init','--runtime=nvidia','--network','host',
                    '--name',name,'--user',owner,'--shm-size=128m','-e','TORCH_HOME=/cache',
                    '-e','OMP_NUM_THREADS=2','-e','PYTHONPATH=/app/src','-e','PYTHONDONTWRITEBYTECODE=1',
                    '-v',APP+':/app:ro','-v',remote+':/job','-v',BASE+'/cache:/cache','--entrypoint','sh',
                    IMAGE,'-c',f'exec python -u /job/worker.py /job {run["epochs"]} > /job/train.log 2>&1']
            ssh('docker inspect '+name+' >/dev/null 2>&1 || '+shlex.join(args))
        unavailable = 0
        while True:
            try:
                state = ssh('if test -s '+remote+'/state.json; then cat '+remote+'/state.json; fi; '
                            'if ! docker inspect '+name+' >/dev/null 2>&1; then echo STOPPED; fi')
                unavailable = 0
            except (OSError,subprocess.SubprocessError):
                unavailable += 1
                if unavailable >= 20:
                    raise
                change(message='等待重新连接 Jetson')
                sleep(3)
                continue
            stopped = state.endswith('STOPPED')
            status = json.loads(state.removesuffix('STOPPED').strip() or '{}')
            if status.get('status') == 'completed':
                break
            if status.get('status') == 'failed' or stopped:
                raise ValueError(status.get('error') or 'Jetson 训练进程已退出，可用本次快照重试')
            change(epoch=status.get('epoch',0),message='Jetson 正在训练')
            sleep(2)
        change(message='正在取回模型和留出结果')
        for artifact in ('report.json','classes.json','model.onnx','train.log'):
            temp = folder/(artifact+'.part')
            run_command(['scp','-q',*SSH,REMOTE+':'+remote+'/'+artifact,str(temp)])
            temp.replace(folder/artifact)
        report = json.loads((folder/'report.json').read_bytes())
        if hashlib.sha256((folder/'model.onnx').read_bytes()).hexdigest() != report['model_sha256']:
            raise ValueError('模型回传校验失败')
        change(status='completed',epoch=run['epochs'],finished=time(),message='模型已就绪')
    except Exception as error:
        change(status='failed',finished=time(),message=str(error))
        raise


def launch(folder, lock):
    with (folder/'dispatch.log').open('a') as log:
        subprocess.Popen([sys.executable,str(Path(__file__).resolve()),str(folder)],
                         pass_fds=(lock.fileno(),),start_new_session=True,
                         stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)


def start(path, *, resume=False):
    root = folders(path)
    with (root/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if resume:
                return None
            active = next((r for r in history(path) if r['status'] not in TERMINAL),None)
            if active:
                return active
            raise Conflict('正在准备训练快照，请稍后查看')
        active = next((r for r in history(path) if r['status'] not in TERMINAL),None)
        if active:
            launch(root/active['id'],lock)
            return active
        if resume:
            return None
        epochs = int(os.environ.get('SOARM_TRI_EPOCHS','12'))
        if not 1 <= epochs <= 300:
            raise ValueError('训练轮数应在 1 至 300 之间')
        ident = uuid4().hex
        folder = root/ident
        staging = root/('.prepare-'+ident)
        try:
            counts,groups = snapshot(path,staging)
            run = dict(id=ident,status='queued',created=time(),counts=counts,groups=groups,epochs=epochs,
                       epoch=0,message='已固定标注快照')
            write_json(staging/'run.json',run)
            staging.rename(folder)
        finally:
            if staging.is_dir():
                shutil.rmtree(staging)
        launch(folder,lock)
        return run


if __name__=='__main__':
    dispatch(Path(sys.argv[1]))
