"""Record multi-hole physical setups in a local campaign database; export development or sealed blind snapshots."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import cv2
import numpy as np

from binary_dataset import CODES, FOCUS, HOLES, QUOTAS, coverage, frozen
from binary_trial import native_patches
from presence_pixels import extract
from v8_presence import VERSION


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript("""
        CREATE TABLE IF NOT EXISTS setups (id TEXT PRIMARY KEY, split TEXT, fold INTEGER, candidate TEXT);
        CREATE TABLE IF NOT EXISTS takes (id TEXT PRIMARY KEY, setup TEXT REFERENCES setups, spec TEXT, digest TEXT);
        CREATE TABLE IF NOT EXISTS frame_truths (pixel TEXT REFERENCES frames, hole TEXT, truth TEXT,
                                                PRIMARY KEY(pixel,hole));
        CREATE TABLE IF NOT EXISTS frames (sha TEXT PRIMARY KEY, setup TEXT REFERENCES setups, png BLOB);
        CREATE TABLE IF NOT EXISTS observations (id TEXT PRIMARY KEY, take TEXT REFERENCES takes,
            pixel TEXT REFERENCES frames, meta TEXT, crop BLOB, manual BLOB);
    """)
    return db


def local_frames(path, token=None):
    manifest = json.loads(path.read_text())
    if token and manifest.get('candidate_token') != token:
        raise ValueError('离线盲测序列需带采集时绑定的冻结候选编号')
    for f in manifest['frames']:
        if token:
            f = dict(f,candidate_token=token)
        source = (path.parent / f['file']).resolve()
        yield source.read_bytes(), f


def camera_frames(token=None):
    from presence_workbench import locate_capture
    for n in range(8):
        if n == 0:
            start = time.monotonic()
        time.sleep(max(0., start + n * 5/7 - time.monotonic()))
        requested = time.monotonic()
        raw, meta, model = locate_capture()
        received = time.monotonic()
        if model != VERSION:
            raise ValueError('原帧定位模型不匹配')
        yield raw, dict(meta, stamp=meta.get('stamp',(requested+received)/2), full=True,
                        clock_source='camera' if 'stamp' in meta else 'host_request_midpoint',
                        request_seconds=received-requested,captured_at=time.time(),candidate_token=token)


def png(patch):
    if patch is None:
        return None
    ok, encoded = cv2.imencode('.png', patch)
    if not ok:
        raise ValueError('裁图编码失败')
    return encoded.tobytes()


def capture(db, frames, setup, rnd, split, truths, *, fold=None, blocked=(), token=None, pose='normal', reuse=False, frozen_at=None):
    if (not setup or not rnd or not truths or set(truths)-set(HOLES)
            or set(truths.values())-set(CODES) or set(blocked)-set(truths)):
        raise ValueError('请核对摆位、轮号、实物孔号和两态真值')
    if split not in QUOTAS or (split == 'train' and fold not in (1, 2, 3)) or (split != 'train' and fold is not None):
        raise ValueError('开发轮次请指定 1–3 折；校准与盲测独立分组')
    if bool(token) != (split == 'test'):
        raise ValueError('盲测需绑定已冻结候选')
    sides = {h[0] for h in truths}
    if len(sides) != 1:
        raise ValueError('一次观察序列只包含一个可见面，另一面可在同一 setup 下另开轮次')
    side = sides.pop()
    spec = [setup, rnd, split, truths, fold, sorted(blocked), token, pose]
    digest = sha256(json.dumps(spec, sort_keys=True).encode())
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('INSERT OR IGNORE INTO setups VALUES(?,?,?,?)', (setup, split, fold, token))
        if db.execute('SELECT split,fold,candidate FROM setups WHERE id=?',(setup,)).fetchone() != (split,fold,token):
            raise ValueError('同一摆位跨集合、折或候选')
        previous = db.execute('SELECT setup,spec,digest FROM takes WHERE id=?',(rnd,)).fetchone()
        if previous:
            if previous[0] != setup or previous[1] != digest.hexdigest():
                raise ValueError('轮号已用于不同的摆位或实物标注，拆装后请另开轮次')
            if reuse:
                return db.execute('SELECT COUNT(DISTINCT pixel) FROM observations WHERE take=?',(rnd,)).fetchone()[0]
        db.execute('INSERT OR IGNORE INTO takes VALUES(?,?,?,?)',(rnd,setup,digest.hexdigest(),''))
        seen, stream, last_seq, last_stamp = set(), None, -1, -math.inf
        for raw, meta in frames:
            if token and (meta.get('candidate_token')!=token or frozen_at is None
                          or not math.isfinite(meta.get('captured_at',0)) or meta.get('captured_at',0)<frozen_at):
                raise ValueError('盲测需在候选冻结后取得原帧并绑定其编号')
            if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('需无叠图的原始 PNG')
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (meta['height'], meta['width']):
                raise ValueError('原图与定位坐标系不一致')
            height, width = image.shape[:2]
            current = meta.get('stream', 'native')
            seq, stamp = int(meta['seq']), float(meta['stamp'])
            if stream is not None and current != stream:
                raise ValueError('一轮中相机流已变化，请新建轮次')
            stream = current
            pixel = sha256(image).hexdigest()
            if pixel in seen:
                continue
            if seq <= last_seq or not math.isfinite(stamp) or stamp < last_stamp:
                raise ValueError('原帧序号或时间倒序')
            seen.add(pixel)
            last_seq, last_stamp = seq, stamp
            digest.update(json.dumps([pixel, meta], sort_keys=True, allow_nan=False).encode())
            if previous:
                continue
            db.execute('INSERT OR IGNORE INTO frames VALUES(?,?,?)',(pixel,setup,raw))
            if db.execute('SELECT setup FROM frames WHERE sha=?',(pixel,)).fetchone()[0] != setup:
                raise ValueError('同一原帧重复计入独立摆位')
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            points = meta['points']
            scaled = [dict(id=p['id'], x=(p['x']+.5)*450/width-.5, y=(p['y']+.5)*800/height-.5) for p in points]
            visible = meta.get('side') == side
            details, patches = native_patches(image, gray, scaled, side, truths) if visible else ({}, {})
            for h, truth in truths.items():
                db.execute('INSERT OR IGNORE INTO frame_truths VALUES(?,?,?)',(pixel,h,truth))
                if db.execute('SELECT truth FROM frame_truths WHERE pixel=? AND hole=?',(pixel,h)).fetchone()[0] != truth:
                    raise ValueError('拆装后必须取得新的实物原帧')
                point = details.get(h)
                loc = next((p for p in points if p['id']==h), {}) if point else {}
                patch = patches.get(h)
                ident = sha256(json.dumps([rnd,h,pixel]).encode()).hexdigest()
                reason = point['reason'] if point else '孔位未可靠定位'
                readable = h not in meta.get('unreadable', [])
                peers = [(p['x'],p['y']) for p in points if p['id'] != h]
                manual = meta.get('manual_centers', {}).get(h)
                manual_patch = None
                if manual is not None:
                    manual_patch, _, _, manual_reason = extract(image, gray, manual, peers)
                row = dict(id=ident, hole=h, truth=truth, setup_id=setup, round_id=rnd, split=split,
                           dev_fold=fold, candidate_token=token, captured_at=meta.get('captured_at'), created=stamp, seq=seq, stream=stream,
                           clock_source=meta.get('clock_source','recorded'),request_seconds=meta.get('request_seconds'),
                           full=meta.get('full',True), sampled=h in meta.get('sampled',truths), width=width, height=height, model=VERSION,
                           x=loc.get('x'), y=loc.get('y'), pixel_sha=pixel, original='originals/'+pixel+'.png',
                           view='blocked' if h in blocked else 'normal', pose=pose, source='v8', reason=reason,
                           label=truth if patch is not None and readable and (not reason or h in meta.get('verified_readable', [])) else 'unclear',
                           status='saved', readable=readable, verified_location=h in meta.get('verified_location', []),
                           verified_readable=h in meta.get('verified_readable', []), file=ident+'.png' if patch is not None else None)
                if patch is not None:
                    row['crop_sha'] = sha256(patch).hexdigest()
                if manual is not None:
                    row.update(manual_center=manual, manual_reason=manual_reason,
                               manual_file='manual/'+ident+'.png' if manual_patch is not None else None,
                               manual_crop_sha=sha256(manual_patch).hexdigest() if manual_patch is not None else None)
                db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?)',
                           (ident,rnd,pixel,json.dumps(row,ensure_ascii=False),png(patch),png(manual_patch)))
        if not seen:
            raise ValueError('该轮没有原帧')
        if previous and previous[2] != digest.hexdigest():
            raise ValueError('轮号已用于不同的原帧或标注')
        db.execute('UPDATE takes SET digest=? WHERE id=?',(digest.hexdigest(),rnd))
    return len(seen)


def export(db, dest, blind=False, token=None):
    mode = 'test' if blind else 'development'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    condition = "s.split='test'" if blind else "s.split IN ('train','validation')"
    if token and not blind:
        raise ValueError('候选过滤只用于盲测导出')
    params = (token,) if token else ()
    if token:
        condition += ' AND s.candidate=?'
    with db, TemporaryDirectory(dir=dest.parent) as temp:
        db.execute('BEGIN')
        archive = Path(temp)/'dataset.zip'
        with ZipFile(archive,'w',allowZip64=True) as z:
            rows = []
            query = ('SELECT o.meta,o.crop,o.manual FROM observations o JOIN takes t ON t.id=o.take '
                     'JOIN setups s ON s.id=t.setup WHERE '+condition+' ORDER BY o.rowid')
            for meta, crop, manual in db.execute(query,params):
                r = json.loads(meta)
                rows.append(r)
                if crop:
                    z.writestr('crops/'+r['file'],crop)
                if manual:
                    z.writestr(r['manual_file'],manual)
            if not rows:
                raise ValueError('所选集合尚未采集')
            for pixel, raw in db.execute('SELECT sha,png FROM frames JOIN setups s ON s.id=frames.setup WHERE '+condition,params):
                z.writestr('originals/'+pixel+'.png',raw)
            z.writestr('manifest.json',json.dumps(dict(partition=mode,samples=rows),ensure_ascii=False))
        dest.hardlink_to(archive)


def sheet(rows, path):
    existing = defaultdict(set)
    for r in rows:
        c = 'blocked' if r.get('view')=='blocked' else r['truth']
        existing[r['hole'],r['split'],c,r['dev_fold']].add(r['setup_id'])
    notes = {'L21':'留自动与人工孔心对照，覆盖漏定位姿态', 'R17':'拆下及补装各开一轮，同一摆位沿用 setup',
             'R22':'与 R23 交叉装空，复现已装报缺摆位', 'R23':'与 R22 交叉装空，核对两孔孔号'}
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        table = csv.writer(f)
        table.writerow(['split','hole','physical_condition','group','dev_fold','recorded_setup','focus_task'])
        for stage,quota in QUOTAS.items():
            for h in HOLES:
                for c,n in quota.items():
                    for i in range(1,n+1):
                        fold = i if stage=='train' else None
                        setups = sorted(existing[h,stage,c,fold])
                        slot = 0 if fold else i-1
                        table.writerow([stage,h,c,i,fold,setups[slot] if slot<len(setups) else '',notes.get(h,'')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, type=Path)
    cmds = parser.add_subparsers(dest='action',required=True)
    p = cmds.add_parser('record')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--sequence',type=Path)
    src.add_argument('--camera',action='store_true',help='由现场操作员调用已配置的原帧采集接口')
    for key in ('setup','round','split'):
        p.add_argument('--'+key, required=True, choices=QUOTAS if key=='split' else None)
    p.add_argument('--dev-fold',type=int)
    p.add_argument('--truth',nargs='+',required=True,metavar='L21=missing')
    p.add_argument('--blocked',nargs='*',default=[])
    p.add_argument('--pose',default='normal')
    p.add_argument('--candidate',type=Path)
    p = cmds.add_parser('export')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--blind',action='store_true')
    p.add_argument('--candidate',type=Path)
    cmds.add_parser('queue').add_argument('--sheet',type=Path,help='保存全孔逐组采集清单 CSV')
    args = parser.parse_args()
    with closing(connect(args.db)) as db:
        if args.action == 'record':
            truth = dict(t.split('=',1) for t in args.truth)
            if len(truth)!=len(args.truth):
                parser.error('实物孔号重复')
            token = frozen(args.candidate) if args.candidate else None
            frozen_at = json.loads((args.candidate/'freeze.json').read_text())['frozen_at'] if token else None
            frames = local_frames(args.sequence,token) if args.sequence else camera_frames(token)
            print(capture(db,frames,args.setup,args.round,args.split,truth,fold=args.dev_fold,
                          blocked=args.blocked,token=token,pose=args.pose,reuse=args.camera,frozen_at=frozen_at))
        elif args.action == 'export':
            export(db,args.out,args.blind,frozen(args.candidate) if args.candidate else None)
        else:
            rows = [json.loads(meta) for meta, in db.execute('SELECT meta FROM observations')]
            if args.sheet:
                sheet(rows,args.sheet)
            counts = coverage(rows)
            print(json.dumps(dict(target_per_hole=QUOTAS, focus=FOCUS, counts=counts),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
