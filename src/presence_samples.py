"""Import original-resolution hole crops, keeping assembly truth separate from image readings."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zipfile
from uuid import uuid4

import cv2
import numpy as np

import screw_classification as clf
from presence_pixels import extract


PROJECT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT.parent.parent / 'tmp' / 'datasets'
DEFAULT_DB = DATASETS / 'soarm-screw-presence' / 'samples.sqlite3'
SEED_SESSION = '20261123-144541-f5bc8514'
SEED_CONFIRMED = {f'L{i:02d}' for i in range(1,25)} | {f'R{i:02d}' for i in range(1,28)}
V8_SCHEMA = json.loads((PROJECT / 'data-collection' / 'presence-v8-schema.json').read_text())
HOLES = tuple(sorted({hole for group in V8_SCHEMA['classes'].values() for hole in group['slots'] if hole}))
ANSWERS = ('installed', 'missing', 'unclear', 'mislocated')
CROP_VERSION = 'native-rim-v1'


def connect(path):
    con = sqlite3.connect(path, timeout=90)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    return con


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript("""
        CREATE TABLE IF NOT EXISTS batches(
            batch TEXT PRIMARY KEY, specimen TEXT NOT NULL, session TEXT NOT NULL,
            missing TEXT NOT NULL, images TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS frames(
            batch TEXT REFERENCES batches, file TEXT, number INTEGER, sha TEXT, signature TEXT, pixel_sha TEXT,
            PRIMARY KEY(batch,file));
        CREATE TABLE IF NOT EXISTS samples(
            id TEXT PRIMARY KEY, batch TEXT, file TEXT, hole TEXT, truth TEXT,
            x REAL, y REAL, diameter REAL, visibility INTEGER, source TEXT, reason TEXT,
            png BLOB, vote TEXT DEFAULT '', reviewed_at TEXT, revision INTEGER DEFAULT 0,
            FOREIGN KEY(batch,file) REFERENCES frames(batch,file) ON DELETE CASCADE);
        CREATE INDEX IF NOT EXISTS by_frame ON samples(batch,file);
        CREATE INDEX IF NOT EXISTS by_hole ON samples(hole,vote);
        CREATE TABLE IF NOT EXISTS annotation_sources(
            batch TEXT REFERENCES batches, format TEXT, path TEXT NOT NULL, PRIMARY KEY(batch,format));
        """)
        if 'pixel_sha' not in [r[1] for r in db.execute('PRAGMA table_info(frames)')]:
            db.execute('ALTER TABLE frames ADD COLUMN pixel_sha TEXT')
        if 'split' not in [r[1] for r in db.execute('PRAGMA table_info(batches)')]:
            db.execute("ALTER TABLE batches ADD COLUMN split TEXT NOT NULL DEFAULT 'train'")
        if 'placement' not in [r[1] for r in db.execute('PRAGMA table_info(samples)')]:
            db.execute("ALTER TABLE samples ADD COLUMN placement TEXT NOT NULL DEFAULT ''")


def xany_frames(directory, items):
    for sequence, item in enumerate(items, 1):
        file = item['file']
        path = directory / Path(file).with_suffix('.json').name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if Path(data['imagePath']).name != file:
            raise ValueError(f'{path.name} 的原图名不匹配')
        groups = {}
        for shape in data['shapes']:
            name = shape['label']
            if shape['shape_type'] != 'point' or name not in HOLES:
                continue
            if len(shape['points']) != 1:
                raise ValueError(f'{file} 的 {name} 坐标无效')
            flags = shape.get('flags') or {}
            attrs = shape.get('attributes') or {}
            visibility = attrs.get('visibility',shape.get('visibility',1 if shape.get('difficult') or flags.get('occluded') else 2))
            if visibility not in (0,1,2):
                raise ValueError(f'{file} 的 {name} 可见性无效')
            groups.setdefault(shape.get('group_id'), []).append(dict(
                id=name, xy=shape['points'][0], visibility=visibility, source='x-anylabeling'))
        yield dict(number=sequence, file=file, width=data['imageWidth'], height=data['imageHeight'],
                   groups=[{'points': points} for points in groups.values()])


def save_frame(db, batch, session, missing, frame, raw, expected_sha=None):
    file = frame['file']
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f'原图哈希与采集清单不一致 {file}')
    signature = hashlib.sha256((CROP_VERSION+sha+json.dumps(frame, sort_keys=True)).encode()).hexdigest()
    old = db.execute('SELECT signature,pixel_sha FROM frames WHERE batch=? AND file=?', (batch,file)).fetchone()
    if old and old[0] == signature and old[1]:
        return False
    image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (frame['height'], frame['width']):
        raise ValueError(f'原图尺寸不匹配 {file}')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    db.execute('INSERT INTO frames VALUES(?,?,?,?,?,?) ON CONFLICT(batch,file) DO UPDATE SET '
               'number=excluded.number,sha=excluded.sha,signature=excluded.signature,pixel_sha=excluded.pixel_sha',
               (batch,file,frame['number'],sha,signature,hashlib.sha256(image).hexdigest()))
    current = []
    holes = set()
    for group in frame['groups']:
        points = [p for p in group['points'] if p['visibility'] in (1,2)]
        centers = [tuple(p['xy']) for p in points]
        for point, (x,y) in zip(points,centers):
            hole = point['id']
            if hole not in HOLES or hole in holes or not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
                raise ValueError(f'{file} 中的 {hole} 错号、重号或坐标越界，请复核该图')
            holes.add(hole)
            patch, diameter, _, reason = extract(image, gray, (x,y), centers)
            if point['visibility'] == 1:
                reason = '遮挡估计点'
            if point.get('readable') is False:
                reason = '采集时标为看不清'
            payload = None
            if patch is not None:
                ok, buf = cv2.imencode('.png',patch)
                if not ok:
                    raise OSError('孔口 PNG 编码失败')
                payload = buf.tobytes()
            actual = (point.get('physical_state') if missing is None
                      else ('missing' if hole in missing else 'installed'))
            if missing is not None and session == SEED_SESSION and hole not in SEED_CONFIRMED:
                actual = 'unknown'
            if actual not in ('installed','missing','unknown'):
                raise ValueError(f'{file} 的 {hole} 缺少已核实的实物状态')
            key = [batch,file,sha,hole,x,y,diameter,point['visibility'],actual,reason,CROP_VERSION]
            identifier = hashlib.sha256(json.dumps(key).encode()).hexdigest()
            db.execute('INSERT INTO samples(id,batch,file,hole,truth,x,y,diameter,visibility,source,reason,png,placement) '
                       'VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET '
                       'source=excluded.source,placement=excluded.placement',
                       (identifier,batch,file,hole,actual,x,y,diameter,point['visibility'],
                        point['source'],reason,payload,point.get('placement','')))
            current.append(identifier)
    # A moved or removed point must never inherit a reading from another crop.
    placeholders = ','.join('?' for _ in current) or "''"
    db.execute(f'DELETE FROM samples WHERE batch=? AND file=? AND id NOT IN ({placeholders})',
               (batch,file,*current))
    return True


def import_batch(path, manifest, locations, images, missing, *, verified_frames=None, expected_hashes=None):
    capture = json.loads(manifest.read_text())
    specimen, batch, session = (capture[k] for k in ('specimen', 'batch', 'id'))
    split=capture.get('split','train')
    if split not in clf.MINIMUM:
        raise ValueError('集合名称须为 train、validation 或 test')
    if not all(isinstance(x, str) and x.strip() for x in (specimen, batch, session)):
        raise ValueError('采集清单需要真实工件、批次及会话编号')
    if missing is not None and not missing <= set(HOLES):
        raise ValueError('拆下的孔号不在左右孔位清单内')
    items = capture['items']
    originals = {a['file']: a for a in items}
    if len(originals) != len(items):
        raise ValueError('采集清单包含重复原图')
    images = images.resolve(strict=True)
    if not locations.exists():
        raise ValueError(f'找不到孔位标注 {locations}')
    truth = 'per-observation' if missing is None else ','.join(sorted(missing))
    initialize(path)
    changed = 0
    seen = set()
    with closing(connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        previous = db.execute('SELECT * FROM batches WHERE batch=?', (batch,)).fetchone()
        if previous and (previous['specimen'], previous['session'], previous['missing'],previous['split']) != (specimen, session, truth,split):
            raise ValueError('同名批次的实物或装配真值不一致，请按实际拆装分批')
        if db.execute('SELECT 1 FROM batches WHERE specimen=? AND split!=?',(specimen,split)).fetchone():
            raise ValueError('同一实物不得跨训练、校准与独立测试集')
        db.execute('INSERT INTO batches(batch,specimen,session,missing,images,split) VALUES(?,?,?,?,?,?) '
                   'ON CONFLICT(batch) DO UPDATE SET images=excluded.images',(batch,specimen,session,truth,str(images),split))
        kind = 'frames' if locations.is_file() else 'xany'
        db.execute('INSERT INTO annotation_sources VALUES(?,?,?) ON CONFLICT(batch,format) DO UPDATE SET path=excluded.path',
                   (batch,kind,str(locations.resolve())))
        sources = {r['format']:Path(r['path']) for r in db.execute(
            'SELECT format,path FROM annotation_sources WHERE batch=?',(batch,))}
        if any(not p.exists() for p in sources.values()):
            raise ValueError('已登记的标注源不可用，请恢复目录或显式指定其新位置')
        frames = verified_frames
        if frames is None:
            frames = json.loads(sources['frames'].read_text()) if 'frames' in sources else []
        if isinstance(frames,dict):
            frames = frames['frames']
        if 'xany' in sources:
            # Explicitly registered point edits override only their own image, even after a launcher refresh.
            edits = {f['file']:f for f in xany_frames(sources['xany'],items)}
            frames = [f for f in frames if f['file'] not in edits] + list(edits.values())
        for frame in frames:
            file = frame['file']
            if Path(file).name != file or file not in originals or file in seen:
                raise ValueError(f'标注和采集清单不匹配或重复 {file}')
            seen.add(file)
            raw = (images / file).read_bytes()
            expected_sha = expected_hashes[file] if expected_hashes is not None else None
            changed += save_frame(db, batch, session, missing, frame, raw, expected_sha)
        # Each import is a snapshot of this annotation source, including any deleted labels.
        for old in db.execute('SELECT file FROM frames WHERE batch=?',(batch,)).fetchall():
            if old[0] not in seen:
                db.execute('DELETE FROM frames WHERE batch=? AND file=?',(batch,old[0]))
    return dict(batch=batch, frames=len(seen), updated=changed)


def seed(path=DEFAULT_DB):
    manifest = DATASETS / 'soarm-hole-v1' / 'capture-manifest.json'
    capture = json.loads(manifest.read_text())
    if capture['id'] != SEED_SESSION:
        raise ValueError('R17 缺装的确认仅对应 11 月 23 日原采集会话')
    expected = {item['file'] for item in capture['items']}
    current = None
    if path.is_file():
        initialize(path)
        with closing(connect(path)) as db:
            row=db.execute("SELECT path FROM annotation_sources WHERE batch=? AND format='frames'",
                           (capture['batch'],)).fetchone()
            current = Path(row[0]).parent.name if row else None
    labels = DATASETS / 'soarm-hole-v5'
    if (labels/'validation.json').is_file():
        report = json.loads((labels/'validation.json').read_bytes())
        contents = (labels/'frames.json').read_bytes()
        frames = json.loads(contents)
        entries = [p for f in frames for g in f['groups'] for p in g['points']]
        with (labels/'hole-review.csv').open(encoding='utf-8-sig') as source:
            ledger = {(r['file'], r['hole']): r for r in csv.DictReader(source)}
        centers = {(f['file'], p['id']): p['xy'] for f in frames for g in f['groups'] for p in g['points']}
        visible = {k: r for k, r in ledger.items() if r['state']=='visible'}
        hashes = dict((name, digest) for digest, name in
                      (line.split(maxsplit=1) for line in (manifest.parent/'images.sha256').read_text().splitlines()))
        if (set(hashes) != expected or len(frames) != len(expected)
                or not report.get('visual_audit_complete')
                or report['images'] != len(expected) or report['source_hashes_verified'] != len(expected)
                or {f['file'] for f in frames} != expected or len(centers) != len(entries)
                or len(centers) != report['hole_states']['visible'] or centers.keys() != visible.keys()
                or any(p['visibility'] != 2 for p in entries)
                or any(abs(x-float(visible[k]['x']))>.011 or abs(y-float(visible[k]['y']))>.011
                       for k, (x,y) in centers.items())):
            raise ValueError('v5 孔心、台账及原图清单不一致，保留上次导入')
        result = import_batch(path, manifest, labels/'frames.json', manifest.parent/'images', {'R17'},
                              verified_frames=frames, expected_hashes=hashes)
        return dict(result, annotations=labels.name, sha256=hashlib.sha256(contents).hexdigest())
    if current == 'soarm-hole-v5':
        raise ValueError('v5 标注暂不可用，保留已导入的样本')
    for version in (4,3,2):
        labels = DATASETS / f'soarm-hole-v{version}'
        if current in ('soarm-hole-v4','soarm-hole-v3') and version < int(current[-1]):
            return dict(batch=capture['batch'], updated=0, annotations=current, status='本版标注更新中，保留上次裁图')
        if not (labels/'validation.json').is_file():
            continue
        report = json.loads((labels/'validation.json').read_text())
        contents = (labels/'frames.json').read_bytes()
        frames = json.loads(contents)
        points = [p for f in frames for g in f['groups'] for p in g['points']]
        if (report['exported'] != len(expected) or {f['file'] for f in frames} != expected
                or Counter(p['id'] for p in points) != report['hole_counts']
                or Counter(p['visibility'] for p in points) != {1:report['estimated'],2:report['visible']}):
            continue
        result = import_batch(path, manifest, labels/'frames.json', labels/'images', {'R17'}, verified_frames=frames)
        return dict(result, annotations=labels.name, sha256=hashlib.sha256(contents).hexdigest())
    raise ValueError('没有与本次采集一致且已完成全量校验的定位标注')


def use_label(row):
    if row['vote'] == 'mislocated' or row['png'] is None:
        return ''
    if row['visibility'] == 1 or row['reason']=='采集时标为看不清' or row['vote'] == 'unclear':
        return 'blocked'
    if row['vote'] == row['truth']:
        return row['truth']
    return ''


def gaps(db):
    rows = {n: dict(hole=n, installed=0, missing=0, unknown=0, clear_installed=0, clear_missing=0,
                    unclear=0, pending=0, awaiting_truth=0, mismatch=0) for n in HOLES}
    for r in db.execute("SELECT hole,truth,vote,visibility,png IS NOT NULL AS present,"
                        "reason='采集时标为看不清' AS blocked,COUNT(*) AS n "
                        "FROM samples GROUP BY hole,truth,vote,visibility,present,blocked"):
        row = rows[r['hole']]
        row[r['truth']] += r['n']
        if not r['present'] or r['visibility']==1 or r['blocked'] or r['vote']=='unclear':
            key = 'unclear'
        elif not r['vote']:
            key = 'pending'
        elif r['truth']=='unknown' and r['vote']!='mislocated':
            key = 'awaiting_truth'
        elif r['vote']==r['truth']:
            key = 'clear_'+r['truth']
        else:
            key = 'mismatch'
        row[key] += r['n']
    for row in rows.values():
        todo = []
        if row['unknown']:
            todo.append('核实这个孔是否应装及当批实物状态')
        for label, title in [('installed','已装'),('missing','空孔')]:
            if row[label] == 0:
                todo.append('补拍'+title+'的全景和近景')
            elif row['clear_'+label] == 0:
                todo.append('复核'+title+'裁图')
        row['next'] = '；'.join(todo) or '补独立工件与新摆位'
    return list(rows.values())


def csv_bytes(rows, fields):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8-sig')


def export(db, output):
    fields = ('id','batch','specimen','session','split','placement','file','sha','pixel_sha','number','hole','x','y','diameter',
              'visibility','source','truth','vote','reason','reviewed_at','use','crop')
    rows = []
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for record in db.execute('SELECT s.*,b.specimen,b.session,b.split,f.number,f.sha,f.pixel_sha FROM samples s '
                                 'JOIN batches b USING(batch) JOIN frames f USING(batch,file) ORDER BY batch,number,hole'):
            row = dict(record)
            kind = use_label(row)
            folder = kind or ('excluded' if row['vote'] else 'pending')
            label_path = f"{folder}/{row['hole']}/{row['id']}.png" if row['png'] is not None else ''
            if label_path:
                archive.writestr(label_path,row['png'])
            del row['png']
            rows.append(dict(row,use=kind,crop=label_path))
        archive.writestr('manifest.csv',csv_bytes(rows,fields))
        progress = gaps(db)
        archive.writestr('capture-gaps.csv',csv_bytes(progress,progress[0].keys()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=DEFAULT_DB)
    commands = parser.add_subparsers(dest='command',required=True)
    commands.add_parser('seed')
    ingest = commands.add_parser('import')
    for name in ('manifest','locations','images'):
        ingest.add_argument('--'+name,type=Path,required=True)
    states = ingest.add_mutually_exclusive_group(required=True)
    states.add_argument('--missing',nargs='+',choices=HOLES)
    states.add_argument('--all-installed',action='store_true')
    states.add_argument('--from-manifest',action='store_true',help='只采用逐点记录的实物状态')
    out = commands.add_parser('export')
    out.add_argument('zip',type=Path)
    args = parser.parse_args()
    if args.command == 'seed':
        result = seed(args.db)
        if result['updated']:
            from presence_workbench import reconcile
            reconcile(args.db)
        print(result)
    elif args.command == 'import':
        missing = None if args.from_manifest else set(args.missing or [])
        result = import_batch(args.db,args.manifest,args.locations,args.images,missing)
        from presence_workbench import reconcile
        reconcile(args.db)
        print(result)
    else:
        with closing(connect(args.db)) as db:
            db.execute('BEGIN')
            with io.BytesIO() as buffer:
                export(db,buffer)
                temp = args.zip.with_suffix('.tmp-'+uuid4().hex)
                try:
                    temp.write_bytes(buffer.getvalue())
                    temp.replace(args.zip)
                finally:
                    temp.unlink(missing_ok=True)
