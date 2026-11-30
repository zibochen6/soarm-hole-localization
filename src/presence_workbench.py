"""Local label directories and single-frame capture for the three-class workbench."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen
from uuid import uuid4

import cv2
import presence_samples as samples

CLASSES = ('installed', 'unclear', 'missing')
TITLES = {'': '待标注', 'installed': '已安装', 'unclear': '无法确定', 'missing': '未安装',
          'mislocated': '历史错位'}
LOCATOR = os.environ.get('SOARM_LOCATOR_URL', 'http://127.0.0.1:18781').rstrip('/')
SAMPLE_ROWS = """FROM samples s JOIN frames f USING(batch,file) JOIN batches b USING(batch) """
META = """s.id,s.hole,s.batch,s.file,f.number,s.x,s.y,s.diameter,s.reason,s.vote,s.revision,
          s.truth,s.source,s.png IS NOT NULL AS present"""


class Conflict(ValueError):
    pass


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+path.name+'.'+uuid4().hex)
    try:
        tmp.write_bytes(content)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def filename_part(value):
    return re.sub(r'[^\w.-]', '_', value)[:74]


def crop_path(root, row, vote):
    name = (f"{filename_part(row['batch'])}__{row['number']:04d}__"
            f"{filename_part(Path(row['file']).stem)}__{row['id'][:16]}.png")
    return root/'按孔位'/row['hole']/TITLES[vote]/name


@lru_cache(maxsize=3)
def _original(path, signature):
    image = cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:
        raise OSError('无法读取原图')
    return image


def context_view(row):
    image = _original(Path(row['images'])/row['file'],row['sha'])
    height,width = image.shape[:2]
    side = round(row['diameter']*1.55)
    span = min(max(130,side*4),width,height)
    x0 = max(0,min(round(row['x']-span/2),width-span))
    y0 = max(0,min(round(row['y']-span/2),height-span))
    around = image[y0:y0+span,x0:x0+span].copy()
    cx,cy = row['x']-x0,row['y']-y0
    radius = (side-1)/2
    cv2.rectangle(around,(round(cx-radius),round(cy-radius)),(round(cx+radius),round(cy+radius)),
                  (33,196,255),max(1,span//150))
    ok,data = cv2.imencode('.png',around)
    if not ok:
        raise OSError('无法生成原图周边预览')
    return data.tobytes()


def reconcile(path):
    """SQLite is authoritative, including after an interrupted rename or reimport."""
    root = path.parent
    samples.initialize(path)
    with closing(samples.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS captures(
            request_id TEXT PRIMARY KEY, batch TEXT NOT NULL, file TEXT NOT NULL,
            response TEXT NOT NULL, FOREIGN KEY(batch,file) REFERENCES frames ON DELETE CASCADE)""")
        db.execute('BEGIN IMMEDIATE')
        for hole in samples.HOLES:
            for key in ('', *CLASSES):
                (root/'按孔位'/hole/TITLES[key]).mkdir(parents=True, exist_ok=True)
        expected = set()
        for row in db.execute('SELECT s.id,s.hole,s.batch,s.file,f.number,s.vote,s.png '+SAMPLE_ROWS+
                              'WHERE s.png IS NOT NULL'):
            target = crop_path(root,row,row['vote'])
            if not target.is_file() or target.read_bytes() != row['png']:
                atomic_write(target,row['png'])
            expected.add(target)
        for target in (root/'按孔位').glob('*/*/*__*.png'):
            if re.search(r'__[0-9a-f]{16}\.png$',target.name) and target not in expected:
                target.unlink()


def summary(db):
    holes = {h: dict(hole=h,total=0,reviewed=0) for h in samples.HOLES}
    labels = {k: 0 for k in CLASSES}
    rejected = total = reviewed = 0
    for row in db.execute('SELECT hole,vote,png IS NOT NULL AS present,COUNT(*) AS n '
                          'FROM samples GROUP BY hole,vote,present'):
        hole,vote,present,n = row
        if not present:
            rejected += n
            continue
        total += n
        holes[hole]['total'] += n
        if vote:
            reviewed += n
            holes[hole]['reviewed'] += n
        if vote in labels:
            labels[vote] += n
    return dict(workbench='presence-3',frames=db.execute('SELECT count(*) FROM frames').fetchone()[0],
                total=total,positions=total+rejected,uncroppable=rejected,reviewed=reviewed,
                occluded=db.execute('SELECT count(*) FROM samples WHERE visibility=1').fetchone()[0],
                holes=list(holes),by_hole=list(holes.values()),labels=labels)


def label(path, sample_id, revision, vote):
    if vote not in ('', *CLASSES):
        raise ValueError('不支持的类别')
    root = path.parent
    with closing(samples.connect(path)) as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT '+META+',s.png '+SAMPLE_ROWS+'WHERE s.id=?',(sample_id,)).fetchone()
        if not row or not row['present'] or row['revision'] != revision:
            raise Conflict('这张裁图已经更新，请重新查看')
        old = row['vote']
        if old == vote:
            return dict(saved=True, revision=revision, previous=old)
        before, after = crop_path(root,row,old),crop_path(root,row,vote)
        after.parent.mkdir(parents=True, exist_ok=True)
        try:
            if before.is_file():
                before.replace(after)
            else:
                atomic_write(after,row['png'])
            db.execute("UPDATE samples SET vote=?,revision=revision+1,"
                       "reviewed_at=CASE WHEN ?='' THEN NULL ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END "
                       "WHERE id=?", (vote,vote,sample_id))
            db.commit()
        except Exception:
            try:
                if after.is_file():
                    before.parent.mkdir(parents=True, exist_ok=True)
                    after.replace(before)
            finally:
                db.rollback()
            raise
        return dict(saved=True,revision=revision+1,previous=old)


def locator_frame(previous):
    with urlopen(LOCATOR+'/frame?after='+str(int(previous)),timeout=6) as res:
        return (res.read(), {k:res.headers[k] for k in ('X-Hole-Frame','X-Holes','X-SOARM-Hole-Model')})


def locate_capture():
    req = Request(LOCATOR+'/api/capture-frame',data=b'',method='POST')
    with urlopen(req,timeout=20) as res:
        if res.headers.get_content_type() != 'image/png':
            raise ValueError('定位服务未返回原始 PNG')
        return res.read(),json.loads(res.headers['X-Holes']),res.headers['X-SOARM-Hole-Model']


def capture(path, data, freeze=locate_capture, *, record=None):
    request_id = data.get('request_id','')
    round_name = data.get('round','')
    if not isinstance(request_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,64}',request_id):
        raise ValueError('采集请求需要唯一 request_id（8 至 64 位字母、数字、下划线或连字符）')
    if not isinstance(round_name,str) or not re.fullmatch(r'[\w.-]{1,48}',round_name):
        raise ValueError('请填写采集轮次，可使用文字、数字、点、下划线或连字符')
    batch = 'live-'+round_name
    root = path.parent
    with closing(samples.connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute('SELECT batch,response FROM captures WHERE request_id=?',(request_id,)).fetchone()
        if existing:
            if existing['batch'] != batch:
                raise Conflict('同一请求编号已经用于另一个轮次')
            result = json.loads(existing['response'])
            if record is not None:
                record(db,result)
            return result
        raw, meta, version = freeze()
        if not version or (meta['width'],meta['height']) != (1440,2560):
            raise ValueError('定位版本或正立原图尺寸无效')
        seq = int(meta['seq'])
        image_dir = root/'补采原图'/batch
        name = f'frame-{seq}-{request_id}.png'
        source = image_dir/name
        groups = defaultdict(list)
        for pt in meta['points']:
            groups[pt['group']].append(dict(id=pt['id'],xy=[pt['x'],pt['y']],visibility=2,
                                      physical_state='unknown',source=pt['method'],placement=batch))
        number = db.execute('SELECT COALESCE(MAX(number),0)+1 FROM frames WHERE batch=?',(batch,)).fetchone()[0]
        frame = dict(file=name, number=number,width=meta['width'],height=meta['height'],
                     groups=[dict(name=g,points=items) for g,items in groups.items()])
        saved = []
        try:
            atomic_write(source,raw)
            db.execute('INSERT INTO batches(batch,specimen,session,missing,images) VALUES(?,?,?,?,?) '
                       'ON CONFLICT(batch) DO NOTHING',(batch,'arm-01',batch,'per-observation',str(image_dir)))
            samples.save_frame(db,batch,batch,None,frame,raw)
            rows = list(db.execute('SELECT '+META+',s.png '+SAMPLE_ROWS+
                                   'WHERE s.batch=? AND s.file=? ORDER BY s.hole',(batch,name)))
            for row in rows:
                if row['present']:
                    target = crop_path(root,row,'')
                    atomic_write(target,row['png'])
                    saved.append(target)
            result = dict(request_id=request_id,batch=batch,round=round_name,file=name,seq=str(seq),
                          original_sha256=hashlib.sha256(raw).hexdigest(),model=version,side=meta['side'],
                          width=frame['width'],height=frame['height'],count=len(saved),points=[
                              {k:r[k] for k in ('id','hole','x','y','diameter','source','present')} for r in rows])
            db.execute('INSERT INTO captures VALUES(?,?,?,?)',
                       (request_id,batch,name,json.dumps(result,ensure_ascii=False)))
            if record is not None:
                record(db,result)
            db.commit()
        except Exception:
            try:
                for target in saved:
                    target.unlink(missing_ok=True)
                source.unlink(missing_ok=True)
            finally:
                db.rollback()
            raise
        return result
