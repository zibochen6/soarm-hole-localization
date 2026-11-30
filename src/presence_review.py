"""Loopback review of full-resolution crops and export of the reviewed dataset."""
import argparse
from contextlib import closing
import hashlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
import re
import shutil
from tempfile import TemporaryFile
from http.client import HTTPException
from zipfile import ZipFile
from urllib.parse import parse_qs, urlsplit

import presence_samples as samples
import presence_workbench as bench
import presence_runs as runs
import v8_trials
import hole_collection as collection


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, data, mime='application/json', status=200, filename=None, headers=None):
        if mime == 'application/json':
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control','no-store')
        for key, value in (headers or {}).items():
            if value is not None:
                self.send_header(key,value)
        if filename:
            self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        params = {k:v[-1] for k,v in parse_qs(url.query).items()}
        if url.path == '/':
            return self.reply((samples.PROJECT/'data-collection'/'presence-review.html').read_bytes(),
                              'text/html; charset=utf-8')
        try:
            if url.path in ('/collect', '/collect.js', '/collect.css'):
                name, mime = {
                    '/collect': ('collect.html', 'text/html'),
                    '/collect.js': ('collect.js', 'text/javascript'),
                    '/collect.css': ('collect.css', 'text/css'),
                }[url.path]
                return self.reply((samples.PROJECT/'data-collection'/name).read_bytes(),
                                  mime+'; charset=utf-8')
            if url.path == '/api/collect/guides':
                return self.reply(json.loads((collection.GUIDE/'collect-points.json').read_bytes()))
            guide_side = re.fullmatch(r'/collect-guide/([LR])', url.path)
            if guide_side:
                return self.reply((collection.GUIDE/f'collect-{guide_side[1]}.jpg').read_bytes(),
                                  'image/jpeg')
            if url.path == '/api/collect/progress':
                return self.reply(collection.overview(self.server.collection_db, params.get('before')))
            photo = re.fullmatch(r'/collect-photo/([0-9a-f]{32})/(original|crop)', url.path)
            if photo:
                image = collection.photo(self.server.collection_db, photo[1], photo[2])
                if image is not None:
                    return self.reply(image, 'image/png')
                return self.reply(dict(error='没有这张图片'), status=404)
            if url.path == '/collect-dataset.zip':
                with TemporaryFile() as archive:
                    collection.export(self.server.collection_db, archive)
                    length = archive.tell()
                    archive.seek(0)
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/zip')
                    self.send_header('Content-Length', str(length))
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Disposition', 'attachment; filename="soarm-collection.zip"')
                    self.end_headers()
                    try:
                        shutil.copyfileobj(archive, self.wfile)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
            pilot_pages = {'/v8-pilot':'v8-pilot.html','/v8-blind':'v8-blind.html'}
            guide = re.fullmatch(r'/v8-guide/(R17|R03|L09)(-arm)?\.jpg',url.path)
            if guide:
                return self.reply((samples.PROJECT/'data-collection/presence-guides'/Path(url.path).name).read_bytes(),'image/jpeg')
            if url.path in pilot_pages:
                return self.reply((samples.PROJECT/'data-collection'/pilot_pages[url.path]).read_bytes(),
                                  'text/html; charset=utf-8')
            if url.path=='/api/v8/overview':
                return self.reply(v8_trials.overview(self.server.db))
            if url.path=='/api/v8/human-report':
                return self.reply(v8_trials.human_report(self.server.db))
            if url.path=='/api/v8/blind':
                return self.reply(v8_trials.blind_next(self.server.db))
            if url.path=='/api/v8/report':
                import v8_compare
                return self.reply(v8_compare.report(self.server.db,params.get('id')))
            match = re.fullmatch(r'/v8-crop/([0-9a-f]{32})',url.path)
            if match:
                with closing(samples.connect(self.server.db)) as db:
                    row = db.execute('SELECT png FROM v8_readings WHERE token=?',(match[1],)).fetchone()
                if row and row[0]:
                    return self.reply(row[0],'image/png')
                return self.reply(dict(error='没有这份裁图'),status=404)
            if url.path in ('/workbench.js','/workbench.css','/v8-pilot.js'):
                mime = 'text/javascript; charset=utf-8' if url.path.endswith('.js') else 'text/css; charset=utf-8'
                return self.reply((samples.PROJECT/'data-collection'/url.path[1:]).read_bytes(),mime)
            if url.path == '/api/preview':
                data,headers = bench.locator_frame(params.get('after','-1'))
                return self.reply(data,'image/jpeg',headers=headers)
            if url.path == '/api/runs':
                return self.reply(runs.history(self.server.db))
            match = re.fullmatch(r'/runs/([0-9a-f]{32})/(model.onnx|classes.json|dataset.zip|report.json)',url.path)
            if match:
                folder = runs.validated_folder(self.server.db,match[1])
                path = folder/match[2]
                ready = match[2]=='dataset.zip' or json.loads((folder/'run.json').read_bytes())['status']=='completed'
                if ready and path.is_file():
                    mime = 'application/zip' if path.suffix=='.zip' else 'application/octet-stream'
                    return self.reply(path.read_bytes(),mime,filename=path.name)
                return self.reply(dict(error='训练产物尚未生成'),status=404)
            match = re.fullmatch(r'/api/runs/([0-9a-f]{32})',url.path)
            if match:
                folder = runs.validated_folder(self.server.db,match[1])
                run = json.loads((folder/'run.json').read_bytes())
                if run['status']=='completed':
                    run['report'] = json.loads((folder/'report.json').read_bytes())
                return self.reply(run)
            match = re.fullmatch(r'/runs/([0-9a-f]{32})/(crop|original)/([0-9a-f]{64})',url.path)
            if match:
                folder = runs.validated_folder(self.server.db,match[1])
                if match[2]=='crop':
                    with ZipFile(folder/'dataset.zip') as archive:
                        return self.reply(archive.read('crops/'+match[3]+'.png'),'image/png')
                manifest = json.loads((folder/'manifest.json').read_bytes())
                row = next((r for r in manifest['samples'] if r['id']==match[3]),None)
                if row:
                    with closing(samples.connect(self.server.db)) as db:
                        source=db.execute('SELECT images FROM batches WHERE batch=?',(row['batch'],)).fetchone()
                    if source:
                        data=(Path(source['images'])/row['file']).read_bytes()
                        if hashlib.sha256(data).hexdigest()==row['sha']:
                            return self.reply(data,'image/png')
                return self.reply(dict(error='原图已更新或不可用'),status=404)
            with closing(samples.connect(self.server.db)) as db:
                db.execute('BEGIN')
                if url.path == '/api/summary':
                    return self.reply(bench.summary(db))
                if url.path == '/api/hole':
                    hole = params.get('hole','')
                    if hole not in samples.HOLES:
                        raise ValueError('未知孔号')
                    rows=db.execute('SELECT '+bench.META+' '+bench.SAMPLE_ROWS+
                                    'WHERE s.hole=? AND s.png IS NOT NULL ORDER BY s.batch,f.number,s.id',(hole,))
                    return self.reply([dict(r) for r in rows])
                if url.path == '/api/captures/latest':
                    row=db.execute('SELECT response FROM captures ORDER BY rowid DESC LIMIT 1').fetchone()
                    return self.reply(json.loads(row[0]) if row else None)
                if url.path == '/capture-original':
                    row=db.execute('SELECT b.images,c.file FROM captures c JOIN batches b USING(batch) '
                                   'WHERE c.request_id=?',(params.get('id'),)).fetchone()
                    if row:
                        return self.reply((Path(row['images'])/row['file']).read_bytes(),'image/png')
                if url.path == '/api/list':
                    return self.reply(self.queue(db,params))
                if url.path == '/api/gaps':
                    return self.reply(samples.gaps(db))
                if url.path == '/gaps.csv':
                    rows = samples.gaps(db)
                    return self.reply(samples.csv_bytes(rows,rows[0].keys()),'text/csv; charset=utf-8',
                                      filename='capture-gaps.csv')
                if url.path == '/dataset.zip':
                    with io.BytesIO() as out:
                        samples.export(db,out)
                        return self.reply(out.getvalue(),'application/zip',filename='screw-presence.zip')
                if url.path in ('/crop','/original','/context'):
                    row = db.execute('SELECT s.png,s.file,b.images,s.x,s.y,s.diameter,f.sha '+bench.SAMPLE_ROWS+
                                     'WHERE s.id=?',(params.get('id'),)).fetchone()
                    if row:
                        if url.path == '/original':
                            return self.reply((Path(row['images'])/row['file']).read_bytes(),'image/png')
                        if url.path == '/context':
                            return self.reply(bench.context_view(row),'image/png')
                        if row['png']:
                            return self.reply(row['png'],'image/png')
        except (OSError, HTTPException) as error:
            return self.reply(dict(error=str(error)),status=503)
        except (KeyError,TypeError,ValueError,sqlite3.Error) as error:
            return self.reply(dict(error=str(error)),status=400)
        self.reply(dict(error='没有这项记录'),status=404)

    @staticmethod
    def queue(db, params):
        blind = params.get('blind')=='1'
        conditions, values = [], []
        if blind:
            conditions.extend(["s.vote=''","s.png IS NOT NULL","s.visibility=2","s.reason!='采集时标为看不清'"])
        else:
            if params.get('hole'):
                conditions.append('s.hole=?')
                values.append(params['hole'])
            where = {'pending':"s.vote='' AND s.visibility=2 AND s.png IS NOT NULL AND s.reason!='采集时标为看不清'",
                     'reviewed':"s.vote!=''", 'blocked':"s.vote='unclear' OR s.visibility=1 OR s.png IS NULL OR s.reason='采集时标为看不清'",
                     'mismatch':"s.vote='mislocated' OR (s.truth!='unknown' AND s.vote IN ('installed','missing') AND s.vote!=s.truth)"}
            if params.get('filter') in where:
                conditions.append('('+where[params['filter']]+')')
        tables = ' FROM samples s JOIN frames f USING(batch,file)'
        if conditions:
            tables += ' WHERE '+' AND '.join(conditions)
        total = db.execute('SELECT COUNT(*)'+tables,values).fetchone()[0]
        offset = min(max(0,int(params.get('offset',0))),max(0,(total-1)//16*16))
        cols = 's.id,s.revision' if blind else (
            's.id,s.revision,s.hole,s.batch,f.number,s.file,s.truth,s.vote,s.reason,s.visibility,'
            's.png IS NOT NULL AS present,s.x,s.y,s.diameter')
        query = ('SELECT id,revision FROM (SELECT '+cols+', ROW_NUMBER() OVER '
                 '(PARTITION BY s.truth ORDER BY s.id) AS n'+tables+') ORDER BY (n-1)/8,id'
                 if blind else 'SELECT '+cols+tables+' ORDER BY s.batch,f.number,s.hole')
        rows = db.execute(query+' LIMIT 16 OFFSET ?',[*values,offset])
        return dict(rows=[dict(r) for r in rows],total=total,offset=offset)

    def do_POST(self):
        collection_ops = {'/api/collect/settings':collection.configure,
                          '/api/collect/capture':collection.capture,
                          '/api/collect/resolve':collection.resolve,
                          '/api/collect/review':collection.review}
        pilot_ops = {'round':v8_trials.new_round, 'capture':v8_trials.capture,
                     'center':v8_trials.center, 'vote':v8_trials.vote}
        op = self.path.removeprefix('/api/v8/') if self.path.startswith('/api/v8/') else ''
        if (self.path not in ('/api/vote','/api/captures','/api/runs',*collection_ops) and op not in (*pilot_ops,'compare','assess','release')) or self.headers.get_content_type()!='application/json':
            return self.reply(dict(error='请求无效'),status=400)
        if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
            return self.reply(dict(error='请从本机工作台提交'),status=403)
        try:
            length = int(self.headers.get('Content-Length',0))
            if not 0 < length <= 4096:
                raise ValueError('请求大小无效')
            data = json.loads(self.rfile.read(length))
            if not isinstance(data,dict):
                raise ValueError('请求内容应为对象')
            if self.path in collection_ops:
                return self.reply(collection_ops[self.path](self.server.collection_db, data))
            if op in pilot_ops:
                return self.reply(pilot_ops[op](self.server.db,data))
            if op in ('compare','assess','release'):
                import v8_compare
                return self.reply(v8_compare.command(self.server.db,op,data))
            if self.path=='/api/vote':
                return self.reply(bench.label(self.server.db,data['id'],data['revision'],data['vote']))
            if self.path=='/api/captures':
                if 'request_id' not in data:
                    data['request_id']=self.headers.get('Idempotency-Key','')
                return self.reply(bench.capture(self.server.db,data))
            return self.reply(runs.start(self.server.db),status=202)
        except bench.Conflict as error:
            return self.reply(dict(error=str(error)),status=409)
        except (OSError,HTTPException) as error:
            return self.reply(dict(error='设备或文件暂不可用：'+str(error)),status=503)
        except (KeyError,TypeError,ValueError,sqlite3.Error) as error:
            return self.reply(dict(error=str(error)),status=400)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=samples.DEFAULT_DB)
    parser.add_argument('--port',type=int,default=18775)
    args=parser.parse_args()
    args.db = args.db.resolve()
    collection_db = args.db.with_suffix('.collection.sqlite3')
    collection.initialize(collection_db)
    bench.reconcile(args.db)
    v8_trials.initialize(args.db)
    from v8_compare import start as resume_v8_comparison
    resume_v8_comparison(args.db,resume=True)
    runs.start(args.db,resume=True)
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.db=args.db
        server.collection_db=collection_db
        print(f'孔口样本复核 http://127.0.0.1:{server.server_port}/',flush=True)
        server.serve_forever()
