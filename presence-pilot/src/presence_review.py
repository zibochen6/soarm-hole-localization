"""Loopback review of full-resolution crops and export of the reviewed dataset."""
import argparse
from contextlib import closing
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlsplit

import presence_samples as samples


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, data, mime='application/json', status=200, filename=None):
        if mime == 'application/json':
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control','no-store')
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
            with closing(samples.connect(self.server.db)) as db:
                db.execute('BEGIN')
                if url.path == '/api/summary':
                    counts = db.execute("SELECT COUNT(*),SUM(vote!=''),SUM(visibility=1) FROM samples").fetchone()
                    return self.reply(dict(total=counts[0], reviewed=counts[1] or 0, occluded=counts[2] or 0,
                                           frames=db.execute('SELECT COUNT(*) FROM frames').fetchone()[0],
                                           holes=samples.HOLES))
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
                if url.path in ('/crop','/original'):
                    row = db.execute('SELECT s.png,s.file,b.images FROM samples s JOIN batches b USING(batch) '
                                     'WHERE s.id=?',(params.get('id'),)).fetchone()
                    if row:
                        if url.path == '/original':
                            return self.reply((Path(row['images'])/row['file']).read_bytes(),'image/png')
                        if row['png']:
                            return self.reply(row['png'],'image/png')
        except (OSError,ValueError,sqlite3.Error) as error:
            return self.reply(dict(error=str(error)),status=400)
        self.reply(dict(error='没有这项记录'),status=404)

    @staticmethod
    def queue(db, params):
        blind = params.get('blind')=='1'
        conditions, values = [], []
        if blind:
            conditions.extend(["s.vote=''","s.png IS NOT NULL","s.visibility=2"])
        else:
            if params.get('hole'):
                conditions.append('s.hole=?')
                values.append(params['hole'])
            where = {'pending':"s.vote='' AND s.visibility=2 AND s.png IS NOT NULL",
                     'reviewed':"s.vote!=''", 'blocked':"s.vote='unclear' OR s.visibility=1 OR s.png IS NULL",
                     'mismatch':"s.vote='mislocated' OR (s.vote IN ('installed','missing') AND s.vote!=s.truth)"}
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
        order = 's.id' if blind else 's.batch,f.number,s.hole'
        rows = db.execute('SELECT '+cols+tables+' ORDER BY '+order+' LIMIT 16 OFFSET ?',[*values,offset])
        return dict(rows=[dict(r) for r in rows],total=total,offset=offset)

    def do_POST(self):
        if self.path!='/api/vote' or self.headers.get_content_type()!='application/json':
            return self.reply(dict(error='请求无效'),status=400)
        if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
            return self.reply(dict(error='请从本机复核页提交'),status=403)
        try:
            length = int(self.headers.get('Content-Length',0))
            if not 0 < length <= 4096:
                raise ValueError('请求大小无效')
            data = json.loads(self.rfile.read(length))
            vote = data['vote']
            if vote not in (*samples.ANSWERS,''):
                raise ValueError('不支持的判读结果')
            with closing(samples.connect(self.server.db)) as db, db:
                change = db.execute("UPDATE samples SET vote=?,revision=revision+1,"
                                    "reviewed_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                                    "WHERE id=? AND revision=? AND (?!='installed' AND ?!='missing' OR "
                                    "(visibility=2 AND png IS NOT NULL))",
                                    (vote,data['id'],data['revision'],vote,vote))
                if change.rowcount != 1:
                    return self.reply(dict(error='裁图或记录已更新，或该点为遮挡估计，请刷新'),status=409)
            return self.reply(dict(saved=True))
        except (OSError,TypeError,KeyError,ValueError,sqlite3.Error) as error:
            return self.reply(dict(error=str(error)),status=400)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=samples.DEFAULT_DB)
    parser.add_argument('--port',type=int,default=18775)
    args=parser.parse_args()
    samples.initialize(args.db)
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.db=args.db
        print(f'孔口样本复核 http://127.0.0.1:{server.server_port}/',flush=True)
        server.serve_forever()
