"""Same-origin inspection UI and workpiece API, shared by the station and replay."""
import json
import sqlite3
from urllib.parse import parse_qs, urlsplit

from inspection_progress import Conflict, ROOT


def preview_script(path):
    # The frozen live page owns preview pairing, optical tracking, pause and capture.
    html = path.read_text()
    start = html.index('<script>') + len('<script>')
    return html[start:html.index('</script>', start)].encode()


class InspectionRoutes:
    def json_response(self, status, value):
        payload = json.dumps(value, ensure_ascii=False, separators=(',',':')).encode()
        if status == 200:
            return self.image_response('application/json; charset=utf-8',payload,{})
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        assets = {'/inspection-replay': ('diagnostics/continuous/replay.html','text/html; charset=utf-8'),
                  '/': ('inspection.html','text/html; charset=utf-8'),
                  '/inspection.css': ('inspection.css','text/css; charset=utf-8'),
                  '/inspection.js': ('inspection.js','text/javascript; charset=utf-8'),
                  '/field-timing.js': ('field-timing.js','text/javascript; charset=utf-8')}
        assets['/turn-review'] = ('diagnostics/turn-lock/index.html','text/html; charset=utf-8')
        if url.path in assets:
            name,mime = assets[url.path]
            return self.image_response(mime,(ROOT/name).read_bytes(),{})
        if url.path == '/preview.js':
            return self.image_response('text/javascript; charset=utf-8',self.server.preview_script,{})
        if url.path == '/api/inspection':
            store = self.server.progress
            with store.lock:
                summary = store.summary()
                if (url.query == 'timing=1' and store.binary_pilot and store.owner is not None
                        and store.timing_owner == (store.owner,store.epoch)):
                    summary['commits'] = dict(store.stable_commits)
            workflow=summary.get('workflow',{})
            side=workflow.get('active_side')
            stream=getattr(self.server,'stream',None)
            if (workflow.get('mode')=='binary_pilot' and side and stream
                    and not any(h.startswith(side) and row['state'] in ('installed','missing')
                                for h,row in summary['machine'].items())):
                live=stream.trial_live_frame()
                if (live and live['piece']==summary['piece']['id'] and live['side']==side
                        and live['active_from']==workflow['active_from']):
                    summary['live_sample']=live
            return self.json_response(200,summary)
        if url.path == '/api/inspection/photo':
            args = parse_qs(url.query)
            if 'mode' in args and args['mode'][0] != ('binary_pilot' if self.server.progress.binary_pilot else 'formal'):
                return self.send_error(404)
            try:
                jpeg = self.server.progress.evidence(int(args['piece'][0]),args['hole'][0],int(args['photo'][0]))
            except (KeyError, ValueError, OverflowError):
                jpeg = None
            if jpeg:
                mime = 'image/png' if jpeg.startswith(b'\x89PNG') else 'image/jpeg'
                return self.image_response(mime,jpeg,{})
            return self.send_error(404)
        return super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != '/api/inspection':
            return super().do_POST()
        if self.headers.get('Origin') not in (None, 'http://'+self.headers.get('Host','')):
            return self.send_error(403)
        if self.headers.get_content_type() != 'application/json':
            return self.send_error(415)
        try:
            size = int(self.headers.get('Content-Length',0))
            if not 0 < size <= 2048:
                return self.send_error(400)
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('无效的工件操作。')
            return self.json_response(200,self.server.progress.change(data))
        except Conflict as exc:
            return self.json_response(409,{'error':str(exc)})
        except (ValueError,TypeError) as exc:
            return self.json_response(400,{'error':str(exc)})
        except (sqlite3.Error,OSError) as exc:
            print('inspection storage:',exc,flush=True)
            return self.json_response(503,{'error':'工位无法保存记录，请稍后重试。'})
