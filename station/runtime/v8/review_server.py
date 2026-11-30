"""Local same-frame review and independent capture on the Jetson."""
import json
import os
import shutil
import struct
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import cv2

HERE = Path(__file__).resolve().parent
V7 = Path(os.environ.get('SOARM_V7', HERE.parent / 'soarm-hole-v7-20261124'))
sys.path.insert(0, str(V7))
from capture import camera

BUSY = threading.Lock()
SOURCE = 'http://127.0.0.1:18770/api/preview'

def preview_frames(folder, started, until, result, errors):
    try:
        with urlopen(SOURCE, timeout=3) as stream:
            while time.monotonic() < until:
                seq, size = struct.unpack('!QI', stream.read(12))
                if not 0 < size <= 4000000: raise ValueError('invalid preview')
                data = stream.read(size)
                if len(data) != size: raise EOFError('incomplete preview')
                if result and result[-1]['seq'] == str(seq): continue
                received = time.monotonic() - started
                (folder / f'{seq}.jpg').write_bytes(data)
                result.append(dict(seq=str(seq), time_s=round(received,5)))
    except Exception as exc: errors.append(str(exc))

def record(side, role):
    if side not in ('L','R') or role not in ('val','blind'): raise ValueError('请选择本轮的面和用途')
    if shutil.disk_usage(HERE).free < 1_000_000_000: raise ValueError('空间不足')
    cap = HERE / 'independent'
    cap.mkdir(exist_ok=True)
    sid = datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
    folder = cap / (sid+'.partial')
    (folder/'preview').mkdir(parents=True)
    (folder/'native').mkdir()
    start = time.monotonic()
    previews, frames, errors = [], [], []
    worker = threading.Thread(target=preview_frames, args=(folder/'preview',start,start+12,previews,errors))
    worker.start()
    try:
        while time.monotonic()-start < 12:
            seq, image = camera()
            stamp = time.monotonic()-start
            if frames and frames[-1]['seq']==str(seq): continue
            if not cv2.imwrite(str(folder/'native'/f'{seq}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY,96]):
                raise OSError('原图保存失败')
            frames.append(dict(seq=str(seq),time_s=round(stamp,5)))
        worker.join()
        if errors or len(frames)<2 or len(previews)<2: raise ValueError('采集未完成 '+str(errors))
        meta=dict(session=sid,role=role,side=side,mode='static-turn-hand',yaw=None,pitch=None,
                  created_at=datetime.now(timezone.utc).isoformat(),frames=frames,preview=previews)
        (folder/'clip.json').write_text(json.dumps(meta,ensure_ascii=False))
        folder.rename(cap/sid)
        return dict(session=sid,native=len(frames),preview=len(previews),role=role,side=side)
    finally:
        worker.join()
        if folder.exists(): shutil.rmtree(folder)

class Handler(BaseHTTPRequestHandler):
    def send(self, status, mime, body):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try: self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError): pass

    def do_GET(self):
        path=urlsplit(self.path).path
        if path.startswith('/trace/'):
            seq=path.removeprefix('/trace/')
            if seq.isdecimal() and len(seq)<=12:
                file=HERE/'review/traces'/(seq+'.json')
                if file.is_file():return self.send(200,'application/json',file.read_bytes())
            return self.send_error(404)
        if path in ('/quality','/series/regression.json','/series/val.json','/series/blind.json','/series/archive.json'):
            file=HERE/'review'/('quality.html' if path=='/quality' else path[1:])
            if file.exists():return self.send(200,'text/html; charset=utf-8' if path=='/quality' else 'application/json',file.read_bytes())
            if path=='/quality':return self.send(200,'text/plain; charset=utf-8','成绩汇总准备中。'.encode())
            return self.send(200,'application/json',b'[]')
        if path.startswith('/sample/'):
            bits=path.removeprefix('/sample/').split('/')
            if bits[0]=='old' and bits[1:2] in (['photos'],['video']):
                root=(V7/'review').resolve()
            elif bits[0]=='independent' and len(bits)==4 and bits[2]=='native':
                root=(HERE/'independent').resolve()
            else:return self.send_error(404)
            file=root.joinpath(*bits[1:]).resolve()
            if root in file.parents and file.suffix=='.jpg' and file.is_file():return self.send(200,'image/jpeg',file.read_bytes())
            return self.send_error(404)
        if path in ('/','/compare','/capture','/review.json'):
            dest=HERE/('capture.html' if path=='/capture' else 'review/results.json' if path=='/review.json' else 'compare.html')
            if not dest.is_file() and path=='/review.json': return self.send(200,'application/json',b'[]')
            if dest.is_file(): return self.send(200,'application/json' if path.endswith('.json') else 'text/html; charset=utf-8',dest.read_bytes())
        if path=='/rounds':
            completed=[]
            for item in sorted((HERE/'independent').glob('*/clip.json')):
                if item.parent.suffix=='.partial': continue
                d=json.loads(item.read_text())
                completed.append(dict(session=d['session'],side=d['side'],role=d['role'],frames=len(d['frames'])))
            return self.send(200,'application/json',json.dumps(completed).encode())
        if path=='/preview':
            try:
                with urlopen(SOURCE,timeout=3) as stream:
                    _,size=struct.unpack('!QI',stream.read(12))
                    if not 0<size<=4000000: raise ValueError('preview size')
                    return self.send(200,'image/jpeg',stream.read(size))
            except (OSError,ValueError,struct.error): return self.send_error(503)
        if path.startswith('/image/'):
            name=path[7:]
            if name.isdecimal() and len(name)<=12:
                file=HERE/'review'/'images'/(name+'.jpg')
                if file.is_file(): return self.send(200,'image/jpeg',file.read_bytes())
        self.send_error(404)

    def do_POST(self):
        if self.path!='/record': return self.send_error(404)
        if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')): return self.send_error(403)
        if not BUSY.acquire(False): return self.send(409,'application/json',json.dumps({'error':'正在录制'}).encode())
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=1024: raise ValueError('invalid length')
            data=json.loads(self.rfile.read(size))
            out=record(data['side'],data['role'])
            self.send(200,'application/json',json.dumps(out).encode())
        except (ValueError,KeyError,OSError,EOFError,struct.error) as e:
            self.send(400,'application/json',json.dumps({'error':str(e)}).encode())
        finally: BUSY.release()

if __name__=='__main__':
    cv2.setNumThreads(2)
    ThreadingHTTPServer(('127.0.0.1',18782),Handler).serve_forever()
