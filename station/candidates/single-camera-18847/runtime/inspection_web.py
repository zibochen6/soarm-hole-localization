"""Same-origin inspection UI and workpiece API, shared by the station and replay."""
import json
import sqlite3
import socket
import struct
import time
from urllib.parse import parse_qs, urlsplit

from inspection_progress import Conflict, ROOT
from review_session import REVIEW_EVIDENCE_SECONDS


def preview_script(path):
    # The frozen live page owns preview pairing, optical tracking, pause and capture.
    html = path.read_text()
    start = html.index('<script>') + len('<script>')
    shared = html[start:html.index('const delay=', start)]
    packet_parser = ROOT / 'preview_transport.js'
    return shared.encode() + packet_parser.read_bytes()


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
        if url.path == '/preview-packets.js':
            return self.image_response('text/javascript; charset=utf-8',self.server.preview_packets,{})
        if url.path == '/preview.js':
            return self.image_response('text/javascript; charset=utf-8',self.server.preview_script,{})
        if url.path == '/preview-stream':
            return self.stream_preview()
        if url.path == '/api/inspection/events':
            return self.stream_inspection(url.query == 'timing=1')
        if url.path == '/api/inspection':
            return self.json_response(200,self.inspection_summary(url.query == 'timing=1'))
        if url.path == '/api/inspection/review-image':
            args = parse_qs(url.query)
            image = self.server.progress.review_image(args.get('id', [None])[0])
            if image is None:
                return self.send_error(404)
            view = args.get('view', ['crop'])[0]
            if view == 'pair':
                payload = struct.pack('!I',len(image.crop)) + image.crop + image.overview
                remaining = max(0,round(1000*(REVIEW_EVIDENCE_SECONDS-(time.monotonic()-image.stamp))))
                return self.image_response('application/octet-stream',payload,{'X-Review-Remaining-Ms':str(remaining)})
            if view == 'overview':
                return self.image_response('image/jpeg',image.overview,{})
            return self.image_response('image/png',image.crop,{})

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

    def inspection_summary(self, timing):
        store = self.server.progress
        with store.lock:
            summary = store.summary()
            if timing and store.binary_pilot and store.owner is not None and store.timing_owner == (store.owner,store.epoch):
                summary['commits'] = dict(store.stable_commits)
        return summary

    def begin_stream(self, media_type):
        self.connection.settimeout(2)
        self.send_response(200)
        self.send_header('Content-Type', media_type)
        self.send_header('Cache-Control', 'no-store, no-transform')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True

    def stream_preview(self):
        stream = self.server.stream
        try:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
            self.begin_stream('application/octet-stream')
            after = -1
            while not stream.stop.is_set():
                item = stream.latest('packet', after)
                if item is None:
                    return
                after, seq, arrival, jpeg, sid = item
                meta = json.dumps(dict(version=after, stream=sid, arrival=arrival,
                                       model=self.server.model_version), separators=(',',':')).encode()
                self.wfile.write(struct.pack('!QII',seq,len(meta),len(jpeg)))
                self.wfile.write(meta)
                self.wfile.write(jpeg)
        except OSError:
            return

    def stream_inspection(self, timing):
        stop = self.server.stream.stop
        try:
            self.begin_stream('text/event-stream; charset=utf-8')
            last = None
            sent = time.monotonic()
            while not stop.is_set():
                payload = json.dumps(self.inspection_summary(timing),ensure_ascii=False,separators=(',',':')).encode()
                if payload != last:
                    self.wfile.write(b'data: '+payload+b'\n\n')
                    last, sent = payload, time.monotonic()
                elif time.monotonic()-sent >= 1:
                    self.wfile.write(b'event: heartbeat\ndata: 1\n\n')
                    sent = time.monotonic()
                stop.wait(.05)
        except OSError:
            return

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
