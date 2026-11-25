"""Timestamp complete loopback preview packets using the Jetson's monotonic clock."""
from collections import deque
import argparse
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from urllib.request import urlopen


def frames(seconds):
    end = time.monotonic() + seconds
    previous = None
    with urlopen('http://127.0.0.1:18770/api/preview', timeout=5) as feed:
        while time.monotonic() < end:
            seq, size = struct.unpack('!QI', feed.read(12))
            if not 0 < size <= 4_000_000 or len(feed.read(size)) != size:
                raise EOFError('Incomplete camera packet')
            if seq != previous:
                yield seq, time.monotonic()
                previous = seq


class Window:
    def __init__(self):
        self.recent = deque(maxlen=2400)
        self.condition = threading.Condition()
        self.keep_alive = 0.

    def since(self, stamp):
        with self.condition:
            self.keep_alive = time.monotonic() + 55
            self.condition.notify_all()
            return {seq: t for seq, t in self.recent if t > stamp}

    def record(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.keep_alive > time.monotonic())
            try:
                for seq, stamp in frames(3600):
                    with self.condition:
                        if stamp >= self.keep_alive:
                            break
                        self.recent.append((seq, stamp))
            except (OSError, EOFError, struct.error):
                time.sleep(.1)


class ClockHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        uri = urlsplit(self.path)
        if uri.path != '/recent':
            return self.send_error(404)
        try:
            stamp = float(parse_qs(uri.query).get('since', ['0'])[0])
        except ValueError:
            return self.send_error(400)
        body = json.dumps(self.server.window.since(stamp)).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('seconds', type=float, nargs='?')
    mode.add_argument('--serve', type=int, metavar='LOOPBACK_PORT')
    parser.add_argument('--stream', action='store_true')
    args = parser.parse_args()
    if args.serve:
        with ThreadingHTTPServer(('127.0.0.1', args.serve), ClockHandler) as server:
            server.window = Window()
            threading.Thread(target=server.window.record, daemon=True).start()
            server.serve_forever()
    elif args.stream:
        for seq, stamp in frames(args.seconds):
            print(seq, stamp, flush=True)
        print('END', flush=True)
    else:
        print(json.dumps(dict(frames(args.seconds))), flush=True)

