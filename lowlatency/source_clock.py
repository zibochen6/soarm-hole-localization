"""Timestamp complete loopback preview packets using the Jetson's monotonic clock."""
import argparse
import json
import struct
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


class ClockHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        duration = self.path.removeprefix('/samples/')
        if not self.path.startswith('/samples/') or not duration.isdecimal() or not 1 <= int(duration) <= 45:
            return self.send_error(400)
        try:
            body = json.dumps(dict(frames(int(duration)))).encode()
        except (OSError, EOFError, struct.error) as error:
            return self.send_error(503, str(error))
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
            server.serve_forever()
    elif args.stream:
        for seq, stamp in frames(args.seconds):
            print(seq, stamp, flush=True)
        print('END', flush=True)
    else:
        print(json.dumps(dict(frames(args.seconds))), flush=True)

