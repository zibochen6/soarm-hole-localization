"""Local read-only trial. Touches neither the inspection state nor the collection manifest."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import cv2
import numpy as np
from predictor import Pilot, draw

ROOT = Path(__file__).resolve().parent
SOURCE = "http://127.0.0.1:18770/api/preview.jpg"

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self, status, mime, data, **headers):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        for key,value in headers.items():
            self.send_header(key, str(value))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        route=urlsplit(self.path).path
        if route=="/":
            return self.reply(200, "text/html; charset=utf-8", (ROOT/"trial.html").read_bytes())
        if route in self.server.examples:
            return self.reply(200,"image/jpeg",self.server.examples[route].read_bytes())
        if route!="/frame":
            return self.reply(404,"text/plain",b"not found")
        if not self.server.lock.acquire(timeout=.25):
            return self.reply(503,"text/plain",b"busy")
        try:
            with urlopen(SOURCE, timeout=2) as source:
                image=cv2.imdecode(np.frombuffer(source.read(),np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("camera frame unavailable")
            box,points,face,score=self.server.model.infer(image)
            ok,encoded=cv2.imencode(".jpg",draw(image,box,points),[cv2.IMWRITE_JPEG_QUALITY,82])
            if not ok:
                raise ValueError("encoding failed")
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            print(type(exc).__name__, str(exc)[:160], flush=True)
            return self.reply(503,"text/plain",b"frame unavailable")
        finally:
            self.server.lock.release()
        self.reply(200,"image/jpeg",encoded.tobytes(),**{"X-Face":face,
                   "X-Points":int((points[:,2]>=.5).sum()),"X-Box":int(box is not None)})

if __name__=="__main__":
    report=json.loads((ROOT/"evaluation/results.json").read_text())
    selected=report["selected"]
    model=Pilot(selected)
    # Initialize the CUDA context before accepting requests.
    model.infer(np.zeros((800,450,3),np.uint8))
    with ThreadingHTTPServer(("127.0.0.1",18772),Handler) as server:
        server.model=model
        server.lock=threading.Lock()
        server.examples={"/example/"+r["image"]:ROOT/"evaluation"/selected/"test"/r["image"] for r in report["test"]}
        print(f"{selected} ready at http://127.0.0.1:18772/",flush=True)
        server.serve_forever()
