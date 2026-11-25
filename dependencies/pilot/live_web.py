"""Read one shared camera stream, keep its newest packet, infer once for all viewers."""
import json
import os
import struct
import threading
import time
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from urllib.request import urlopen

import cv2
import numpy as np
from live_predict import HolePilot
from locator import ROOT
from track import follow

SOURCE="http://127.0.0.1:18770/api/preview"
RAW_SOURCE="http://127.0.0.1:18769/api/collection-frame"


def decode(data):
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape[0]*9 != image.shape[1]*16:
        raise ValueError("expected upright station camera frame")
    return cv2.resize(image,(450,800),interpolation=cv2.INTER_AREA)


class Stream:
    def __init__(self, model):
        self.model=model
        self.model_lock=threading.Lock()
        self.changed=threading.Condition()
        self.packet=None
        self.anchor=None
        self.rendered=None
        self.last_request=0.
        self.stop=threading.Event()
        self.version=0

    def read(self):
        while not self.stop.is_set():
            if time.monotonic()-self.last_request>6:
                self.stop.wait(.2)
                continue
            try:
                with urlopen(SOURCE, timeout=2) as feed:
                    while not self.stop.is_set() and time.monotonic()-self.last_request<=6:
                        seq,size=struct.unpack("!QI",feed.read(12))
                        if not 0<size<=4_000_000:
                            raise ValueError("invalid preview size")
                        data=feed.read(size)
                        if len(data)!=size:
                            raise EOFError()
                        with self.changed:
                            self.version+=1
                            self.packet=(self.version,seq,time.monotonic(),data)
                            self.changed.notify_all()
            except (OSError,EOFError,ValueError,struct.error,HTTPException):
                self.stop.wait(.25)

    def infer(self):
        last=-1
        while not self.stop.is_set():
            packet=self.latest(last)
            if packet is None:
                continue
            last,seq,received,data=packet
            if time.monotonic()-received>1:
                continue
            try:
                analysis=decode(data)
                with self.model_lock:
                    side,points=self.model.infer(analysis)
                gray=cv2.cvtColor(analysis,cv2.COLOR_BGR2GRAY)
                with self.changed:
                    self.anchor=(last,seq,received,gray,side,points)
            except (ValueError,RuntimeError,cv2.error) as e:
                print("frame inference:",e,flush=True)
                self.stop.wait(.15)

    def latest(self,last):
        with self.changed:
            ready=self.changed.wait_for(lambda:self.packet and self.packet[0]!=last,timeout=.4)
            return self.packet if ready else None

    def render(self):
        last=-1
        while not self.stop.is_set():
            packet=self.latest(last)
            if packet is None:
                continue
            last,seq,received,data=packet
            with self.changed:
                anchor=self.anchor
            side,points="U",[]
            key_seq=None
            if anchor and anchor[0]<=last and 0<=received-anchor[2]<1.75:
                _,key_seq,_,gray,side,points=anchor
                if anchor[0]!=last and points:
                    try:
                        current=cv2.cvtColor(decode(data),cv2.COLOR_BGR2GRAY)
                        points=follow(gray,current,points,stationary_only=received-anchor[2]>=1.1)
                    except (cv2.error,ValueError):
                        points=[]
                if not points:
                    side="U"
            payload=json.dumps(dict(seq=str(seq),keyframe=str(key_seq) if key_seq is not None else None,
                    side=side,points=points,width=450,height=800),separators=(',',':'))
            with self.changed:
                self.rendered=(last,received,payload,data)
                self.changed.notify_all()

    def frame(self,previous):
        with self.changed:
            self.last_request=time.monotonic()
            def fresh():
                return self.rendered and self.rendered[0]!=previous and time.monotonic()-self.rendered[1]<1.4
            return self.rendered if self.changed.wait_for(fresh,timeout=2.5) else None

    def capture(self):
        with urlopen(RAW_SOURCE, timeout=4) as response:
            if response.status != 200:
                raise ValueError("No fresh full-resolution frame")
            seq,w,h = struct.unpack("!QHH",response.read(12))
            if (w,h) not in ((2560,1440),(1440,2560)):
                raise ValueError("Unexpected camera dimensions")
            data = response.read(w*h*3)
        image = np.frombuffer(data,np.uint8).reshape(h,w,3)
        if w > h:
            image = cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
        h,w = image.shape[:2]
        small = cv2.resize(image,(450,800),interpolation=cv2.INTER_AREA)
        with self.model_lock:
            side,points = self.model.infer(small)
        groups = {hole: group['name'] for group in self.model.slots.values()
                  for hole in group['slots'] if hole}
        native = [dict(id=p['id'], method=p['method'], group=groups.get(p['id'],p['id']),
                       x=(p['x']+.5)*w/450-.5, y=(p['y']+.5)*h/800-.5) for p in points]
        ok, encoded = cv2.imencode('.png',image,[cv2.IMWRITE_PNG_COMPRESSION,2])
        if not ok:
            raise ValueError("Could not encode original frame")
        meta = dict(seq=str(seq),width=w,height=h,side=side,points=native)
        return encoded.tobytes(), json.dumps(meta,separators=(',',':'))


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        url=urlsplit(self.path)
        headers={}
        if url.path=="/":
            mime,data="text/html; charset=utf-8",(ROOT/"live.html").read_bytes()
        elif url.path=="/frame":
            prev=url.query.removeprefix("after=")
            out=self.server.stream.frame(int(prev) if prev.isdecimal() and len(prev)<17 else -1)
            if out is None:
                return self.send_error(503,"Waiting for a fresh camera frame")
            version,_,meta,data=out
            headers={"X-Hole-Frame":str(version),"X-Holes":meta}
            mime="image/jpeg"
        else:
            return self.send_error(404)
        self.image_response(mime,data,headers)

    def do_POST(self):
        if self.path != '/api/capture-frame':
            return self.send_error(404)
        if self.headers.get('Origin') not in (None, 'http://'+self.headers.get('Host','')):
            return self.send_error(403)
        try:
            data,meta = self.server.stream.capture()
        except (OSError, ValueError, RuntimeError, struct.error, HTTPException, cv2.error) as error:
            print("capture:",error,flush=True)
            return self.send_error(503,"Could not capture and locate a fresh original frame")
        self.image_response('image/png',data,{'X-Holes':meta})

    def image_response(self,mime,data,headers):
        self.send_response(200)
        for k,v in {"Content-Type":mime,"Content-Length":str(len(data)),
                    "X-SOARM-Hole-Model":self.server.model_version,
                    "Cache-Control":"no-store",**headers}.items():
            self.send_header(k,v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__=="__main__":
    cv2.setNumThreads(2)
    port = int(os.environ.get("SOARM_HOLE_PORT", "18773"))
    stream=Stream(HolePilot())
    stream.model.infer(np.zeros((800,450,3),np.uint8))
    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        server.stream=stream
        server.model_version = os.environ.get("SOARM_HOLE_MODEL_VERSION", "v1")
        for action in (stream.read,stream.infer,stream.render):
            threading.Thread(target=action,daemon=True).start()
        try:
            print(f"http://127.0.0.1:{port}/ ({server.model_version})",flush=True)
            server.serve_forever()
        finally:
            stream.stop.set()
