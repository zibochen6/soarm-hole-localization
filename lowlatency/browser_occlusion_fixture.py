"""Local UI timing fixture. Alternate a real visible hole and an opaque cover, including deliberately late labels."""
import json
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import cv2

HERE=Path(__file__).resolve().parent
row=next(r for r in json.loads((HERE.parent/'review/audit.json').read_text()) if r['truth'].get('L20',{}).get('state')=='visible')
base=cv2.imread(str(HERE.parent/'review'/row['photo']))
x,y=row['truth']['L20']['xy']
masked=base.copy()
cv2.rectangle(masked,(round(x)-15,round(y)-15),(round(x)+15,round(y)+15),(111,146,186),-1)
jpeg=[cv2.imencode('.jpg',im)[1].tobytes() for im in (base,masked)]
tick=.05
start=time.monotonic()
class Fixture(BaseHTTPRequestHandler):
    def send(self,t,b,headers=None):
        self.send_response(200)
        for k,v in {'Content-Type':t,'Content-Length':str(len(b)),'Cache-Control':'no-store',**(headers or {})}.items():
            self.send_header(k,v)
        self.end_headers()
        try:self.wfile.write(b)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_GET(self):
        u=urlsplit(self.path)
        if u.path=='/':return self.send('text/html; charset=utf-8',(HERE/'live.html').read_bytes())
        if u.path not in ('/points','/video'):return self.send_error(404)
        last=int(parse_qs(u.query).get('after',[-1])[0])
        if last>=0:
            time.sleep(max(0,start+(last+1)*tick-time.monotonic()))
        seq=int((time.monotonic()-start)/tick)
        covered=(seq//5)%2
        if u.path=='/video':
            return self.send('image/jpeg',jpeg[covered],{'X-Camera-Seq':str(seq),'X-Hole-Frame':str(seq),'X-Stream-ID':'local-test'})
        time.sleep(.075 if seq%10==4 else .006)
        pts=[] if covered else [dict(id='L20',x=x,y=y)]
        data=dict(seq=str(seq),version=seq,keyframe=str(seq),stream='local-test',side='U' if covered else 'L',
                  points=pts,width=450,height=800,anchor_age_ms=0)
        return self.send('application/json',json.dumps(data).encode())
    def log_message(self,*_):pass
ThreadingHTTPServer(('127.0.0.1',0 if __name__!='__main__' else 18784),Fixture).serve_forever()
