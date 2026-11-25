"""Loopback-only v7 live staging using the same full-resolution pixels for inference and tracking."""
import json
import os
import sys
import threading
import struct
from http.client import HTTPException
import time
from pathlib import Path
from http.server import ThreadingHTTPServer

import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),os.environ.get("SOARM_PILOT","/pilot")]
from capture import camera
from live_web import Stream, Handler
from guard import GuardedPilot as HolePilot
from continuity import BoardContinuity


class NativeStream(Stream):
    def capture(self):
        seq, image = camera()
        height, width = image.shape[:2]
        with self.model_lock:
            side, points = self.model.infer(image)
        groups = {n: group["name"] for group in self.model.slots.values() for n in group["slots"] if n}
        native_points = [dict(id=p["id"], group=groups[p["id"]], method=p["method"],
                              x=(p["x"]+.5)*width/450-.5, y=(p["y"]+.5)*height/800-.5) for p in points]
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION,2])
        if not ok:
            raise ValueError("Original frame PNG encoding failed")
        return encoded.tobytes(), json.dumps(dict(seq=str(seq), width=width, height=height,
                                                   side=side, points=native_points), separators=(",",":"))

    def infer(self):
        # Render from the camera's JPEG preview feed. Fetch native pixels only for model anchors.
        previous_seq = None
        while not self.stop.is_set():
            if time.monotonic()-self.last_request>6:
                self.stop.wait(.15)
                continue
            try:
                started = time.monotonic()
                seq,native = camera()
                if seq==previous_seq:
                    self.stop.wait(.03)
                    continue
                previous_seq=seq
                gray=cv2.cvtColor(cv2.resize(native,(450,800),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                with self.changed:
                    if not self.changed.wait_for(lambda:self.packet and self.packet[1]>=seq,timeout=.5):
                        continue
                    version,preview_seq,received,_ = self.packet
                # A skipped JPEG sequence has no exact preview counterpart. Force pixel tracking
                # on the first later JPEG and never attach a center to an earlier JPEG.
                marker = version if preview_seq==seq else version-.5
                acquired = received if preview_seq==seq else min(started,received)
                with self.model_lock:
                    out=self.model.detailed(native,rule=self.model.rule)
                    out=self.continuity.confirm(gray,out,acquired)
                with self.changed:
                    self.anchor=(marker,seq,acquired,gray,out["side"],out["points"])
            except (OSError,ValueError,RuntimeError,cv2.error,EOFError,struct.error,HTTPException) as e:
                print("native anchor",e,flush=True)
                self.stop.wait(.15)


if __name__=="__main__":
    cv2.setNumThreads(2);selection=json.loads((ROOT/"selection.json").read_text())
    class Frozen(HolePilot):
        def infer(self,native):
            d=self.detailed(native,rule=selection["rule"]);return d["side"],d["points"]
    model=Frozen(ROOT/"best.pt",ROOT/"schema.json",device=0)
    model.rule=selection["rule"]
    stream=NativeStream(model)
    stream.continuity=BoardContinuity(model.groups)
    with ThreadingHTTPServer(("127.0.0.1",18780),Handler) as server:
        server.stream=stream;server.model_version="v7-candidate"
        for action in (stream.read,stream.infer,stream.render):threading.Thread(target=action,daemon=True).start()
        try:server.serve_forever()
        finally:stream.stop.set()
