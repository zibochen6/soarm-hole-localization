"""Read the optional full-resolution loopback endpoint of the inspection worker."""
import json
from http.client import HTTPException
import struct
import threading
import time
from urllib.request import urlopen

import numpy as np

URL = "http://127.0.0.1:18769/api/collection-frame"
PREVIEW_URL = URL.rsplit("/", 1)[0] + "/preview"
HEADER = struct.Struct("!QHH")


def available():
    try:
        with urlopen(URL+"?info=1",timeout=1) as res:
            return res.read(64)==b"soarm-raw-bgr-v1"
    except (OSError, HTTPException):
        return False


def inspection_online():
    try:
        with urlopen(URL.rsplit("/", 1)[0]+"/preview-info", timeout=1) as res:
            state = json.load(res)
            return state.get("camera_fps", 0) > 0
    except (ValueError, OSError, HTTPException):
        return False


class WaitingCamera:
    def snapshot(self):
        return None, -1, 0, False, 0, "等待检测服务共享原帧"

    def stop(self):
        pass


class SharedCamera:
    def __init__(self):
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.latest = (None,-1,0,False,0,"")
        self.worker = threading.Thread(target=self.run,daemon=True)
        self.worker.start()

    def run(self):
        seq = -1
        while not self.done.is_set():
            tick = time.monotonic()
            try:
                with urlopen(URL+f"?after={seq}",timeout=2) as res:
                    if res.status != 204:
                        seq,w,h = HEADER.unpack(res.read(HEADER.size))
                        if (w,h) not in ((2560,1440),(1440,2560)):
                            raise ValueError("原帧分辨率不符")
                        data = res.read(w*h*3)
                        image = np.frombuffer(data,np.uint8).reshape((h,w,3))
                        with self.lock:
                            self.latest = (image,seq,time.monotonic(),True,0,"")
            except (ValueError,OSError,HTTPException,struct.error):
                with self.lock:
                    self.latest = (None,-1,0,False,0,"")
                seq = -1
                self.done.wait(.6)
            self.done.wait(max(0,.1-(time.monotonic()-tick)))

    def snapshot(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.done.set()
        self.worker.join()
