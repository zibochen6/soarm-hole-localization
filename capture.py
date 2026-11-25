"""Collect original Jetson camera pixels and operator-measured pose in independent sessions."""
import argparse
import json
import math
import os
import re
import shutil
import struct
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "field"
LOCK = threading.Lock()
ROLES = ("train", "val", "blind", "unmeasured")
MODES = ("static", "turn", "wire", "hand", "out")


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    other = path.with_suffix(".tmp")
    other.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    other.replace(path)


def new_session(role):
    if role not in ROLES:
        raise ValueError("请选择采集轮次")
    folder = DATA / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    meta = dict(session=folder.name, role=role, created_at=now())
    save_json(folder / "session.json", meta)
    return meta


def camera():
    with urlopen("http://127.0.0.1:18769/api/collection-frame", timeout=4) as r:
        seq, w, h = struct.unpack("!QHH", r.read(12))
        if (w, h) not in {(1440, 2560), (2560, 1440)}:
            raise ValueError("相机分辨率异常")
        img = np.frombuffer(r.read(w*h*3), np.uint8).reshape(h,w,3)
    if w > h:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return seq, img


def capture(params, seconds=4.0):
    sid = str(params["session"])
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", sid):
        raise ValueError("采集轮次无效")
    session = json.loads((DATA / sid / "session.json").read_text())
    side, mode = params["side"], params["mode"]
    if mode not in MODES or side not in ("L","R","U") or (side=="U" and session["role"]!="unmeasured"):
        raise ValueError("姿态标签不完整")
    yaw = pitch = None
    if session["role"] != "unmeasured":
        if params.get("measured") is not True:
            raise ValueError("请按现场刻度确认起始角度")
        yaw, pitch = (float(params[name]) for name in ("yaw","pitch"))
        if not all(math.isfinite(x) and abs(x)<=45 for x in (yaw,pitch)):
            raise ValueError("角度超出采集范围")
    if shutil.disk_usage(DATA).free < 1_000_000_000:
        raise ValueError("磁盘空间不足")
    name = uuid.uuid4().hex[:12]
    folder = DATA / sid / (name+".partial")
    folder.mkdir()
    try:
        start=time.monotonic(); rows=[]; seen=set()
        while time.monotonic()-start < seconds:
            t=time.monotonic(); seq, img=camera(); received=time.monotonic()
            if seq not in seen:
                filename=f"{seq}.jpg"
                if not cv2.imwrite(str(folder/filename),img,[cv2.IMWRITE_JPEG_QUALITY,96]):
                    raise IOError("相机原图保存失败")
                rows.append(dict(seq=str(seq),file=filename,time_s=round(received-start,4),utc=now()))
                seen.add(seq)
            time.sleep(max(0,.12-(time.monotonic()-t)))
        if len(rows)<2:
            raise ValueError("相机未返回连续新帧")
        meta=dict(**session, clip=name, side=side, mode=mode, yaw=yaw, pitch=pitch,
                  angle_source="operator_start" if yaw is not None else None,
                  size=[1440,2560], frames=rows)
        save_json(folder/"clip.json",meta)
        folder.rename(folder.with_suffix(""))
        return dict(session=sid,clip=name,frames=len(rows),size=meta["size"],first=rows[0]["seq"],last=rows[-1]["seq"])
    except BaseException:
        shutil.rmtree(folder,ignore_errors=True)
        raise


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, data):
        self.send_response(status); self.send_header("Content-Type",mime); self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path=="/":
            return self.reply(200,"text/html; charset=utf-8",(ROOT/"capture.html").read_bytes())
        if self.path=="/preview":
            try:
                with urlopen("http://127.0.0.1:18773/frame",timeout=4) as r:
                    return self.reply(200,"image/jpeg",r.read())
            except OSError:
                return self.send_error(503)
        self.send_error(404)

    def do_POST(self):
        if self.headers.get("Origin") not in (None,"http://"+self.headers.get("Host","")):
            return self.send_error(403)
        if self.path not in ("/session","/clip"): return self.send_error(404)
        if not LOCK.acquire(blocking=False): return self.send_error(409,"Already recording")
        try:
            length=int(self.headers.get("Content-Length",0))
            if not 0<length<=4096: raise ValueError("请求长度无效")
            params=json.loads(self.rfile.read(length))
            result=new_session(params["role"]) if self.path=="/session" else capture(params)
            self.reply(200,"application/json",json.dumps(result).encode())
        except (ValueError,KeyError,OSError,struct.error) as e:
            self.reply(400,"application/json",json.dumps({"error":str(e)},ensure_ascii=False).encode())
        finally:
            LOCK.release()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sample-unmeasured",action="store_true")
    args=parser.parse_args(); cv2.setNumThreads(2)
    if args.sample_unmeasured:
        session=new_session("unmeasured")
        print(capture(dict(session=session["session"],side="U",mode="static")))
    else:
        ThreadingHTTPServer(("127.0.0.1",18779),Handler).serve_forever()
