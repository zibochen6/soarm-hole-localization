"""Local guided capture. Media is published only after encoding/validation."""
import argparse
import fcntl
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
# The collection page reports stream availability and recovery explicitly.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
from poe_preview import Camera, resolve_url, cv2
import shared_camera

POSES = {"straight": "伸直", "bent": "弯肘", "raised": "夹爪抬起"}
SIDES = {"L": "左面", "R": "右面"}
ACTIONS = {"move": "平移、靠近再退回", "turn": "手遮挡、移开后翻面"}
PHOTOS = {f"{s}-{p}": face + " · " + pose for p, pose in POSES.items() for s, face in SIDES.items()}
CLIPS = {f"{s}-{p}-{a}": " · ".join([face, pose, action]) for s, face in SIDES.items()
         for p, pose in POSES.items() for a, action in ACTIONS.items()}
CLIPS.update(background="空背景", hand="仅手入画")


def atomic(path, data):
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_bytes(data)
    staging.replace(path)


def uid():
    return uuid.uuid4().hex


def upright(frame):
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) if frame.shape[1] > frame.shape[0] else frame


def encode(fmt, frame, options=()):
    ok, pixels = cv2.imencode(fmt, frame, options)
    if not ok:
        raise ValueError("图像编码失败")
    return pixels.tobytes()


class Collector:
    def __init__(self, root, camera):
        self.root = root
        self.camera = camera
        self.lock = threading.RLock()
        self.current = (root / ".active").read_text().strip() if (root / ".active").exists() else ""
        self.record = None
        self.notice = ""
        self.closing = False
        self.preview_lock = threading.Lock()
        self.preview_seq = -1
        self.preview_bytes = None

    def manifest(self):
        return json.loads((self.root / self.current / "manifest.json").read_text())

    def save(self, doc):
        atomic(self.root / self.current / "manifest.json", json.dumps(doc, ensure_ascii=False, indent=2).encode())

    def space(self):
        return shutil.disk_usage(self.root).free

    def check_space(self):
        if self.space() < 512 * 1024 ** 2:
            raise ValueError("剩余空间不足 512 MiB，请更换采集目录或腾出空间")

    def frame(self):
        frame, seq, received, connected, *_ = self.camera.snapshot()
        if frame is None or not connected or time.monotonic() - received > 2:
            raise ValueError("相机没有新画面，请等待重连")
        if frame.shape[:2] not in ((2560, 1440), (1440, 2560)):
            raise ValueError("输入未达到工位原始分辨率 2560×1440")
        return frame, seq

    def preview(self):
        with self.preview_lock:
            frame, seq = self.frame()
            if seq != self.preview_seq:
                h, w = frame.shape[:2]
                ratio = min(1, 800 / max(h, w))
                small = cv2.resize(frame, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
                self.preview_bytes = encode(".jpg", upright(small), [cv2.IMWRITE_JPEG_QUALITY, 80])
                self.preview_seq = seq
            return seq, self.preview_bytes

    def state(self):
        with self.lock:
            sessions = []
            for path in sorted(self.root.glob("*/manifest.json"), reverse=True):
                doc = json.loads(path.read_text())
                sessions.append({k: doc[k] for k in ("id", "specimen", "batch", "operator")})
            record = self.record
            try:
                self.frame()
                ready = True
            except ValueError:
                ready = False
            return dict(session=self.manifest() if self.current else None, sessions=sessions,
                        recording=None if not record else dict(slot=record["slot"], id=record["id"],
                        elapsed=round(time.monotonic()-record["start"], 1), seconds=record["seconds"]),
                        camera=ready, free_gib=round(self.space()/1024**3, 1), root=str(self.root),
                        notice=self.notice, photos=PHOTOS, clips=CLIPS)

    def complete(self, name, kind, slot, **metadata):
        doc = self.manifest()
        doc["items"].append(dict(file=name, kind=kind, slot=slot, timestamp=time.time(), **metadata))
        doc["selected"][slot if kind == "photo" else "clip-" + slot] = name
        self.save(doc)

    def action(self, route, data):
        with self.lock:
            if self.closing:
                raise ValueError("采集服务正在退出")
            if route == "stop":
                if self.record and self.record["id"] == data.get("recording"):
                    self.record["stop"].set()
                return
            if self.record:
                raise ValueError("正在录像，请先结束当前录像")
            if route == "new":
                fields = {k: str(data.get(k, "")).strip()[:80] for k in ("specimen","operator","batch")}
                if not all(fields.values()):
                    raise ValueError("请填写工件、操作者和批次")
                self.check_space()
                ident = time.strftime("%Y%m%d-%H%M%S-") + uid()[:8]
                (self.root / ident).mkdir()
                self.current = ident
                self.save(dict(id=ident, **fields, selected={}, items=[]))
            elif route == "resume":
                ident = data.get("id", "")
                if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", ident) or not (self.root/ident/"manifest.json").is_file():
                    raise ValueError("找不到该会话")
                self.current = ident
            else:
                if not self.current or data.get("session") != self.current:
                    raise ValueError("会话已切换，请刷新后再操作")
                self.check_space()
                frame, _ = self.frame()
                slot = data.get("slot")
                partial = isinstance(slot, str) and re.fullmatch(r"partial-[a-f0-9]{32}", slot)
                if route == "photo" and (partial or slot in PHOTOS):
                    if partial and slot in self.manifest()["selected"]:
                        return
                    name = slot + "-" + uid()[:10] + ".png"
                    img = upright(frame)
                    atomic(self.root/self.current/name, encode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1]))
                    self.complete(name, "photo", slot, width=img.shape[1], height=img.shape[0])
                    self.notice = "局部照片已保存" if partial else "基准照已保存"
                elif route == "record" and slot in CLIPS:
                    seconds = int(data.get("seconds", 20))
                    if not 2 <= seconds <= 120:
                        raise ValueError("录像时长应为 2–120 秒")
                    rec = dict(slot=slot, seconds=seconds, start=time.monotonic(), stop=threading.Event(), id=uid())
                    self.record = rec
                    self.notice = ""
                    rec["thread"] = threading.Thread(target=self.write_clip, args=(rec,))
                    rec["thread"].start()
                else:
                    raise ValueError("未知采集动作")
                return
            atomic(self.root/".active", self.current.encode())
            self.notice = ""

    def write_clip(self, rec):
        name = rec["slot"] + "-" + rec["id"][:10] + ".mkv"
        folder = self.root/self.current
        partial = folder/(name + ".partial")
        proc = None
        count = 0
        last_seq = -1
        try:
            proc = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-f","image2pipe",
                "-use_wallclock_as_timestamps","1","-framerate","1000","-probesize","32",
                "-analyzeduration","0","-c:v","mjpeg","-i","pipe:0","-map","0:v","-c:v","copy",
                "-vsync","0","-f","matroska",str(partial)], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            while not rec["stop"].is_set() and time.monotonic()-rec["start"] < rec["seconds"]:
                tick = time.monotonic()
                self.check_space()
                frame, seq = self.frame()
                if seq != last_seq:
                    img = upright(frame)
                    proc.stdin.write(encode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94]))
                    last_seq = seq
                    count += 1
                rec["stop"].wait(max(0, .10-(time.monotonic()-tick)))
            proc.stdin.close()
            if proc.wait(timeout=6) or count < 2:
                raise ValueError("录像过短或编码失败")
            info = subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration",
                "-of","default=nw=1:nk=1",str(partial)], timeout=4)
            duration = float(info.strip())
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("录像校验失败")
            with self.lock:
                if self.closing:
                    raise ValueError("退出时中止了本段录像")
                partial.replace(folder/name)
                self.complete(name, "clip", rec["slot"], duration=round(duration,3), frames=count,
                              width=img.shape[1],height=img.shape[0])
                self.notice = f"录像已保存 · {duration:.1f} 秒"
        except Exception as exc:
            with self.lock:
                self.notice = f"本段未保存 · {exc}" if isinstance(exc, ValueError) else "本段未保存 · 请检查相机、磁盘和 FFmpeg"
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            partial.unlink(missing_ok=True)
            with self.lock:
                self.record = None

    def close(self):
        with self.lock:
            self.closing = True
            rec = self.record
            if rec:
                rec["stop"].set()
        if rec:
            rec["thread"].join()
        self.camera.stop()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def reply(self, code, obj):
        self.send_data(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode())

    def stream_preview(self, app):
        self.connection.settimeout(0.8)
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.end_headers()
        try:
            if isinstance(app.camera, shared_camera.SharedCamera):
                # The inspection worker already encodes an upright, unannotated preview.
                try:
                    upstream = urlopen(shared_camera.PREVIEW_URL, timeout=2)
                except (OSError, HTTPException):
                    upstream = None
                if upstream is not None:
                    with upstream:
                        while not app.closing and (chunk := upstream.read1(65536)):
                            self.wfile.write(chunk)
                    return
            # Standalone RTSP and workers without a preview stream use the same wire format.
            previous = -1
            while not app.closing:
                seq, jpeg = app.preview()
                if seq != previous:
                    self.wfile.write(struct.pack("!QI", seq, len(jpeg)) + jpeg)
                    previous = seq
                time.sleep(.012)
        except (OSError, HTTPException, ValueError):
            return

    def do_GET(self):
        app = self.server.app
        route = urlsplit(self.path).path
        if route == "/api/state":
            self.reply(200, app.state())
        elif route == "/api/preview":
            self.stream_preview(app)
        elif route == "/video.js":
            player = HERE.parent / "src" / "inspection_debug_ui" / "video.js"
            self.send_data(200, "application/javascript", player.read_bytes())
        elif route == "/api/preview.jpg":
            try:
                self.send_data(200, "image/jpeg", app.preview()[1])
            except ValueError as exc:
                self.reply(503, dict(error=str(exc)))
        elif route in ("/","/style.css","/app.js"):
            name, kind = {"/":("index.html","text/html; charset=utf-8"),"/style.css":("style.css","text/css"),
                          "/app.js":("app.js","application/javascript")}[route]
            self.send_data(200, kind, (HERE/"web"/name).read_bytes())
        elif match := re.fullmatch(r"/photo/([0-9]{8}-[0-9]{6}-[a-f0-9]{8})/((?:[LR]-(?:straight|bent|raised)|partial-[0-9a-f]{32})-[0-9a-f]{10}\.png)", route):
            path = app.root.joinpath(*match.groups())
            if path.is_file():
                self.send_data(200,"image/png",path.read_bytes())
            else:
                self.reply(404, {})
        else:
            self.reply(404, {})

    def do_POST(self):
        try:
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if not re.fullmatch(r"(localhost|127\.0\.0\.1)(:\d+)?", host) or (origin and origin != "http://"+host):
                raise ValueError("请通过本机采集页面操作")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("需要 JSON")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("无效请求")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("无效请求")
            self.server.app.action(self.path.removeprefix("/api/"),data)
            self.reply(200, dict(ok=True))
        except (ValueError, TypeError, OSError) as exc:
            self.reply(409, dict(error=str(exc)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=18770)
    parser.add_argument("--sessions-dir",type=Path,default=HERE/"sessions")
    parser.add_argument("--no-browser",action="store_true")
    args = parser.parse_args()
    for binary in ("ffmpeg","ffprobe"):
        if not shutil.which(binary):
            parser.error(f"缺少 {binary}")
    root = args.sessions_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    lock = (root/".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(1,"同一采集目录已有服务运行\n")
    use_shared = shared_camera.available()
    waiting = not use_shared and shared_camera.inspection_online()
    done = threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_: done.set())
    cv2.setNumThreads(2)
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        if use_shared:
            camera = shared_camera.SharedCamera()
            print("取流方式：18769 本机共享原帧")
        elif waiting:
            camera = shared_camera.WaitingCamera()
            print("18769 正在取流，等待其共享原帧接口就绪。采集页会自动连接。")
        else:
            camera = Camera(resolve_url(None))
            print("取流方式：相机 RTSP 主码流")
        server.app = Collector(root,camera)
        server.timeout = 0.25
        address = f"http://127.0.0.1:{server.server_port}"
        print(f"采集页 {address}\n保存目录 {root}\n按 Ctrl+C 退出")
        if not args.no_browser and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            threading.Thread(target=webbrowser.open,args=(address,),daemon=True).start()
        next_probe = time.monotonic() + 5
        last_online = time.monotonic()
        warned = False
        try:
            while not done.is_set():
                server.handle_request()
                if not use_shared and time.monotonic() >= next_probe:
                    next_probe = time.monotonic() + 5
                    if shared_camera.available():
                        old = server.app.camera
                        server.app.camera = shared_camera.SharedCamera()
                        use_shared = True
                        old.stop()
                        print("已切换到 18769 本机共享原帧", flush=True)
                    elif waiting:
                        if shared_camera.inspection_online():
                            last_online = time.monotonic()
                        elif time.monotonic() - last_online > 20:
                            server.app.camera = Camera(resolve_url(None))
                            waiting = False
                            print("检测服务已离线，改用相机 RTSP 主码流", flush=True)
                    elif not warned and not server.app.camera.snapshot()[3]:
                        warned = True
                        print("尚未收到主码流。将继续检查相机及 18769 的共享原帧接口。", flush=True)
        finally:
            server.app.close()
    print("采集已停止，相机和端口已释放")


if __name__ == "__main__":
    main()
