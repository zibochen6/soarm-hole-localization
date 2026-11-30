"""Photo-only entry point for the SOARM shared PoE camera."""
import argparse
import fcntl
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import signal
import threading
import time

from collection import Collector, Handler, HERE, cv2, shared_camera


class PhotoCollector(Collector):
    def photo_status(self):
        with self.lock:
            items = self.manifest()["items"] if self.current else []
            return {"count": sum(item["kind"] == "photo" for item in items)}

    def action(self, route, data):
        slot = data.get("slot")
        if route != "photo" or not isinstance(slot, str) or not re.fullmatch(r"partial-[a-f0-9]{32}", slot):
            raise ValueError("无效的拍照请求")
        with self.lock:
            first = not self.current
            if first:
                self.frame()
                self.start_session()
                print(f"本次照片保存在 {self.root / self.current}", flush=True)
            super().action("photo", {"session": self.current, "slot": slot})

    def start_session(self):
        super().action("new", {
            "specimen": "arm-01",
            "operator": "photo-capture",
            "batch": time.strftime("photo-%Y%m%d-%H%M%S"),
        })


class PhotoHandler(Handler):
    def do_GET(self):
        if self.path == "/":
            self.send_data(200, "text/html; charset=utf-8", (HERE / "web/photo.html").read_bytes())
        elif self.path == "/api/photo-status":
            self.reply(200, self.server.app.photo_status())
        elif self.path in ("/api/preview", "/video.js"):
            super().do_GET()
        else:
            self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18774)
    parser.add_argument("--sessions-dir", type=Path, default=HERE / "photo-sessions")
    args = parser.parse_args()
    root = args.sessions_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    cv2.setNumThreads(2)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "同一拍照目录已有服务运行\n")
        with ThreadingHTTPServer(("127.0.0.1", args.port), PhotoHandler) as server:
            server.app = PhotoCollector(root, shared_camera.SharedCamera())
            server.timeout = 0.25
            current = server.app.current
            message = f"继续采集 {root / current}" if current else f"保存目录 {root}\n拍第一张时创建本次会话"
            print(f"{message}\n按 Ctrl+C 退出", flush=True)
            try:
                while not done.is_set():
                    server.handle_request()
            finally:
                server.app.close()


if __name__ == "__main__":
    main()
