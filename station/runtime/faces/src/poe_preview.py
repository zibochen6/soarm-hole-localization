#!/usr/bin/env python3
"""在 Jetson 桌面窗口里实时预览 PoE 相机画面（RTSP 取流，不转码、不缩放原始数据）。

用法：
    ./start-inspection.sh preview
    ./start-inspection.sh preview --display :10
    ./start-inspection.sh preview --url rtsp://camera-host/stream

按键：
    f  适应窗口   1  原尺寸 1:1   q/Esc  退出
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

# FFmpeg 后台用 TCP 收流，减少 UDP 丢包和重排造成的卡顿。
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402  (必须在设置 FFmpeg 选项之后导入)
import numpy as np  # noqa: E402

WINDOW = "SOARM 相机预览"
DEFAULT_ENV = Path(__file__).resolve().parents[2] / "jetson-worktime" / ".env"


def read_env_value(path, key):
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip().strip("'\"")
    except OSError:
        pass
    return None


def resolve_url(explicit):
    if explicit:
        return explicit
    if os.environ.get("RTSP_URL"):
        return os.environ["RTSP_URL"]
    configured_env = os.environ.get("SOARM_CAMERA_ENV_FILE")
    env_files = [Path(configured_env)] if configured_env else []
    for path in (*env_files, DEFAULT_ENV, Path.cwd() / ".env"):
        value = read_env_value(path, "RTSP_URL")
        if value:
            return value
    raise SystemExit("没有 RTSP_URL：请从桌面终端运行，或用 --url 指定地址。")


def xdpyinfo(env):
    try:
        result = subprocess.run(["xdpyinfo"], env=env, capture_output=True,
                                text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def pick_display(requested):
    """SSH 登录时 DISPLAY 为空；依次尝试物理桌面和远程桌面。"""
    if requested:
        os.environ["DISPLAY"] = requested
        if not xdpyinfo(os.environ):
            raise SystemExit(f"无法连接显示 {requested}，请检查 XAUTHORITY。")
        return requested
    if os.environ.get("DISPLAY") and xdpyinfo(os.environ):
        return os.environ["DISPLAY"]
    candidates = [(":0", str(Path.home() / ".Xauthority")),
                  (":0", "/run/user/1000/gdm/Xauthority"),
                  (":10", None),
                  (":10", str(Path.home() / ".Xauthority"))]
    for display, auth in candidates:
        env = {**os.environ, "DISPLAY": display}
        if auth:
            env["XAUTHORITY"] = auth
        else:
            env.pop("XAUTHORITY", None)
        if xdpyinfo(env):
            os.environ["DISPLAY"] = display
            if auth:
                os.environ["XAUTHORITY"] = auth
            else:
                os.environ.pop("XAUTHORITY", None)
            return display
    raise SystemExit("找不到可用的 X11 显示：请在桌面终端运行，或用 --display 指定。")


def screen_size():
    text = xdpyinfo(os.environ) or ""
    match = re.search(r"dimensions:\s+(\d+)x(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else (1920, 1080)


class Camera:
    """后台线程持续读流，只保留最新一帧，避免解码和显示互相拖慢。"""

    def __init__(self, url):
        self.url = url
        self.frame = None
        self.seq = 0
        self.grabbed_at = 0.0
        self.connected = False
        self.fps = 0.0
        self.error = ""
        self._lock = threading.Condition()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _run(self):
        while not self._stop.is_set():
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500,
            ])
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                with self._lock:
                    self.connected = True
                    self.error = ""
                count, window_start = 0, time.monotonic()
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        with self._lock:
                            self.error = "取流中断"
                        break
                    now = time.monotonic()
                    count += 1
                    with self._lock:
                        self.frame = frame
                        self.seq += 1
                        self.grabbed_at = now
                        self._lock.notify_all()
                        if now - window_start >= 1.0:
                            self.fps = count / (now - window_start)
                            count, window_start = 0, now
            else:
                with self._lock:
                    self.error = "无法打开 RTSP 地址"
            capture.release()
            with self._lock:
                self.connected = False
                self.frame = None
                self.fps = 0.0
                self._lock.notify_all()
            self._stop.wait(1.5)

    def snapshot(self):
        with self._lock:
            return self.frame, self.seq, self.grabbed_at, self.connected, self.fps, self.error

    def wait_frame(self, after, timeout):
        with self._lock:
            self._lock.wait_for(lambda: self.seq != after or not self.connected, timeout)
            return self.frame, self.seq, self.grabbed_at, self.connected, self.fps, self.error

    def stop(self):
        self._stop.set()
        self._worker.join()


def placeholder(text, size):
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.putText(image, text, (40, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                1.4, (200, 200, 200), 2, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="RTSP 地址，默认读 RTSP_URL 或 ../jetson-worktime/.env")
    parser.add_argument("--display", help="X11 显示，如 :0 或 :10；默认自动探测")
    parser.add_argument("--native", action="store_true", help="启动时直接显示原尺寸")
    args = parser.parse_args()

    url = resolve_url(args.url)
    display = pick_display(args.display)
    screen_w, screen_h = screen_size()
    host = re.sub(r"^.*@", "", url.split("://", 1)[-1]).split("/")[0].split(":")[0]

    camera = Camera(url)
    print(f"显示 {display} {screen_w}x{screen_h}，相机 {host}", flush=True)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.moveWindow(WINDOW, 0, 0)
    fit_w, fit_h = min(1280, screen_w - 80), min(720, screen_h - 120)
    native = args.native
    cv2.resizeWindow(WINDOW, 2560, 1440) if native else cv2.resizeWindow(WINDOW, fit_w, fit_h)

    shown_seq = -1
    last_report = 0.0
    waiting = placeholder("正在连接相机…", (fit_w, fit_h))
    try:
        while True:
            frame, seq, grabbed_at, connected, fps, error = camera.snapshot()
            key = cv2.waitKey(15) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("1") and not native:
                native = True
                cv2.resizeWindow(WINDOW, 2560, 1440)
            elif key == ord("f") and native:
                native = False
                cv2.resizeWindow(WINDOW, fit_w, fit_h)

            if frame is not None and seq != shown_seq:
                cv2.imshow(WINDOW, frame)
                shown_seq = seq
            elif frame is None:
                cv2.imshow(WINDOW, waiting)

            now = time.monotonic()
            if now - last_report >= 1.0:
                last_report = now
                if connected and frame is not None:
                    age = now - grabbed_at
                    cv2.setWindowTitle(WINDOW, f"{WINDOW}  {frame.shape[1]}x{frame.shape[0]}  {fps:.1f} fps")
                    print(f"{frame.shape[1]}x{frame.shape[0]} {fps:.1f} fps 最新一帧距今 {age * 1000:.0f} ms", flush=True)
                else:
                    cv2.setWindowTitle(WINDOW, f"{WINDOW}  连接中…")
                    print(f"等待画面（{error or '连接中'}）", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
