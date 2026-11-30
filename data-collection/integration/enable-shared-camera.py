"""Attach the loopback exporter to the 18769 test worker on the Jetson."""
import argparse
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

UNIT = "soarm-faces-preview-18769.service"
ROOT = Path(__file__).resolve().parents[2]
ROUTE = """        elif url.path == '/api/collection-frame' and self.server.server_port == 18769:
            from collection_frame_export import reply_to_collector
            reply_to_collector(self, session, url.query)
"""
ANCHOR = "        elif url.path == '/api/info':"
URL = "http://127.0.0.1:18769/api/collection-frame"


def property_value(prop):
    return subprocess.check_output(["systemctl","--user","show",UNIT,"--property="+prop,"--value"],text=True).strip()


def wait_frame(seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urlopen(URL+"?info=1",timeout=2) as res:
                if res.read(64) != b"soarm-raw-bgr-v1":
                    return False
            with urlopen(URL,timeout=3) as res:
                import struct
                _,w,h=struct.unpack("!QHH",res.read(12))
                return sorted((w,h))==[1440,2560] and len(res.read(w*h*3))==w*h*3
        except (OSError, ValueError):
            time.sleep(.5)
    return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart-18769",action="store_true",help="apply then restart the 18769 test worker")
    args=parser.parse_args()
    project=Path(property_value("WorkingDirectory")).resolve()
    if not project.is_relative_to(ROOT.parent) or property_value("ActiveState")!="active":
        parser.error("18769 测试服务未在预期工作区运行")
    worker=project/"src/inspection_debug_web.py"
    helper=worker.with_name("collection_frame_export.py")
    origin=Path(__file__).with_name(helper.name)
    old=worker.read_text()
    if ROUTE not in old and old.count(ANCHOR)!=1:
        parser.error("服务处理器与预期不符")
    if helper.exists() and helper.read_bytes()!=origin.read_bytes():
        parser.error("目标含有其他版本的共享模块，请先核对差异")
    new=old if ROUTE in old else old.replace(ANCHOR,ROUTE+ANCHOR)
    compile(new,str(worker),"exec")
    compile(origin.read_bytes(),str(helper),"exec")
    if not args.restart_18769:
        print(f"已核对 {UNIT}、原帧模块及 {worker}。未重启。")
        return
    if new==old and wait_frame(2):
        print("已支持共享原帧，无需重启")
        return
    # Keep the previous version and commit the checked source by atomic rename.
    saved=worker.with_suffix(".py.pre-collection-"+hashlib.sha256(old.encode()).hexdigest()[:12])
    if not saved.exists():
        shutil.copy2(worker,saved)
    added=not helper.exists()
    with TemporaryDirectory(dir=worker.parent) as tmp:
        draft=Path(tmp)/worker.name
        shutil.copy2(worker,draft)
        draft.write_text(new)
        if added:
            staged_helper=Path(tmp)/helper.name
            shutil.copy2(origin,staged_helper)
            os.replace(staged_helper,helper)
        os.replace(draft,worker)
        try:
            subprocess.run(["systemctl","--user","restart",UNIT],check=True,timeout=50)
            if not wait_frame(30):
                raise RuntimeError("重启后未取得有效的全分辨率原帧")
        except BaseException:
            shutil.copy2(saved,draft)
            os.replace(draft,worker)
            if added:
                helper.unlink(missing_ok=True)
            subprocess.run(["systemctl","--user","restart",UNIT],timeout=50,check=True)
            raise
    print("18769 已返回现场全分辨率原帧")


if __name__=="__main__":
    main()
