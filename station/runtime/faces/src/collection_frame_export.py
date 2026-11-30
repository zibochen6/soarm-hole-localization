"""Optional reader hook for the local inspection handler, after its valid_host() check."""
import struct
from time import monotonic
from urllib.parse import parse_qs


def reply_to_collector(handler, session, query):
    params = parse_qs(query)
    if params.get("info")==["1"]:
        handler.reply("text/plain",b"soarm-raw-bgr-v1")
        return
    frame, seq, received, connected, *_ = session.camera.snapshot()
    if not connected or frame is None or monotonic()-received > 1.5:
        handler.reply("text/plain",b"camera offline",503)
        return
    if params.get("after")==[str(seq)]:
        handler.reply("application/octet-stream",b"",204)
        return
    height,width=frame.shape[:2]
    if frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype.name!="uint8":
        handler.reply("text/plain",b"unsupported frame format",503)
        return
    # Write the header and array separately to avoid copying a 10 MiB frame twice.
    handler.send_response(200)
    handler.send_header("Content-Type","application/octet-stream")
    handler.send_header("Cache-Control","no-store")
    handler.send_header("Content-Length",str(12+frame.nbytes))
    handler.end_headers()
    try:
        handler.wfile.write(struct.pack("!QHH",seq,width,height))
        handler.wfile.write(memoryview(frame).cast("B") if frame.flags.c_contiguous else frame.tobytes())
    except (BrokenPipeError, ConnectionResetError):
        pass
