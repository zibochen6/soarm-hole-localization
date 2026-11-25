"""Timestamp complete loopback JPEG packets. Stream small records for cross-host timing."""
import json
import struct
import sys
import time
from urllib.request import urlopen

end = time.monotonic() + float(sys.argv[1])
streaming = '--stream' in sys.argv[2:]
seen = {}
with urlopen('http://127.0.0.1:18770/api/preview', timeout=5) as feed:
    while time.monotonic() < end:
        seq, size = struct.unpack('!QI', feed.read(12))
        if not 0 < size <= 4_000_000 or len(feed.read(size)) != size:
            raise EOFError('Incomplete camera packet')
        if seq not in seen:
            stamp = seen[seq] = time.monotonic()
            if streaming:
                print(seq, stamp, flush=True)
print('END' if streaming else json.dumps(seen), flush=True)
