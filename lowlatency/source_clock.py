"""Sample the timestamps of unique packets from the station's shared preview, without decoding or driving a model."""
import json
import struct
import sys
import time
from urllib.request import urlopen

end=time.monotonic()+float(sys.argv[1])
seen={}
with urlopen('http://127.0.0.1:18770/api/preview',timeout=5) as feed:
    while time.monotonic()<end:
        seq,size=struct.unpack('!QI',feed.read(12))
        if len(feed.read(size))!=size:raise EOFError()
        seen.setdefault(seq,time.monotonic())
print(json.dumps(seen))
