"""Expose original photographs under numeric review URLs without re-encoding or duplicating them."""
import argparse
import json
import os
from pathlib import Path

ROOT=Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
def link_sources(source):
    rows=json.loads((ROOT/"manifest.json").read_text())["images"]
    dest=ROOT/"review/native";dest.mkdir(exist_ok=True)
    for row in rows:
        raw=(source if row["source"]=="source-photos" else ROOT/row["source"])/row["file"]
        asset=dest/(f'{row["number"]:03d}'+raw.suffix.lower())
        if not asset.exists():
            os.link(raw,asset)
        if not os.path.samefile(raw,asset):raise FileExistsError(asset)
    print(len(rows),"original photos linked")

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("source",nargs="?",default=ROOT.parent/"soarm-hole-v1/images",type=Path)
    link_sources(args.parse_args().source)
