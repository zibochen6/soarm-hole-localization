"""Fit end-plate geometry using visible training annotations only."""
import json
import os
from pathlib import Path

import numpy as np

ROOT=Path(os.environ.get("SOARM_DATA_ROOT", Path(__file__).resolve().parent))
plates = {"L_G01": (["L03","L04"],["L01","L02","L27","L28"]),
          "R_G05": (["R23","R24"],["R13","R14","R15","R16","R17"]),
          "R_G06": (["R25","R26"],["R18","R19","R20","R21","R22"]),
          "L_G08": (["L16","L17"],["L20","L21"])}
def main():
    rows=json.loads((ROOT/"review/audit.json").read_text()); templates={}
    for group,(anchors,targets) in plates.items():
        shapes=[]
        for r in rows:
            if r["split"]!="train": continue
            truth=r["truth"]
            if not all(truth.get(n,{}).get("state")=="visible" for n in anchors+targets):continue
            a,b=[np.array(truth[n]["xy"]) for n in anchors];v=b-a
            if not 9 < np.linalg.norm(v) < 120:continue
            basis=np.array([v,[-v[1],v[0]]])
            shapes.append((np.array([truth[n]["xy"] for n in targets])-a) @ np.linalg.inv(basis))
        data=np.array(shapes)
        dist=np.linalg.norm(data[:,None]-data[None,:],axis=3).mean(axis=2)
        medoids=[int(dist.mean(axis=0).argmin())]
        # Select representative poses with local support; isolated label errors cannot seed a template.
        support=np.sum(dist < (.32 if len(targets)>2 else .64),axis=0)>=max(2,len(data)//35)
        for _ in range(5):
            nearest=dist[:,medoids].min(axis=1)
            j=int(np.where(support,nearest,-1).argmax())
            if nearest[j]<.12 or not support[j]:break
            medoids.append(j)
        templates[group]=dict(anchors=anchors,names=targets,shape=np.round(data[medoids],4).tolist(),training_examples=len(data))
    (ROOT/"runtime/layout.json").write_text(json.dumps(templates)+"\n")
if __name__=="__main__":main()
