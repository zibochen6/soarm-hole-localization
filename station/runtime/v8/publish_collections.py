"""Add comparison sets without matching different camera sequence numbers."""
from pathlib import Path
from publish import HERE,ready_variants,load,save
def pairs(data):
    return dict(points=[[n,[x,y]] for n,x,y in data['points']],boxes=data.get('boxes',{}))
def run():
    variants=ready_variants()
    v7=HERE.parent/'soarm-hole-v7-20261124'
    if not v7.exists():v7=HERE.parent/'soarm-hole-v7'
    fixed={r['number']:r['original_truth'] for r in load(v7/'review/regression.json')}
    old={}
    for v in variants:
        folder=HERE/'metrics'/v;path=folder/'photos.json'
        if not path.exists():continue
        for r in load(path):
            k=r['number']
            truth=dict(fixed[k])
            if 'L26' in r['truth']:truth['L26']=r['truth']['L26']
            f=old.setdefault(k,dict(case=r['side'],side=r['side'],seq=str(k),truth=truth,image='/sample/old/'+r['photo']))
            f[v]={'quick':pairs(r['first']),'full':pairs(r['refined'])}
    save(HERE/'review/series/regression.json',list(old.values()))
    archive=[]
    ds={}
    for v in variants:
        p=HERE/'metrics'/v/'display-archive.json'
        if p.exists():ds[v]={(r['scene'],r['seq']):r for r in load(p)}
    for r in load(v7/'review/replay.json'):
        f=dict(case=r['sceneName'],side=r['side'],seq=str(r['seq']),truth={n:t for n,t in r['truth'].items() if n not in ('L27','L28')},partial=True,image='/sample/old/'+r['photo'])
        k=(r['scene'],str(r['seq']))
        for v,m in ds.items():
            if k in m:f[v]={'shown':m[k]['data']}
        archive.append(f)
    save(HERE/'review/series/archive.json',archive)
    separate={'val':[],'blind':[]}
    for p in sorted((HERE/'independent').glob('*/clip.json')):
        meta=load(p);anns=p.parent/'truth.json'
        if not anns.exists() or meta['role']=='blind' and not (HERE/'frozen.json').is_file():continue
        seqrows={}
        for r in load(anns):
            seq=str(r['seq'])
            f=dict(case=r['side'],session=meta['session'],side=r['side'],seq=seq,truth=r['truth'],time=r['time_s'],image='/sample/independent/'+p.parent.name+'/native/'+seq+'.jpg')
            seqrows[seq]=f
        for v in variants:
            folder=HERE/'metrics'/v;path=folder/(meta['session']+'.json')
            if path.is_file():
                for row in load(path):
                    if row['seq'] in seqrows:seqrows[row['seq']][v]={s:pairs(row[s]) for s in ('quick','full')}
            path=folder/'display-independent-playback.json'
            if path.is_file():
                for row in load(path):
                    if row['scene']==meta['session'] and row['seq'] in seqrows:seqrows[row['seq']].setdefault(v,{})['shown']=row['data']
        separate[meta['role']].extend(seqrows.values())
    for role,items in separate.items():save(HERE/'review/series'/(role+'.json'),items)
if __name__=='__main__':run()
