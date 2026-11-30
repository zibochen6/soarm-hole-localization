"""Prepare a scoped public copy of the historical review without changing the frozen evidence files."""
from scope import HERE, ROOT, RETIRED, write_json
import json


def cleaned(value):
    if isinstance(value,dict):
        return {k:cleaned(v) for k,v in value.items() if k not in RETIRED}
    if isinstance(value,list):
        return [cleaned(v) for v in value if not (isinstance(v,dict) and v.get('id') in RETIRED)
                and not (isinstance(v,str) and v in RETIRED)]
    return value


def main():
    folder=HERE/'review'
    folder.mkdir(exist_ok=True)
    active={r['number']:r for r in json.loads((HERE/'data-manifest.json').read_text())['images']}
    for file in ('audit','catalog','regression','replay','results','acceptance'):
        data=cleaned(json.loads((ROOT/'review'/(file+'.json')).read_text()))
        if file in ('audit','regression'):
            for r in data:r['boxes']=active[r['number']]['boxes']
        if file=='results':
            for model in data['models'].values():
                scores=model['scores']['reviewed']
                if 'L26' in scores:scores['new']=scores['L26']
        verify=json.dumps(data)
        assert not any('"'+name+'"' in verify for name in RETIRED)
        write_json(folder/(file+'.json'),data)
    print(len(active),'photos,',len(json.loads((folder/'catalog.json').read_text())),'target IDs')

if __name__=='__main__':main()
