"""Export candidate evidence counters, without copying image blobs or opening the live DB for writes."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

root=Path(__file__).resolve().parents[1]
dbfile=root/'field-state/binary-pilot/inspection.sqlite3'
with closing(sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)) as db:
    db.execute('BEGIN')
    pieces = {str(p):dict(models=[],machine_green=[],manual_green=[],passed=False,observations=0,photo_links_ok=True,
                          repeated_exposures=False) for p, in db.execute('SELECT id FROM pieces')}
    for piece,model,hole,state,n in db.execute('SELECT piece,model,hole,state,count(*) FROM machine_evidence '
                                               'GROUP BY piece,model,hole,state'):
        r=pieces[str(piece)]
        r['observations']+=n
        if model not in r['models']: r['models'].append(model)
        if state=='installed': r['machine_green'].append(hole)
    for p,h in db.execute("SELECT DISTINCT piece,hole FROM reviews WHERE verdict='operator_installed'"):
        pieces[str(p)]['manual_green'].append(h)
    for p, in db.execute("SELECT DISTINCT piece FROM cycle_events WHERE phase='passed'"):
        pieces[str(p)]['passed']=True
    for p, in db.execute('SELECT DISTINCT e.piece FROM machine_evidence e LEFT JOIN photos p ON p.id=e.photo '
                         'WHERE p.id IS NULL OR p.piece!=e.piece OR p.hole!=e.hole OR p.stream!=e.stream OR p.frame!=e.frame'):
        pieces[str(p)]['photo_links_ok']=False
    for p, in db.execute('SELECT DISTINCT p.piece FROM photos p JOIN (SELECT stream,frame,hole FROM photos '
                         'GROUP BY stream,frame,hole HAVING count(DISTINCT piece)>1) x USING(stream,frame,hole)'):
        pieces[str(p)]['repeated_exposures']=True
    print(json.dumps(dict(source=str(dbfile),mode='binary_pilot',integrity=db.execute('PRAGMA quick_check').fetchone()[0],
                          pieces=pieces),ensure_ascii=False))
