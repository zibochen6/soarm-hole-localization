"""Read-only result of a disposable replay. Keep per-decision proof for the paint clock."""
from pathlib import Path
import json
import sqlite3
import sys

base=Path(__file__).resolve().parents[1]/'runs'
run=(base/sys.argv[1]).resolve()
if run.parent!=base or not run.name.startswith('replay-') or not (run/'finished').exists():
    raise ValueError('Expected a completed replay')
with sqlite3.connect((run/'binary-pilot'/'inspection.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
    bad=db.execute('SELECT count(*) FROM machine_evidence e LEFT JOIN photos p ON p.id=e.photo '
                   'WHERE p.id IS NULL OR p.frame!=e.frame OR p.hole!=e.hole OR p.stream!=e.stream OR p.piece!=e.piece').fetchone()[0]
    result=dict(quick_check=db.execute('PRAGMA quick_check').fetchone()[0],bad_links=bad,
                models=[r[0] for r in db.execute('SELECT DISTINCT model FROM machine_evidence')],
                events=db.execute('SELECT piece,phase,frame FROM cycle_events ORDER BY id').fetchall())
path=run/'commits.jsonl'
result.update(clip=(run/'ready').read_text(),run=run.name,first_camera=float((run/'first-camera').read_text()),
              finished=float((run/'finished').read_text()),
              commits=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else [])
print(json.dumps(result))
