"""Bind the final two physical workpiece trials to the exact per-hole model releases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from datetime import datetime, timezone

from v8_presence import Approved, ELIGIBLE, VERSION


def pipeline_hash():
    h = hashlib.sha256()
    for name in ('station_scene.py','continuous_inspection.py','inspection_pace.py','v8_live_presence.py','v8_presence.py',
                 'presence_pixels.py','candidate_live.py'):
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()


def qualified(root, versions):
    if set(versions) != set(ELIGIBLE):
        return False
    try:
        result = json.loads((Path(root) / 'station-qualification.json').read_bytes())
        good, bad = result['good'], result['missing']
        return (result['locator'] == VERSION and result['models'] == versions
                and result['pipeline'] == pipeline_hash() and bool(result['inspector'].strip())
                and good['installed'] == 53 and good['handoff'] in ('camera','operator')
                and bad['installed'] == 52 and bad['blocked'] is True and bad['hole'] in versions
                and bool(good['evidence']) and bool(bad['evidence']) and good['evidence'] != bad['evidence'])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def check_piece(database, piece, models, missing=None):
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='physical_trial'").fetchone():
            raise ValueError('请用独立实物验收工位的记录')
        cycle = db.execute('SELECT phase,successor,finished_by FROM cycles WHERE piece=?',(piece,)).fetchone()
        passed = db.execute("SELECT 1 FROM cycle_events WHERE piece=? AND phase='passed'",(piece,)).fetchone()
        if not cycle or (missing and (passed or cycle[1] is not None)) or (not missing and (
                not passed or cycle[0] != 'archived' or cycle[1] is None or cycle[2] not in ('camera','operator'))):
            raise ValueError('需要记录合格件通过并完成交接，或漏装件保持拦截')
        events = db.execute(
            'SELECT e.hole,e.model,e.state,p.jpeg,p.frame,p.stream,e.frame,e.stream FROM machine_evidence e '
            'JOIN photos p ON p.id=e.photo AND p.piece=e.piece AND p.hole=e.hole WHERE e.piece=? ORDER BY e.id',
            (piece,)).fetchall()
    last, frames, digest = {}, set(), hashlib.sha256()
    for hole, model, state, crop, frame, stream, native, source in events:
        if model != models.get(hole) or (frame,stream) != (native,source) or not crop.startswith(b'\x89PNG'):
            raise ValueError('工件的模型版本、原帧或证据图不匹配')
        if (hole == missing and state == 'installed') or (hole != missing and state == 'missing'):
            raise ValueError(f'{hole} 出现过与实物相反的判定')
        last[hole] = state
        frames.add((stream,frame))
        digest.update(crop)
    expected = {h:'missing' if h == missing else 'installed' for h in models}
    if last != expected:
        raise ValueError('工件还有孔没有获得与实物一致的最终机器判定')
    return dict(piece=piece,installed=len(models)-int(bool(missing)),hole=missing,evidence=digest.hexdigest(),
                handoff=cycle[2],blocked=bool(missing)), frames


def main():
    parser = argparse.ArgumentParser(description='登记真实合格件和故意漏装件的独立现场验收')
    parser.add_argument('--models',type=Path,required=True)
    for kind in ('good','missing'):
        parser.add_argument('--'+kind+'-db',required=True)
        parser.add_argument('--'+kind+'-piece',type=int,required=True)
    parser.add_argument('--missing-hole',choices=ELIGIBLE,required=True)
    parser.add_argument('--inspector',required=True,help='现场核实两件实物的验收人')
    args = parser.parse_args()
    approved = Approved(args.models)
    approved.reload()
    if set(approved.versions) != set(ELIGIBLE) or not args.inspector.strip():
        parser.error('先完成全部 53 孔的独立盲测并填写实物验收人')
    good, first = check_piece(args.good_db,args.good_piece,approved.versions)
    bad, second = check_piece(args.missing_db,args.missing_piece,approved.versions,args.missing_hole)
    if first & second or good['evidence'] == bad['evidence']:
        parser.error('两件实物需要独立原帧')
    result = dict(locator=VERSION,pipeline=pipeline_hash(),models=approved.versions,good=good,missing=bad,
                  inspector=args.inspector.strip(),at=datetime.now(timezone.utc).isoformat())
    with tempfile.NamedTemporaryFile(mode='w',dir=args.models,delete=False) as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    os.replace(f.name,args.models/'station-qualification.json')


if __name__ == '__main__':
    main()
