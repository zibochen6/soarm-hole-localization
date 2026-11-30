"""Offline scoring and replay through the actual binary-pilot vote recorder."""
from collections import Counter, defaultdict
from contextlib import closing
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from binary_dataset import CODES, FOCUS, HOLES, setup
from continuous_inspection import ContinuousProgress
from screw_view_quality import ViewQuality
from v8_presence import passes

CUTS = (.80, .85, .90, .95, .98)


def frame_scores(rows, patches, indices, probabilities, views=None):
    views = views or ViewQuality()
    output = []
    for i in indices:
        r = rows[i]
        p = probabilities.get(i) if r.get('full',True) or r.get('sampled',True) else None
        x, y = r.get('x'), r.get('y')
        xy = {} if x is None or y is None else {
            'x': (x + .5) * 450 / r['width'] - .5, 'y': (y + .5) * 800 / r['height'] - .5}
        state, reason, conf = 'unclear', r.get('reason', ''), 0.
        if p is not None:
            state = CODES[int(np.argmax(p))]
            conf = float(max(p))
            reason = reason or views.reason(r['hole'], patches[i], state)
        output.append(dict(index=i, id=r['id'], hole=r['hole'], truth=r['truth'], setup_id=setup(r),
                           round_id=r['round_id'], view=r.get('view', 'normal'), seq=int(r['seq']),
                           stamp=float(r['created']), stream=r.get('stream', 'native'), full=r.get('full', True),
                           pixel_sha=r['pixel_sha'], file=r.get('file'), original=r.get('original'), sampled=r.get('sampled',True),
                           available=p is not None, located=bool(xy) and r.get('source')!='manual',
                           verified_readable=r.get('verified_readable') is True,
                           verified_location=r.get('verified_location') is True, state=state, confidence=conf, reason=reason,
                           probabilities=None if p is None else list(map(float, p)), **xy))
    return output


def score_onnx(model, rows, patches, ids):
    result = {}
    usable = [i for i in ids if patches[i] is not None and rows[i].get('source') != 'manual']
    for start in range(0, len(usable), 27):
        batch = usable[start:start + 27]
        scores = model.probabilities([patches[i] for i in batch], [rows[i]['hole'] for i in batch])
        result.update(zip(batch, scores))
    return frame_scores(rows, patches, ids, result, model.views)


def replay(events, patches, cutoff):
    """One physical round starts with a fresh ledger. Keep all stable transitions."""
    groups = defaultdict(list)
    for e in events:
        groups[e['round_id'], e['hole']].append(e)
    results = []
    if not groups:
        return results
    with TemporaryDirectory() as d:
        station = ContinuousProgress(d, binary_pilot=True)
        with closing(station.db):
            station.configure(dict.fromkeys(HOLES, 'offline'), False)
            for (rnd, hole), sequence in groups.items():
                if station.state:
                    station.change(dict(action='trial_reset', mode='binary_pilot',
                                        piece=station.state['id'], revision=station.state['revision']))
                sequence.sort(key=lambda e: (e['stamp'], e['seq']))
                first = sequence[0]
                stream = first['stream']
                station.interrupt(stream)
                anchor = monotonic() + 1
                seen = set()
                transitions = []
                final = 'unclear'
                for e in sequence:
                    if e['stream'] != stream:
                        raise ValueError('同一采集轮次包含多个相机流')
                    if e['pixel_sha'] in seen:
                        continue
                    seen.add(e['pixel_sha'])
                    elapsed = e['stamp'] - first['stamp']
                    stamp = anchor + elapsed
                    if not station.arrived(stream, e['seq'], stamp, hole[0], False):
                        raise ValueError('回放原帧时序无效')
                    vote = 'unclear' if e['reason'] or e['confidence'] < cutoff else e['state']
                    observations = [(hole, 'offline', vote, patches[e['index']])] if e['available'] else []
                    sampled = None if e['full'] else ({hole} if e.get('sampled',True) else set())
                    details = {hole: dict(e,review=vote=='unclear')} if observations else {}
                    station.record(station.token(stream, stamp), stream, e['seq'], stamp, hole[0], observations, details, sampled)
                    current = station.machine.get(hole, {}).get('state', 'unclear')
                    if current != final:
                        transitions.append({'state': current, 'seconds': elapsed, 'frame': e['seq']})
                    final = current
                expected = 'unclear' if first['view'] == 'blocked' else first['truth']
                results.append(dict(hole=hole, setup_id=first['setup_id'], round_id=rnd, truth=expected,
                                    final=final, transitions=transitions, frames=len(seen)))
    return results


def metrics(rounds):
    # Several takes of one setup still count once; any wrong stable decision counts.
    setups = defaultdict(list)
    for r in rounds:
        setups[r['hole'], r['setup_id'], r['truth']].append(r)
    matrices = {h: {c: dict.fromkeys((*CODES, 'unclear'), 0) for c in (*CODES, 'unclear')} for h in HOLES}
    for (hole, _, truth), takes in setups.items():
        states = {t['state'] for r in takes for t in r['transitions']}
        wrong = next((c for c in CODES if c != truth and c in states), None)
        result = wrong or (truth if all(r['final'] == truth for r in takes) else 'unclear')
        matrices[hole][truth][result] += 1
    return matrices


def focus_summary(events, rounds, cutoff):
    summary = {}
    for hole in FOCUS:
        frames = [e for e in events if e['hole']==hole]
        sampled = [e for e in frames if e['full'] or e['sampled']]
        wrong = [e for e in frames if e['available'] and e['view']!='blocked' and e['state']!=e['truth']]
        takes = [r for r in rounds if r['hole']==hole]
        first = [r['transitions'][0]['seconds'] for r in takes if r['transitions']]
        summary[hole] = dict(
            frames=len(frames), unsampled=len(frames)-len(sampled), unlocated=sum(not e['located'] for e in sampled),
            located_without_crop=sum(e['located'] and not e['available'] for e in sampled),
            rim_unclear=sum(e['reason']=='孔缘或尺寸不清' for e in sampled), raw_wrong=len(wrong),
            wrong_with_no_quality_veto=sum(not e['reason'] for e in wrong),
            wrong_verified_clear=sum(e['verified_readable'] and e['verified_location'] for e in wrong),
            view_veto=sum(e['available'] and bool(e['reason']) for e in frames),
            low_confidence=sum(e['available'] and not e['reason'] and e['confidence']<cutoff for e in frames),
            rounds=len(takes), pending=sum(r['final']=='unclear' for r in takes),
            ever_false_green=sum(r['truth']=='missing' and any(t['state']=='installed' for t in r['transitions']) for r in takes),
            ever_false_red=sum(r['truth']=='installed' and any(t['state']=='missing' for t in r['transitions']) for r in takes),
            first_stable_median_seconds=float(np.median(first)) if first else None)
    return summary


def rank(matrices):
    totals = {c: Counter() for c in (*CODES, 'unclear')}
    for m in matrices:
        for c in totals:
            totals[c].update(m[c])
    return (totals['missing']['installed'], -totals['missing']['missing'],
            totals['installed']['missing'], sum(totals[c]['unclear'] for c in CODES), sum(totals['unclear'][c] for c in CODES))


def preferred(candidate, shared):
    return rank([candidate]) < rank([shared])


def adoption(candidate, shared, allowed):
    if allowed and passes(candidate) and (not passes(shared) or preferred(candidate, shared)):
        return 'per_hole_residual'
    return 'shared_binary' if passes(shared) else 'manual_review'
