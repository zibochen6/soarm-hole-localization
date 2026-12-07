"""Time L20's evidence window against the measured motion of the returned arm."""
from collections import deque
import json
from math import dist
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def xy(point):
    return point['x'], point['y']


if __name__ == '__main__':
    turn = json.loads((HERE/'turn-results.json').read_bytes())['R-L']['after']
    first = next(row['seq'] for row in turn['log'] if row['active'] == 'L')
    rows = [json.loads(line) for line in (HERE/'native-scores.jsonl').read_text().splitlines()]
    rows = [row for row in rows if row['side']=='L' and first <= int(row['seq']) <= first+400]
    intervals = []
    for a,b in zip(rows,rows[1:]):
        common = a['holes'].keys() & b['holes'].keys()
        delta = median(dist(xy(a['holes'][k]),xy(b['holes'][k])) for k in common) if common else None
        intervals.append(len(common)>=8 and delta<=1.5 and 0<b['stamp']-a['stamp']<2)
    # First exposure in a three-exposure stationary run. Movement is in the
    # same 450 x 800 coordinate system as the live position veto.
    onset = next(a for i,a in enumerate(rows[:-2]) if all(intervals[i:i+2]))
    window = deque(maxlen=5)
    receipts = []
    for row in rows:
        if row['stamp'] < onset['stamp']:
            continue
        h = row['holes'].get('L20',{})
        while window and row['stamp']-window[0][0] > 5:
            window.popleft()
        vote = 'unclear' if h.get('review',True) else h['state']
        if window and h and dist(xy(h),window[0][2]) > 4.5:
            window.clear()
        if h:
            window.append((row['stamp'],vote,xy(h)))
        receipts.append(dict(seq=row['seq'],vote=vote,elapsed=round(row['stamp']-onset['stamp'],3)))
        votes = [v for _,v,_ in window]
        if votes.count('installed') >= 4 and 'missing' not in votes:
            break
    assert len(window)>=4 and vote=='installed' and receipts[-1]['elapsed']<=5
    result = dict(method='median shared-hole displacement <=1.5px in 450x800 across three native exposures; at least eight common holes',
                  native_stable_onset=onset['seq'],side_ready_frame=first,hole='L20',
                  scope='offline timing of archived native classifier votes; on-screen acknowledgment measured separately',
                  seconds_to_four_votes=receipts[-1]['elapsed'],receipts=receipts)
    (HERE/'settling.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(result)
