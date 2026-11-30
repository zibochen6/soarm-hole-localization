"""Paired inspection timing; dependency-free for the operator workstation."""
from collections import Counter, defaultdict
import csv
import math


def station_report(path):
    """Paired observations, one audited physical workpiece per row."""
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('没有独立工件记录')
    seen = set()
    counts = {name: Counter() for name in ('human', 'system')}
    times = defaultdict(list)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        specimen = row['specimen'].strip()
        truth = row['truth']
        if not specimen or specimen in seen or truth not in ('pass', 'missing'):
            raise ValueError('需要独立工件编号以及复核真值 pass/missing')
        seen.add(specimen)
        for name in counts:
            outcome = row[name]
            if outcome not in ('pass', 'missing', 'review'):
                raise ValueError('结论需为 pass/missing/review')
            counts[name][f'{truth}/{outcome}'] += 1
        for field in ('human_s', 'system_s', 'feedback_s', 'rescans', 'interventions'):
            value = float(row[field])
            if (not math.isfinite(value) or value < 0 or
                    (field in ('rescans', 'interventions') and not value.is_integer()) or
                    (field in ('human_s', 'system_s') and value == 0)):
                raise ValueError('耗时或操作次数无效')
            times[field].append(value)
            if field in ('human_s', 'system_s'):
                grouped[truth][field].append(value)
    times['saved_s'] = [h-s for h,s in zip(times['human_s'], times['system_s'])]
    def percentiles(values):
        ordered = sorted(values)
        def percentile(q):
            x = (len(ordered)-1)*q/100
            lo, hi = math.floor(x), math.ceil(x)
            return ordered[lo] + (x-lo) * (ordered[hi]-ordered[lo])
        return {f'p{n}': percentile(n) for n in (50, 90, 95)}
    timing = {key: percentiles(values) for key, values in times.items()}
    by_truth = {truth: {key: percentiles(values) for key, values in measures.items()}
                for truth, measures in grouped.items()}
    return dict(workpieces=len(rows), confusion=counts, timing=timing, timing_by_truth=by_truth,
                rescans=int(sum(times['rescans'])), interventions=int(sum(times['interventions'])))
