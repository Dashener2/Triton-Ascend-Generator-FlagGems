"""Audit paired_npu output from the host, excluding incomplete pairs."""
import json
import math
import statistics
import sys
from pathlib import Path

from paired_npu import METHODS, digest


def summarize(folder):
    plan = json.loads((folder / 'plan.json').read_text())
    pairs, excluded = {}, {}
    counts = dict.fromkeys(METHODS, 0)
    for op, jobs in plan.items():
        values = {}
        for method in METHODS:
            job = jobs[method]
            path = folder.parent.parent / Path(job['path']).relative_to('/workspace')
            if digest(path) != job['sha']:
                raise ValueError(f'Changed candidate: {path}')
            record = json.loads((folder / f'{op}.{method}.json').read_text())
            if record['status'] == 'excluded':
                excluded[f'{op}.{method}'] = record['reason']
                continue
            rows = record['rows']
            if record['status'] != 'pass' or record['sha'] != job['sha'] or [r['n'] for r in rows] != [63, 1024]:
                raise ValueError(f'Invalid result: {path}')
            times = []
            for row in rows:
                if row['hits'] != {row['key']: 1} or not row['kernels']:
                    raise ValueError(f'Missing dispatch: {path}')
                for field in ('candidate_us', 'native_us'):
                    if len(row[field]) != 4 or not all(math.isfinite(t) and t > 0 for t in row[field]):
                        raise ValueError(f'Invalid timings: {path}')
                times.append(statistics.median(row['candidate_us']))
            counts[method] += 1
            values[method] = times
        if len(values) == 2:
            values['bare_over_plugin'] = statistics.geometric_mean(b / p for b, p in zip(values['bare'], values['plugin']))
            pairs[op] = values
    return dict(operators=len(plan), passed=counts, pairs=pairs, excluded=excluded,
                bare_over_plugin=statistics.geometric_mean(v['bare_over_plugin'] for v in pairs.values()) if pairs else None)


if __name__ == '__main__':
    folder = Path(sys.argv[1]).resolve()
    report = summarize(folder)
    (folder.parent / (folder.name + '-summary.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'excluded'}, indent=2))
