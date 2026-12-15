"""Host-side search. Each trial runs in a fresh Ascend process."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def ladder(source, dynamic_tile=None):
    # Only rewrite a host variable shared by the grid and the launch.
    tree = ast.parse(source)
    names = {'block', 'block_size', 'xblock'}
    nodes = list(ast.walk(tree))
    if any(isinstance(n, ast.Attribute) and n.attr == 'autotune' for n in nodes):
        return
    if dynamic_tile:
        name, current = dynamic_tile
        if not name.isidentifier() or not isinstance(current, int) or current < 2:
            return
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == name:
                lines = source.splitlines(keepends=True)
                def variant(tile):
                    patch = (f'\nfrom dataclasses import replace as _tile_config\n'
                             f'{name}.config = _tile_config({name}.config, max_tile_size={tile})\n')
                    return ''.join(lines[:fn.end_lineno] + [patch] + lines[fn.end_lineno:]).encode()
                tile = current * 2
                while tile <= 65536:
                    yield 'up', variant(tile)
                    tile *= 2
                yield 'down', variant(current // 2)
                return
        return
    if any(isinstance(n, ast.arg) and 'block' in n.arg.lower() and n.arg.lower() not in names for n in nodes):
        return
    edits = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
            continue
        body = list(ast.walk(fn))
        for kw in body:
            if not isinstance(kw, ast.keyword) or (kw.arg or '').lower() not in names:
                continue
            if not isinstance(kw.value, ast.Name):
                return
            var = kw.value.id
            if not any(isinstance(c, ast.Call) and getattr(c.func, 'attr', '') == 'cdiv'
                       and len(c.args) == 2 and getattr(c.args[1], 'id', '') == var for c in body):
                return
            defs = [n for n in body if isinstance(n, ast.Assign) and len(n.targets) == 1
                    and getattr(n.targets[0], 'id', '') == var]
            if not defs or any(not isinstance(n.value, ast.Constant) or type(n.value.value) is not int
                               or n.value.value <= 0 or n.value.value & (n.value.value - 1) for n in defs):
                return
            edits.extend(n.value for n in defs)
    if not edits:
        return
    locations = {(n.lineno - 1, n.col_offset, n.end_col_offset, n.value) for n in edits}
    factor = 2
    while max(n.value for n in edits) * factor <= 65536:
        yield 'up', resize(source, locations, factor)
        factor *= 2
    if min(n.value for n in edits) >= 2:
        yield 'down', resize(source, locations, 0.5)


def resize(source, locations, factor):
    lines = source.encode().splitlines(keepends=True)
    for i, start, end, value in sorted(locations, reverse=True):
        lines[i] = lines[i][:start] + str(int(value * factor)).encode() + lines[i][end:]
    return b''.join(lines)


def score(data, count, policy, target, evaluator=None):
    rows = data['per_shape_results']
    if (not count or data['total_cases'] != count or data['passed_cases'] != count or data['failed_cases']
            or [r['case_idx'] for r in rows] != list(range(count))):
        raise ValueError('Incomplete case matrix')
    ratios = []
    for row in rows:
        a, b = (row[k]['avg_latency_ms'] for k in ('framework', 'implementation'))
        if row['status'] != 'pass' or not row['launches'] or not all(math.isfinite(t) and t > 0 for t in (a, b)):
            raise ValueError('Invalid timing or no candidate launch')
        ratios.append(a / b)
    if evaluator:
        return evaluator(data, target, policy)
    geo, low = statistics.geometric_mean(ratios), min(ratios)
    metric = low if policy == 'each_required_case' else geo
    return dict(decision_metric=metric, target_reached=metric >= target,
                geometric_mean_speedup=geo, minimum_case_speedup=low)


def optimize(args):
    import runpy
    if not math.isfinite(args.target) or args.target <= 0 or args.timeout <= 0:
        raise ValueError('Target and timeout must be positive')
    case, out = args.case.resolve(), args.output.resolve()
    manifest = json.loads((case/'manifest.json').read_text())
    if manifest['kernel']['module'] != 'kernel.py' or manifest['reference']['module'] != 'reference.py':
        raise ValueError('Expected standalone kernel.py and reference.py')
    matrix = case/'matrix.json'
    groups = json.loads(matrix.read_text()) if matrix.exists() else [manifest['inputs']]
    perf = manifest.get('perf', {})
    if not matrix.exists() and perf.get('shape'):
        if len(manifest['inputs']) != 1:
            raise ValueError('Specify all multi-input performance groups in matrix.json')
        groups.append([{**manifest['inputs'][0], 'shape': perf['shape'], 'dtype': perf.get('dtype', manifest['inputs'][0]['dtype'])}])
    if matrix.exists() and manifest['inputs'] not in groups:
        groups.insert(0, manifest['inputs'])
    if not groups or any(not isinstance(g, list) or not g for g in groups):
        raise ValueError('Expected nonempty groups of positional tensors')
    evaluator = runpy.run_path(str(args.evaluator))['evaluate'] if args.evaluator else None
    source = (case/'kernel.py').read_bytes()
    supplied = [(p.name, p.read_bytes()) for p in args.candidate]
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(case/'reference.py', out/'reference.py')
    save(out/'contract.json', dict(manifest=manifest, groups=groups, device=args.device))
    frozen = {p: sha(out/p) for p in ('reference.py', 'contract.json')}
    history = []
    report = dict(frozen=frozen, target=args.target, policy=args.policy, attempts=history,
                  evaluator=str(args.evaluator or 'builtin'), status='running', target_reached=False)
    baseline_times = []

    def trial(label, code):
        folder = out/('iter_%02d' % len(history))
        folder.mkdir()
        file = folder/'kernel.py'
        file.write_bytes(code)
        item = dict(label=label, folder=folder.name, sha256=sha(file))
        history.append(item)
        save(out/'summary.json', report)
        with (folder/'worker.log').open('w') as log:
            proc = subprocess.Popen([sys.executable, '-B', '-m', __package__ + '.npu_trial', str(folder)],
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc = 124
        if sha(file) != item['sha256'] or any(sha(out/k) != v for k, v in frozen.items()):
            raise ValueError('Trial source or oracle changed')
        if rc:
            item.update(status='failed', exit_code=rc, reason=(folder/'worker.log').read_text(errors='replace')[-900:])
        else:
            data = json.loads((folder/'perf_result.json').read_text())
            if data['sha256'] != item['sha256']:
                raise ValueError('Timing hash mismatch')
            item.update(status='pass', **score(data, len(groups), args.policy, args.target, evaluator))
            times = [r['implementation']['avg_latency_ms'] for r in data['per_shape_results']]
            if not baseline_times:
                baseline_times.extend(times)
            gains = [a / b for a, b in zip(baseline_times, times)]
            item['per_case_vs_baseline'] = gains
            item['vs_baseline'] = min(gains) if args.policy == 'each_required_case' else statistics.geometric_mean(gains)
        save(out/'summary.json', report)
        print(folder.name, label, item['status'], item.get('decision_metric', rc), flush=True)
        return item

    best = trial('baseline', source)
    if best['status'] != 'pass':
        report.update(status='baseline_failed')
        save(out/'summary.json', report)
        return 2
    def consider(label, code):
        nonlocal best
        if any(i['sha256'] == hashlib.sha256(code).hexdigest() for i in history):
            return True
        result = trial(label, code)
        result['accepted'] = (result['status'] == 'pass' and result['decision_metric'] > best['decision_metric']
                              and result['vs_baseline'] > 1)
        if result['accepted']:
            best = result
        save(out/'summary.json', report)
        return result['status'] == 'pass'

    for name, code in supplied:
        consider(name, code)
    if not args.no_scale:
        blocked = set()
        parent = out/best['folder']
        tile = json.loads((parent/'perf_result.json').read_text()).get('dynamic_tile')
        for direction, code in ladder((parent/'kernel.py').read_text(), tile):
            if direction not in blocked and not consider(direction, code):
                blocked.add(direction)
    for choice in sorted(list(history), key=lambda x: x.get('decision_metric', 0), reverse=True):
        if choice is not history[0] and not choice.get('accepted'):
            continue
        candidate = out/choice['folder']/'kernel.py'
        if sha(candidate) != choice['sha256']:
            raise ValueError('Selected candidate changed')
        final = trial('recheck', candidate.read_bytes())
        if final['status'] != 'pass':
            continue
        if choice is not history[0] and (final['decision_metric'] <= history[0]['decision_metric'] or final['vs_baseline'] <= 1):
            continue
        shutil.copyfile(candidate, out/'best.py')
        report.update(status='verified', best=choice['folder'], sha256=sha(out/'best.py'),
                      final=final['folder'], target_reached=final['target_reached'],
                      speedup_vs_torch=final['geometric_mean_speedup'],
                      speedup_vs_baseline=final['vs_baseline'] if choice is not history[0] else 1.0)
        break
    else:
        report.update(status='recheck_failed')
    save(out/'summary.json', report)
    return 0 if report['status'] == 'verified' else 2
