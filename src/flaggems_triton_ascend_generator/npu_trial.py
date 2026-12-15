"""One isolated, out-of-place FlagGems forward trial."""
import importlib.util
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu
import triton
from triton.backends.ascend.driver import NPULauncher
from torch.utils._python_dispatch import TorchDispatchMode

from .optimize import save, sha


def entry(path, name):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def inputs(group, offset=0):
    result = []
    for i, spec in enumerate(group):
        torch.manual_seed(spec.get('seed', 42) + offset + i)
        x = torch.randn(spec['shape'], dtype=torch.float32) * spec.get('scale', 1.)
        if 'values' in spec:
            x = torch.tensor(spec['values']).reshape(spec['shape'])
        x = x.to(device='npu', dtype=getattr(torch, spec['dtype']))
        if spec.get('transpose'):
            x = x.transpose(-1, -2)
        result.append(x)
    return result


def run(folder):
    contract = json.loads((folder.parent/'contract.json').read_text())
    m = contract['manifest']
    torch.npu.set_device(contract['device'])
    src = folder/'kernel.py'
    ref = entry(folder.parent/'reference.py', m['reference']['entry'])
    fn = entry(src, m['kernel']['entry'])
    perf = m.get('perf', {})
    repeats = perf.get('iters', 50)
    if not 1 <= repeats <= 100:
        raise ValueError('Expected 1..100 iterations')
    launches = []
    jit_run = triton.runtime.JITFunction.run
    launch = NPULauncher.__call__
    dynamic = {}
    for obj in list(fn.__globals__.values()):
        if type(obj).__name__ != 'PointwiseDynamicFunction':
            continue
        scalar = getattr(obj, '_scalar_fn', None)
        if isinstance(scalar, triton.runtime.JITFunction) and Path(scalar.fn.__code__.co_filename).resolve() == src:
            dynamic[id(scalar)] = obj
    owners = {}
    active = []

    def counted(jit, *args, **kw):
        code = jit.fn.__code__
        owned = Path(code.co_filename).resolve() == src or any(
            id(jit.fn.__globals__.get(name)) in dynamic for name in code.co_names)
        active.append(jit.fn.__name__ if owned else None)
        try:
            return jit_run(jit, *args, **kw)
        finally:
            active.pop()

    def record(launcher, *args, **kw):
        if active and active[-1]:
            owners[launcher] = active[-1]
        result = launch(launcher, *args, **kw)
        if launcher in owners and not getattr(launcher, 'compile_only', False):
            launches.append(owners[launcher])
        return result

    class Guard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func._schema.name == 'aten::' + m['op'].split('::')[-1].split('.')[0]:
                raise RuntimeError('Native fallback: ' + str(func))
            return func(*args, **(kwargs or {}))

    def compare(actual, expected):
        torch.testing.assert_close(actual, expected, atol=m['tolerance']['max_abs_err'], rtol=0, equal_nan=True)

    def probe(args, expected):
        launches.clear()
        triton.runtime.JITFunction.run = counted
        NPULauncher.__call__ = record
        try:
            with Guard():
                actual = fn(*args)
            torch.npu.synchronize()
            if not launches:
                raise RuntimeError('No Triton launch from candidate source')
            compare(actual, expected)
            return launches.copy()
        finally:
            triton.runtime.JITFunction.run = jit_run
            NPULauncher.__call__ = launch

    rows = []
    for i, group in enumerate(contract['groups']):
        args = inputs(group)
        baseline = [x.clone() for x in args]
        expected = ref(*baseline)
        kernels = probe(args, expected)
        probe(args, expected)
        torch.testing.assert_close(args, baseline, rtol=0, atol=0, equal_nan=True)
        changed = inputs(group, 111)
        probe(changed, ref(*[x.clone() for x in changed]))
        rows.append(dict(case_idx=i, launches=kernels, status='pass'))
    data = dict(total_cases=len(rows), passed_cases=len(rows), failed_cases=0, per_shape_results=rows,
                sha256=sha(src), device=torch.npu.get_device_name(contract['device']),
                torch=torch.__version__, torch_npu=torch_npu.__version__, triton=triton.__version__)
    if len(dynamic) == 1:
        obj = next(iter(dynamic.values()))
        if dataclasses.is_dataclass(obj.config) and hasattr(obj.config, 'max_tile_size'):
            data['dynamic_tile'] = [obj._scalar_fn.fn.__name__, obj.config.max_tile_size]
    save(folder/'verify_result.json', data)

    for row, group in zip(rows, contract['groups']):
        args = inputs(group)
        expected = ref(*args)
        samples = [[], []]
        for f in (ref, fn):
            for _ in range(max(5, perf.get('warmup', 20))):
                f(*args)
        for order in ((0, 1), (1, 0)) * 2:
            for j in order:
                f = (ref, fn)[j]
                launches.clear()
                torch.npu.synchronize()
                NPULauncher.__call__ = record
                start = time.perf_counter_ns()
                try:
                    for _ in range(repeats):
                        result = f(*args)
                    torch.npu.synchronize()
                    samples[j].append((time.perf_counter_ns() - start) / repeats / 1e6)
                finally:
                    NPULauncher.__call__ = launch
                if launches != (row['launches'] * repeats if j else []):
                    raise RuntimeError('Unexpected candidate launch count during measurement')
                compare(result, expected)
        row['timed_launches'] = len(row['launches']) * repeats * 4
        if probe(args, expected) != row['launches']:
            raise RuntimeError('Launch sequence changed')
        for k, values in zip(('framework', 'implementation'), samples):
            row[k] = dict(samples_ms=values, avg_latency_ms=statistics.median(values))
        row['speedup_vs_torch'] = row['framework']['avg_latency_ms'] / row['implementation']['avg_latency_ms']
    save(folder/'perf_result.json', data)


if __name__ == '__main__':
    with torch.no_grad():
        run(Path(sys.argv[1]).resolve())
