"""Single-device replay of frozen KernelGenBench candidates. Run inside Ascend container."""
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/workspace/benchmark_runs')
OLD = ROOT / 'overnight-40'
OUT = ROOT / 'paired-dispatch-v3'
METHODS = ['plugin', 'bare']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(t, op, n):
    x = t.rand(n, 256, device='npu') + 0.1
    y = t.rand_like(x)
    index = t.arange(128, device='npu', dtype=t.long)
    if op in ('add', 'sub', 'mul'):
        return 'Tensor', (x, y)
    if op in ('mean', 'sum', 'amin', 'argmax', 'sort'):
        tag = {'mean': 'dim', 'sum': 'dim_IntList'}.get(op, 'default')
        return tag, (x, 1 if op in ('argmax', 'sort') else [1])
    if op == 'softmax': return 'int', (x, 1)
    if op == 'select': return 'int', (x, 1, 3)
    if op == 'masked_fill_': return 'Scalar', (x, y < 0.5, -1.)
    if op == 'scatter': return 'src', (x, 1, index.repeat(n, 1), y[:, :128].contiguous())
    if op == 'index_select': return 'default', (x, 1, index)
    if op == 'gather': return 'default', (x, 1, index.repeat(n, 1))
    if op == 'contiguous': return 'default', (x.t(),)
    if op == 'reshape': return 'default', (x.t(), [-1])
    if op in ('stack', 'cat'): return 'default', ([x, y], 0)
    if op in ('linear', 'matmul'): return 'default', (x, t.randn(256, 256, device='npu'))
    if op == 'binary_cross_entropy_with_logits': return 'default', (x, y, None, None, 0)
    if op == 'logit': x = x * 0.8
    return 'default', (x,)


def check(op, method, plan):
    import torch as t
    import torch_npu
    import triton
    from ascend_register import CheckedOps
    from kernelgenbench.dataset import Autograd
    from torch.utils._python_dispatch import TorchDispatchMode

    t.npu.set_device(0)
    x = t.ones(8, device='npu')
    with CheckedOps({'neg': [('neg', lambda self: self, Autograd.disable)]}) as probe:
        wrong = t.neg(x)
    assert probe.hits == {'neg': 1} and t.equal(wrong, x) and t.equal(t.neg(x), -x)
    src = Path(plan['path'])
    if digest(src) != plan['sha']: raise RuntimeError('Source changed')
    spec = importlib.util.spec_from_file_location('candidate', src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['candidate'] = mod
    spec.loader.exec_module(mod)
    launches = []
    original = triton.runtime.JITFunction.run

    def counted(jit, *args, **kw):
        result = original(jit, *args, **kw)
        if result is not None and not kw.get('warmup') and Path(jit.fn.__code__.co_filename).resolve() == src.resolve():
            launches.append(jit.fn.__name__)
        return result

    class Guard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func._schema.name == 'aten::' + op:
                raise RuntimeError('Native fallback: ' + str(func))
            return func(*args, **(kwargs or {}))

    rows = []
    for n in (63, 1024):
        t.manual_seed(42 + n)
        tag, args = inputs(t, op, n)
        key = op if tag == 'default' else op + '.' + tag
        native = getattr(getattr(t.ops.aten, op), tag)
        fn = getattr(mod, key.replace('.', '_'))
        def fresh():
            return (args[0].clone(), *args[1:]) if op == 'masked_fill_' else args
        expected = native(*fresh())
        t.npu.synchronize()
        triton.runtime.JITFunction.run = counted
        try:
            launches.clear()
            sample = fresh()
            with CheckedOps({op: [(key, fn, Autograd.disable)]}) as reg:
                actual = native(*sample)
            t.npu.synchronize()
            if not launches or reg.hits != {key: 1}: raise RuntimeError('Missing candidate launch or dispatch')
            registered = launches.copy()
            t.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4, equal_nan=True)
            launches.clear()
            sample = fresh()
            with Guard():
                actual = fn(*sample)
            t.npu.synchronize()
            if launches != registered: raise RuntimeError('Direct launch mismatch')
            t.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4, equal_nan=True)
            launches.clear()
            t.testing.assert_close(native(*fresh()), expected, equal_nan=True)
            if launches: raise RuntimeError('Native contaminated')

            def measure(f, is_candidate):
                batches = [fresh() for _ in range(25)]
                launches.clear()
                for a in batches[:5]: f(*a)
                if launches != (registered * 5 if is_candidate else []):
                    raise RuntimeError('Warmup launch mismatch')
                t.npu.synchronize()
                launches.clear()
                triton.runtime.JITFunction.run = original
                start = time.perf_counter_ns()
                for a in batches[5:]: result = f(*a)
                t.npu.synchronize()
                us = (time.perf_counter_ns() - start) / 20000
                triton.runtime.JITFunction.run = counted
                t.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4, equal_nan=True)
                f(*fresh())
                if launches != (registered if is_candidate else []):
                    raise RuntimeError('Post-timing launch mismatch')
                return us

            samples = [[], []]
            for i in range(4):
                for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                    samples[j].append(measure((native, fn)[j], j))
            rows.append(dict(n=n, key=key, hits=reg.hits, kernels=registered, native_us=samples[0], candidate_us=samples[1], speedup=statistics.median(samples[0])/statistics.median(samples[1])))
        finally:
            triton.runtime.JITFunction.run = original
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    plan = OUT/'plan.json'
    if not plan.exists():
        frozen = {}
        for op in json.loads((OLD/'experiment.json').read_text())['operators']:
            pair = {}
            for m in METHODS:
                d = OLD/m/op
                state = json.loads((d/'state.json').read_text())
                if state['status'] != 'passed': break
                src = d/('workspace_%d' % state['attempts'][-1]['attempt'])/'kernel.py'
                pair[m] = dict(path=str(src), sha=digest(src))
            if len(pair) == 2: frozen[op] = pair
        assert len(frozen) == 31
        plan.write_text(json.dumps(frozen, indent=2))
    frozen = json.loads(plan.read_text())
    if len(sys.argv) not in (1, 3): raise ValueError('expected no arguments or OP METHOD')
    if len(sys.argv) == 3:
        op, m = sys.argv[1:]
        job = frozen[op][m]
        try:
            result = dict(rows=check(op, m, job), status='pass')
        except Exception as e:
            traceback.print_exc()
            result = dict(status='excluded', reason=str(e)[-500:])
        (OUT/f'{op}.{m}.json').write_text(json.dumps({**job, **result}, indent=2))
        return
    for i, op in enumerate(['neg'] + [k for k in frozen if k != 'neg']):
        for m in METHODS[::1 if i % 2 == 0 else -1]:
            file = OUT/f'{op}.{m}.json'
            if file.exists(): continue
            with file.with_suffix('.log').open('w') as log:
                rc = subprocess.call(['timeout','-k','10','240',sys.executable,'-B',__file__,op,m], stdout=log, stderr=subprocess.STDOUT)
            if rc or not file.exists(): file.write_text(json.dumps(dict(status='excluded',reason=f'exit {rc}')))
            print(op, m, json.loads(file.read_text())['status'], flush=True)


if __name__ == '__main__': main()
