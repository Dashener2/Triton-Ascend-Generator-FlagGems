import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from flaggems_triton_ascend_generator.cli import main
from flaggems_triton_ascend_generator.optimize import ladder, score, sha


def evidence(times):
    rows = [dict(case_idx=i, status='pass', launches=['test'],
                 framework={'avg_latency_ms': 1}, implementation={'avg_latency_ms': t})
            for i, t in enumerate(times)]
    return dict(total_cases=len(rows), passed_cases=len(rows), failed_cases=0, per_shape_results=rows)


class OptimizationTests(unittest.TestCase):
    def test_required_cases(self):
        data = evidence([0.25, 2])
        self.assertTrue(score(data, 2, 'geometric_mean', 1)['target_reached'])
        self.assertFalse(score(data, 2, 'each_required_case', 1)['target_reached'])
        with self.assertRaises(ValueError):
            score(data, 3, 'geometric_mean', 1)
        data['per_shape_results'][1]['launches'] = []
        with self.assertRaises(ValueError):
            score(data, 2, 'geometric_mean', 1)

    def test_scale_only_grid_bound_variable(self):
        src = 'def f(x):\n b = 1024\n k[triton.cdiv(x, b)](x, BLOCK=b)\n'
        variants = list(ladder(src))
        self.assertIn(b'b = 2048', variants[0][1])
        self.assertIn(b'b = 512', variants[-1][1])
        self.assertFalse(list(ladder(src.replace('x, b)', 'x, 1024)'))))

    def test_recheck_regression_keeps_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            (case/'manifest.json').write_text(json.dumps(dict(kernel={'module':'kernel.py'},
                reference={'module':'reference.py'}, inputs=[{'name':'x'}])))
            for name in ('kernel.py', 'reference.py', 'variant.py'):
                (case/name).write_text('# ' + name)
            timings = iter([1, 0.5, 1.2, 1])
            def worker(cmd, **kwargs):
                folder = Path(cmd[-1])
                result = evidence([next(timings)])
                result['sha256'] = sha(folder/'kernel.py')
                (folder/'perf_result.json').write_text(json.dumps(result))
                return type('Process', (), {'wait': lambda self, timeout: 0})()
            with patch('subprocess.Popen', worker), self.assertRaises(SystemExit) as exit_code:
                main(['optimize', tmp, '--output', str(case/'run'), '--candidate', str(case/'variant.py')])
            self.assertEqual(exit_code.exception.code, 0)
            self.assertEqual(sha(case/'run/best.py'), sha(case/'kernel.py'))
