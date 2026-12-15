import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from flaggems_triton_ascend_generator.cannbot import advance, artifacts, catalog, LATENCY


class BridgeTests(unittest.TestCase):
    def test_version_reset_and_repeated_failure(self):
        state = dict(cursor=1, excluded=[], failures={})
        for _ in range(3):
            advance(state, 1, False)
            self.assertEqual(state['cursor'], 2)
            advance(state, 2, True)
            self.assertEqual(state['excluded'], [])
        self.assertEqual(state['banned'], [1])
        self.assertEqual(state['cursor'], 2)

    def test_diagnostics_bound_to_case_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'ir-01'
            folder.mkdir()
            path = folder/'evidence.json'
            path.write_text(json.dumps(dict(sha256='abc', case_idx=1, artifacts={'ir':1})))
            self.assertEqual(artifacts(root, 'ir', 'abc', 1), [str(path)])
            self.assertFalse(artifacts(root, 'ir', 'abc', 0))
            self.assertFalse(artifacts(root, 'ir', 'def', 1))

    def test_missing_card_blocks_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root/LATENCY/'references'
            ref.mkdir(parents=True)
            (ref/'Index.md').write_text('| 1 | tile | all | yes | `KB:missing.md` |')
            with self.assertRaisesRegex(ValueError, 'Missing reference'):
                catalog(root, root)
