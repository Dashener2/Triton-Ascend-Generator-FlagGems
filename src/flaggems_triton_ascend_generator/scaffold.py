import json
import shutil
from pathlib import Path
from typing import Any, Dict


def _manifest(name: str) -> Dict[str, Any]:
    return {
        "schema": 1,
        "name": name,
        "source": "manual",
        "source_detail": "flaggems-triton-ascend-generator",
        "op": name,
        "expect": "ok",
        "kernel": {"module": "kernel.py", "entry": "%s" % name},
        "reference": {"module": "reference.py", "entry": "%s_reference" % name},
        "inputs": [
            {"name": "x_tail_fp32", "shape": [257], "dtype": "float32", "seed": 17},
            {"name": "x_fp16", "shape": [4097], "dtype": "float16", "seed": 19},
            {"name": "x_bf16", "shape": [5000], "dtype": "bfloat16", "seed": 23},
        ],
        "tolerance": {"max_abs_err": 1e-5},
        "perf": {"shape": [8192, 8192], "dtype": "bfloat16", "warmup": 20, "iters": 100},
        "framework": {"a1": {"aten_op": "aten.%s" % name}},
        "targets": {"routes": ["a1"], "levels": ["kernel", "op", "framework"]},
        "device": {"profiles": ["ascend910"], "note": "Use the actual locked profile at runtime."},
        "notes": "Generated case must pass kernel accuracy, sentinel, op registration, and framework evidence before promotion.",
    }


def scaffold(name: str, kernel: Path, reference: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(kernel, output / "kernel.py")
    shutil.copy2(reference, output / "reference.py")
    manifest = _manifest(name)
    groups = [[spec] for spec in manifest['inputs']]
    manifest['inputs'] = groups[0]
    groups.append([dict(name='x', shape=manifest['perf']['shape'], dtype=manifest['perf']['dtype'], seed=42)])
    (output / 'matrix.json').write_text(json.dumps(groups, indent=2) + '\n', encoding='utf-8')
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# %s\n\nThis is a FlagGems/FlagOS-OP intake case. Run the plugin validator before runtime tests.\n" % name,
        encoding="utf-8",
    )
