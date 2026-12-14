import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .environment import discover
from .models import Check, ValidationReport


def _load_case(case_dir: Path) -> Tuple[Dict[str, Any], List[Check]]:
    checks: List[Check] = []
    manifest_path = case_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}, [Check("manifest", "fail", "manifest.json is missing")]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, [Check("manifest", "fail", "invalid JSON: %s" % exc)]
    required = {"schema", "name", "source", "op", "kernel", "inputs", "tolerance", "targets"}
    missing = sorted(required - set(manifest))
    if missing:
        checks.append(Check("manifest.required", "fail", "missing: %s" % ", ".join(missing)))
    else:
        checks.append(Check("manifest.required", "pass", "required intake fields present"))
    if manifest.get("schema") != 1:
        checks.append(Check("manifest.schema", "fail", "schema must be 1"))
    if manifest.get("source") not in ("kernelgen", "kernelbench", "manual"):
        checks.append(Check("manifest.source", "fail", "unsupported source"))
    targets = manifest.get("targets", {})
    if not set(targets.get("routes", [])) <= {"a1", "a2"}:
        checks.append(Check("manifest.targets.routes", "fail", "routes must be a1 or a2"))
    if not set(targets.get("levels", [])) <= {"kernel", "op", "framework"}:
        checks.append(Check("manifest.targets.levels", "fail", "unknown validation level"))
    inputs = manifest.get("inputs", [])
    allowed_dtypes = {"float32", "float16", "bfloat16"}
    if not inputs:
        checks.append(Check("manifest.inputs", "fail", "at least one reproducible input is required"))
    elif any(item.get("dtype") not in allowed_dtypes for item in inputs):
        checks.append(Check("manifest.inputs", "fail", "unsupported dtype"))
    else:
        checks.append(Check("manifest.inputs", "pass", "%d reproducible inputs" % len(inputs)))
    tolerance = manifest.get("tolerance", {})
    if not isinstance(tolerance.get("max_abs_err"), (int, float)) or tolerance.get("max_abs_err", 0) <= 0:
        checks.append(Check("manifest.tolerance", "fail", "max_abs_err must be positive"))
    else:
        checks.append(Check("manifest.tolerance", "pass", "tolerance declared"))
    return manifest, checks


def _parse(path: Path) -> Tuple[ast.Module, List[Check]]:
    try:
        return ast.parse(path.read_text(encoding="utf-8")), []
    except SyntaxError as exc:
        return ast.Module(body=[], type_ignores=[]), [Check("python.syntax", "fail", str(exc))]


def _validate_python(case_dir: Path, manifest: Dict[str, Any]) -> List[Check]:
    checks: List[Check] = []
    kernel_spec = manifest.get("kernel", {})
    kernel_path = case_dir / kernel_spec.get("module", "")
    reference_spec = manifest.get("reference", {})
    reference_path = case_dir / reference_spec.get("module", "")
    for label, path in (("kernel", kernel_path), ("reference", reference_path)):
        if not path.is_file():
            checks.append(Check("%s.file" % label, "fail", "%s is missing" % path.name))
            continue
        tree, errors = _parse(path)
        checks.extend(errors)
        if errors:
            continue
        names = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        entry = kernel_spec.get("entry") if label == "kernel" else reference_spec.get("entry")
        if entry not in names:
            checks.append(Check("%s.entry" % label, "fail", "entry %r is not defined" % entry))
        else:
            checks.append(Check("%s.entry" % label, "pass", entry))
        if label == "kernel":
            jit_count = sum(
                1
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(getattr(dec, "attr", None) == "jit" or getattr(dec, "id", None) == "jit" for dec in node.decorator_list)
            )
            if jit_count == 0:
                checks.append(Check("kernel.triton", "fail", "no @triton.jit function"))
            else:
                checks.append(Check("kernel.triton", "pass", "%d @triton.jit function(s)" % jit_count))
            source = path.read_text(encoding="utf-8")
            for token in ("pointwise_dynamic", "unary_autograd", "tl_extra_shim"):
                if token in source:
                    checks.append(Check("flaggems.%s" % token, "pass", "%s present" % token))
                else:
                    checks.append(Check("flaggems.%s" % token, "warn", "%s not found; adapter may be intentionally lower-level" % token))
    return checks


def validate_case(case_dir: Path) -> ValidationReport:
    manifest, checks = _load_case(case_dir)
    if manifest:
        checks.extend(_validate_python(case_dir, manifest))
    environment = discover()
    if not environment["runtime_ready"]:
        checks.append(Check("runtime", "blocked", "torch, torch_npu, and triton are required for runtime validation"))
    else:
        checks.append(Check("runtime", "ready", "runtime imports are available"))
    hard_fail = any(check.status == "fail" for check in checks)
    blocked = any(check.status == "blocked" for check in checks)
    status = "fail" if hard_fail else ("blocked" if blocked else "pass")
    return ValidationReport(case=case_dir.name, status=status, checks=checks, environment=environment)


def write_report(report: ValidationReport, case_dir: Path) -> None:
    (case_dir / "report.json").write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# %s validation report" % report.case, "", "status: `%s`" % report.status, "", "| Check | Status | Message |", "|---|---|---|"]
    lines.extend("| %s | %s | %s |" % (c.name, c.status, c.message.replace("|", "\\|")) for c in report.checks)
    (case_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
