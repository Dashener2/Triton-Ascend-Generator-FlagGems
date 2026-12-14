#!/usr/bin/env python3
"""Resumable three-way Agent/KernelGenBench experiment runner."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SKILL = ROOT / "skills" / "flaggems-triton-ascend"
PLUGIN_AGENTS = ROOT / "AGENTS.md"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def operator_prompt(bench_root: Path, operator: str) -> Path:
    return bench_root / "agent_bench" / "prompts" / "KernelGenBench" / (operator.replace("::", "__") + ".md")


def validate_operator_list(bench_root: Path, operators: List[str]) -> List[str]:
    valid = []
    for op in operators:
        path = operator_prompt(bench_root, "aten::" + op)
        if path.exists():
            valid.append(op)
        else:
            print("WARNING: missing prompt, excluding %s (%s)" % (op, path))
    return valid


def prepare_workspace(path: Path, method: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if method == "plugin":
        skill_dst = path / ".opencode" / "skills" / "flaggems-triton-ascend"
        skill_dst.parent.mkdir(parents=True, exist_ok=True)
        if not skill_dst.exists():
            shutil.copytree(PLUGIN_SKILL, skill_dst)
        agents_dst = path / "AGENTS.md"
        if not agents_dst.exists():
            shutil.copy2(PLUGIN_AGENTS, agents_dst)


def run_command(cmd: List[str], cwd: Path, timeout: int, log_path: Path, env: Dict[str, str]) -> Dict:
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        try:
            proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            return {"returncode": proc.returncode, "duration_seconds": round(time.time() - started, 3), "timeout": False}
        except subprocess.TimeoutExpired:
            return {"returncode": None, "duration_seconds": round(time.time() - started, 3), "timeout": True}
        except Exception as exc:
            log.write("\nrunner exception: %r\n" % (exc,))
            return {"returncode": None, "duration_seconds": round(time.time() - started, 3), "timeout": False, "exception": repr(exc)}


def extract_kernel_from_agent_log(log_path: Path, kernel_path: Path) -> bool:
    """Materialize the final fenced code when an Agent only printed it."""
    if kernel_path.exists():
        return True
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    # OpenCode --format json emits JSONL; collect assistant text fields before
    # searching markdown fences. Plain-text logs remain supported as well.
    text_parts = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
            part = event.get("part", {})
            value = part.get("text")
            if isinstance(value, str):
                text_parts.append(value)
        except json.JSONDecodeError:
            pass
    searchable = "\n".join(text_parts) if text_parts else text
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", searchable, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return False
    candidates = [block for block in blocks if "triton" in block or "@triton" in block]
    code = max(candidates or blocks, key=len)
    kernel_path.write_text(code.strip() + "\n", encoding="utf-8")
    return True


def render_command(template: str, operator: str, workspace: Path, prompt: Path, attempt: int, args=None) -> List[str]:
    container_workspace = str(workspace)
    if args is not None and args.host_root and args.container_root:
        try:
            container_workspace = str(workspace).replace(str(args.host_root), str(args.container_root), 1)
        except Exception:
            pass
    values = {
        "operator": "aten::" + operator,
        "workspace": str(workspace),
        "container_workspace": container_workspace,
        "prompt": str(prompt),
        "attempt": str(attempt),
    }
    return shlex.split(template.format(**values))


def generate(method: str, operator: str, workspace: Path, prompt: Path, attempt: int, args) -> Dict:
    env = os.environ.copy()
    env["GEMS_VENDOR"] = "ascend"
    env["ASCEND_RT_VISIBLE_DEVICES"] = env.get("ASCEND_RT_VISIBLE_DEVICES", "0")
    if method in ("plugin", "bare"):
        binary = args.opencode_bin
        platform_request = (
            "\n\nTarget platform contract for this experiment: Ascend NPU using torch_npu and triton-ascend. "
            "Generate an executable Ascend Triton kernel; do not emit CUDA-only code, is_cuda checks, or CUDA device APIs. "
            "The implementation will be verified on an Ascend NPU.\n"
        )
        command = [binary, "run", prompt.read_text(encoding="utf-8") + platform_request, "--format", "json", "--dir", str(workspace)]
        if args.opencode_model:
            command.extend(["--model", args.opencode_model])
    else:
        if not args.kernelgen_command:
            return {"status": "skipped", "reason": "not_configured"}
        command = render_command(args.kernelgen_command, operator, workspace, prompt, attempt, args)
    log_path = workspace / ("generation_attempt_%d.log" % attempt)
    result = run_command(command, workspace, args.timeout, log_path, env)
    kernel = workspace / "kernel.py"
    if result.get("returncode") == 0:
        extract_kernel_from_agent_log(log_path, kernel)
    result.update({"status": "generated" if result.get("returncode") == 0 and kernel.exists() else "failed", "kernel": str(kernel) if kernel.exists() else None})
    return result


def verify(method: str, operator: str, workspace: Path, args) -> Dict:
    if not args.verify_command:
        return {"status": "not_configured"}
    command = render_command(args.verify_command, operator, workspace, workspace / "prompt.md", 0, args)
    result = run_command(command, workspace, args.verify_timeout, workspace / "verification.log", os.environ.copy())
    result["status"] = "passed" if result.get("returncode") == 0 else "failed"
    return result


def run_pair(method: str, operator: str, run_dir: Path, args) -> Dict:
    pair_dir = run_dir / method / operator
    pair_dir.mkdir(parents=True, exist_ok=True)
    state_path = pair_dir / "state.json"
    state = load_json(state_path, {"method": method, "operator": operator, "status": "pending", "attempts": []})
    if state.get("status") in ("passed", "skipped") and not args.force:
        return state
    prompt = operator_prompt(args.kernelgenbench, "aten::" + operator)
    pair_dir.joinpath("prompt.md").write_text(prompt.read_text(encoding="utf-8"), encoding="utf-8")
    for attempt in range(len(state.get("attempts", [])), args.max_retries + 1):
        workspace = pair_dir / ("workspace_%d" % attempt)
        prepare_workspace(workspace, method)
        generated = generate(method, operator, workspace, prompt, attempt, args)
        entry = {"attempt": attempt, "started_at": utc_now(), "generation": generated}
        if generated.get("status") == "skipped":
            state.update({"status": "skipped", "reason": generated.get("reason"), "attempts": state.get("attempts", []) + [entry], "updated_at": utc_now()})
            save_json(state_path, state)
            return state
        if generated.get("status") == "generated":
            entry["verification"] = verify(method, operator, workspace, args)
            if entry["verification"].get("status") == "passed":
                state.update({"status": "passed", "attempts": state.get("attempts", []) + [entry], "updated_at": utc_now()})
                save_json(state_path, state)
                return state
        state["attempts"] = state.get("attempts", []) + [entry]
        state.update({"status": "retrying" if attempt < args.max_retries else "failed", "updated_at": utc_now()})
        save_json(state_path, state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernelgenbench", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--method", default="plugin,bare,kernelgen")
    parser.add_argument("--operators", default=None, help="comma-separated names; default is the 40-op experiment list")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--verify-timeout", type=int, default=900)
    parser.add_argument("--opencode-bin", default="opencode")
    parser.add_argument("--opencode-model", default=None)
    parser.add_argument("--kernelgen-command", default=os.environ.get("FLAGGEMS_KERNELGEN_COMMAND"))
    parser.add_argument("--verify-command", default=os.environ.get("FLAGGEMS_VERIFY_COMMAND"))
    parser.add_argument("--host-root", type=Path, default=Path("/home/daizijian/shener"))
    parser.add_argument("--container-root", default="/workspace")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    experiment = json.loads((Path(__file__).with_name("experiment.json")).read_text())
    operators = (args.operators.split(",") if args.operators else experiment["operators"])
    operators = validate_operator_list(args.kernelgenbench, operators)
    methods = args.method.split(",")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = {}
    for key, value in vars(args).items():
        config_snapshot[key] = str(value) if isinstance(value, Path) else value
    save_json(args.run_dir / "experiment.json", {"started_at": utc_now(), "operators": operators, "methods": methods, "config": config_snapshot})
    for method in methods:
        for operator in operators:
            print("[%s] %s" % (method, operator), flush=True)
            result = run_pair(method, operator, args.run_dir, args)
            print("  -> %s" % result.get("status"), flush=True)
    print("complete: %s" % args.run_dir)


if __name__ == "__main__":
    main()
