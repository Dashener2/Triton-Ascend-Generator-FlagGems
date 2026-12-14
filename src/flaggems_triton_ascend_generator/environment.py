import importlib.util
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict


def _version(module: str) -> str:
    try:
        mod = __import__(module)
        return str(getattr(mod, "__version__", "installed"))
    except Exception as exc:
        return "missing: %s" % exc.__class__.__name__


def discover() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "modules": {},
        "commands": {},
        "env": {
            key: os.environ.get(key)
            for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_RT_VISIBLE_DEVICES")
            if os.environ.get(key)
        },
    }
    for module in ("torch", "torch_npu", "triton"):
        result["modules"][module] = {
            "available": importlib.util.find_spec(module) is not None,
            "version": _version(module),
        }
    for command in ("npu-smi", "docker", "podman", "conda"):
        path = shutil.which(command)
        result["commands"][command] = path or "missing"
    docker = result["commands"]["docker"]
    if docker != "missing":
        try:
            proc = subprocess.run(
                [docker, "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            result["docker_images"] = [line for line in proc.stdout.splitlines() if line][:100]
        except Exception as exc:
            result["docker_images"] = {"error": str(exc)}
        try:
            proc = subprocess.run(
                [docker, "ps", "--format", "{{.Names}}\t{{.Image}}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            result["docker_containers"] = [line for line in proc.stdout.splitlines() if line][:100]
        except Exception as exc:
            result["docker_containers"] = {"error": str(exc)}
    npu_smi = result["commands"]["npu-smi"]
    if npu_smi != "missing":
        try:
            proc = subprocess.run([npu_smi, "info"], capture_output=True, text=True, timeout=5)
            result["npu_smi"] = {"returncode": proc.returncode, "stdout": proc.stdout[:4000], "stderr": proc.stderr[:1000]}
        except Exception as exc:
            result["npu_smi"] = {"error": str(exc)}
    result["runtime_ready"] = all(result["modules"][m]["available"] for m in ("torch", "torch_npu", "triton"))
    return result


def print_discovery(as_json: bool = False) -> None:
    result = discover()
    if as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print("python: %s (%s)" % (result["python"], result["python_version"]))
    for name, info in result["modules"].items():
        print("%-12s %s" % (name, info["version"]))
    print("runtime_ready: %s" % result["runtime_ready"])
