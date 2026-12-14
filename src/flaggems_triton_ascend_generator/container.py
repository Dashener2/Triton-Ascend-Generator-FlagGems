import shlex
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional


def run_in_container(
    image: str,
    command: List[str],
    workdir: Path,
    device: Optional[str] = None,
    dry_run: bool = False,
) -> int:
    """Run a validation command with the case mounted into a Docker container."""
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("docker is not available")
    if not workdir.is_dir():
        raise ValueError("case directory does not exist: %s" % workdir)
    args = [docker, "run", "--rm", "--network", "host"]
    # Ascend runtime needs device nodes and host driver libraries; the image alone is not enough.
    for name in ("davinci0", "davinci_manager", "devmm_svm", "hisi_hdc"):
        args.extend(["--device", "/dev/%s" % name])
    for source, target in (
        ("/usr/local/dcmi", "/usr/local/dcmi"),
        ("/usr/local/bin/npu-smi", "/usr/local/bin/npu-smi"),
        ("/usr/local/Ascend/driver", "/usr/local/Ascend/driver"),
        ("/usr/local/Ascend/driver/version.info", "/usr/local/Ascend/driver/version.info"),
        ("/etc/ascend_install.info", "/etc/ascend_install.info"),
    ):
        if Path(source).exists():
            args.extend(["-v", "%s:%s:ro" % (source, target)])
    args.extend(["-v", "%s:/workspace" % workdir.resolve(), "-w", "/workspace"])
    if device is not None:
        args.extend(["--device", device])
    args.extend([image] + command)
    if dry_run:
        print(shlex.join(args))
        return 0
    return subprocess.call(args)


def exec_in_container(name: str, command: List[str]) -> int:
    """Run in an already-running, operator-selected NPU container."""
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("docker is not available")
    return subprocess.call([docker, "exec", name] + command)
