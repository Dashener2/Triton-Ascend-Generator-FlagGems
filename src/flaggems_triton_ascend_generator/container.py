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
    args = [docker, "run", "--rm", "--network", "host", "-v", "%s:/workspace" % workdir.resolve(), "-w", "/workspace"]
    if device is not None:
        args.extend(["--device", device])
    args.extend([image] + command)
    if dry_run:
        print(shlex.join(args))
        return 0
    return subprocess.call(args)
