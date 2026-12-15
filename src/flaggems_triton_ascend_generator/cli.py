import argparse
import json
from pathlib import Path

from .environment import print_discovery
from .scaffold import scaffold
from .validator import validate_case, write_report
from .container import exec_in_container, run_in_container


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="flaggems-triton-ascend")
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("env", help="discover usable Python/CANN/container environments")
    env.add_argument("--json", action="store_true", dest="as_json")

    make = sub.add_parser("scaffold", help="create a FlagOS-OP intake case")
    make.add_argument("--name", required=True)
    make.add_argument("--kernel", type=Path, required=True)
    make.add_argument("--reference", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)

    container = sub.add_parser("container", help="run a command in an explicit Docker image")
    container.add_argument("--image", help="Docker image; required unless --existing is used")
    container.add_argument("--case", type=Path, required=True)
    container.add_argument("--device", help="optional host device path, e.g. /dev/davinci0")
    container.add_argument("--dry-run", action="store_true")
    container.add_argument("--existing", help="reuse an already-running NPU container instead of docker run")
    container.add_argument("container_command", nargs=argparse.REMAINDER)

    validate = sub.add_parser("validate", help="validate a FlagOS-OP intake case")
    validate.add_argument("case", type=Path)

    tune = sub.add_parser('optimize', help='Verify, benchmark and select Ascend candidates')
    tune.add_argument('case', type=Path)
    tune.add_argument('--output', type=Path, required=True)
    tune.add_argument('--candidate', type=Path, action='append', default=[])
    tune.add_argument('--target', type=float, default=1.0)
    tune.add_argument('--policy', choices=['geometric_mean', 'each_required_case'], default='geometric_mean')
    tune.add_argument('--evaluator', type=Path, help='CANNBot evaluate_performance.py')
    tune.add_argument('--timeout', type=int, default=300)
    tune.add_argument('--no-scale', action='store_true')
    tune.add_argument('--device', type=int, default=0)
    cb = sub.add_parser('cannbot', help='Prepare skills, inspect an optimized run or record evidence')
    cb.add_argument('action', choices=['prepare', 'scan', 'step', 'ir', 'sim', 'archive', 'loop'])
    cb.add_argument('--proposal', type=Path)
    cb.add_argument('--proposer', type=Path)
    cb.add_argument('--rounds', type=int, default=50)
    cb.add_argument('--candidate', type=Path)
    cb.add_argument('--reason')
    cb.add_argument('--project', type=Path, default=Path.cwd())
    cb.add_argument('--run', type=Path)
    cb.add_argument('--platform', required=False, choices=['a2','a3','950'])
    cb.add_argument('--soc')
    cb.add_argument('--timeout', type=int, default=480)
    cb.add_argument('--case-index', type=int)
    cb.add_argument('--point', type=int, choices=range(1,34))
    args = parser.parse_args(argv)
    if args.command == 'cannbot':
        from .cannbot import execute
        try:
            execute(args)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
        return
    if args.command == 'optimize':
        from .optimize import optimize
        try:
            raise SystemExit(optimize(args))
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
    if args.command == "env":
        print_discovery(args.as_json)
    elif args.command == "scaffold":
        scaffold(args.name, args.kernel, args.reference, args.output)
        print("created %s" % args.output)
    elif args.command == "container":
        if not args.container_command:
            parser.error("container requires a command after --")
        command = args.container_command[1:] if args.container_command[0] == "--" else args.container_command
        if args.existing:
            raise SystemExit(exec_in_container(args.existing, command))
        if not args.image:
            parser.error("container requires --image unless --existing is used")
        raise SystemExit(run_in_container(args.image, command, args.case, args.device, args.dry_run))
    elif args.command == "validate":
        report = validate_case(args.case)
        write_report(report, args.case)
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        raise SystemExit(0 if report.status == "pass" else 2)
