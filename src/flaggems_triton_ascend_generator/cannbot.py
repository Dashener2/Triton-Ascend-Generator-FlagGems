"""Read installed CANNBot assets and attach diagnostics to verified trials."""
import collections
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace

from .optimize import optimize, save, sha

LATENCY = 'triton-latency-optimizer'
SIM = 'triton-simulator-optimizer'
SKILLS = (LATENCY, SIM, 'triton-task-extractor', 'triton-op-designer', 'triton-op-coding',
          'triton-precision-debug', 'triton-op-verifier',
          'triton-mfu-analyzer', 'knowledge-ingest', 'npu-arch')


def prepare(project, assets):
    for name in SKILLS:
        src = next((project/root/'skills'/name for root in ('.agents', '.opencode', '.claude')
                    if (project/root/'skills'/name/'SKILL.md').is_file()), None)
        if not src:
            raise ValueError('Missing CANNBot skill: ' + name)
        shutil.copytree(src, assets/name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', 'evals', 'tests', 'ir_output'))


def catalog(assets, kb):
    skill = assets/LATENCY
    points = {}
    for line in (skill/'references/Index.md').read_text().splitlines():
        if not re.match(r'^\|\s*\d+\s*\|', line):
            continue
        number, name, applies, hit, refs = line.strip('|').split('|', 4)
        paths = [kb/ref[3:] if ref.startswith('KB:') else skill/ref
                 for ref in re.findall(r'`((?:KB:|references/)[^`]+\.md)`', refs)]
        if not paths or not all(p.is_file() for p in paths):
            raise ValueError('Missing reference: ' + refs)
        points[int(number)] = dict(name=name.strip(), applies=applies.strip(), hit=hit.strip(),
                                   cards=[str(p) for p in paths])
    if set(points) != set(range(1, 34)):
        raise ValueError('Expected CANNBot optimization points 1..33')
    return points


def evidence(run):
    report = json.loads((run/'summary.json').read_text())
    if report['status'] != 'verified' or sha(run/'best.py') != report['sha256']:
        raise ValueError('Missing verified best.py or changed source')
    for key, value in report['frozen'].items():
        if sha(run/key) != value:
            raise ValueError('Changed reference or matrix')
    contract = json.loads((run/'contract.json').read_text())
    final = run/report['final']
    for name in ('verify_result', 'perf_result'):
        data = json.loads((final/(name+'.json')).read_text())
        rows = data['per_shape_results']
        if (data['sha256'] != report['sha256'] or not rows or len(rows) != len(contract['groups'])
                or data['passed_cases'] != len(rows) or data['failed_cases'] or
                any(r['case_idx'] != i or r['status'] != 'pass' or not r['launches'] for i,r in enumerate(rows))):
            raise ValueError('Incomplete or stale ' + name)
    return report, contract, data


def collect(cmd, dest, env, timeout, logfile='collect.log'):
    with (dest/logfile).open('w') as log:
        rc = subprocess.call(['timeout','-k','15',str(timeout), *map(str,cmd)], cwd=dest,
                             env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc:
        raise ValueError(f'Collector exit {rc}: {dest/logfile}')


def diagnostics(args, assets, run, contract, data, index, dest):
    row = data['per_shape_results'][index]
    env = dict(os.environ, IR_OUTPUT_DIR=str(dest), BISHENGIR_TARGET=data['device'],
               TRITON_CACHE_DIR=str(dest/'cache'), PYTHONPATH=os.pathsep.join(sys.path))
    driver = dest/'replay_case.py'
    driver.write_text('#!/usr/bin/env python3\nfrom flaggems_triton_ascend_generator.cannbot import replay\n'
                      f'replay({str(run)!r}, {index})\n')
    driver.chmod(0o755)
    if args.action == 'ir':
        # Isolate the upstream helper's fixed /tmp log names across jobs.
        script = assets/LATENCY/'scripts/run_and_extract.sh'
        local = dest/'extract.sh'
        helper = script.read_text().replace('/tmp/', '${IR_OUTPUT_DIR}/')
        helper = helper.replace('kernel.ttadapter.mlir > "$OUTPUT_FILE"',
                                '"$INPUT_IR" > "$OUTPUT_FILE"').replace(
            '    TARGET="${BISHENGIR_TARGET',
            '    INPUT_IR=kernel.ttadapter.mlir\n'
            '    if [ -f kernel.mlir ]; then INPUT_IR=kernel.mlir; fi\n'
            '    TARGET="${BISHENGIR_TARGET')
        local.write_text(helper)
        collect(['bash',local,driver], dest, env, args.timeout)
        counts = {}
        for path in dest.glob('*_last_pass.mlir'):
            text = path.read_text()
            ops = collections.Counter(re.findall(r'\b(?:arith|hivm|memref|vector|scf|linalg|tt)\.[\w.]+', text))
            if ops:
                counts[path.name] = dict(ops.most_common(30))
        if not counts or 'DONE' not in (dest/'collect.log').read_text(errors='replace'):
            raise ValueError(f'No usable last-pass IR: {dest}/collect.log')
        return counts
    result = {}
    for kernel in dict.fromkeys(row['launches']):
        if not kernel.isidentifier():
            raise ValueError('Invalid kernel name')
        folder = dest/kernel
        folder.mkdir()
        collect(['bash',assets/SIM/'scripts/collect.sh','--case',driver,'--kernel',kernel,
                 '--out','profile_data','--soc',args.soc or data['device'],'--timeout','180'],folder,env,args.timeout)
        csvs = [str(p.relative_to(dest)) for p in folder.rglob('*.csv') if p.stat().st_size]
        if not csvs:
            raise ValueError(f'No simulator CSV: {folder}/collect.log')
        cycles = collections.Counter()
        for path in folder.rglob('*instr_exe.csv'):
            with path.open() as stream:
                for line in csv.DictReader(stream):
                    cycles[line['pipe']] += int(line['cycles'])
        if not cycles:
            raise ValueError('Missing simulator pipe data')
        result[kernel] = dict(files=csvs, summed_instruction_cycles=dict(cycles.most_common()))
    return result


def replay(run, index):
    from .npu_trial import entry, inputs, torch
    run = Path(run)
    _, contract, _ = evidence(run)
    torch.npu.set_device(contract['device'])
    fn = entry(run/'best.py', contract['manifest']['kernel']['entry'])
    with torch.no_grad():
        fn(*inputs(contract['groups'][index]))
        torch.npu.synchronize()
    print('DONE', flush=True)


def advance(state, point, accepted):
    if accepted:
        state.update(cursor=1, excluded=[])
    else:
        state['excluded'].append(point)
        failures = state['failures']
        failures[str(point)] = failures.get(str(point), 0) + 1
        state['cursor'] = point + 1
    state['banned'] = [int(k) for k,v in state['failures'].items() if v >= 3]
    while state['cursor'] in state['banned']:
        state['cursor'] += 1


def artifacts(root, kind, digest, index):
    paths = []
    for path in root.glob(kind+'-*/evidence.json'):
        record = json.loads(path.read_text())
        if record['sha256'] == digest and record['case_idx'] == index and record.get('artifacts'):
            paths.append(str(path))
    return paths


def step(args, project, dest, state, current, contract, points):
    point = args.point
    if not point or not args.reason or point < state['cursor'] or point in state['banned']:
        raise ValueError('Specify the next applicable --point and --reason')
    if point == 31 and not artifacts(args.run.resolve(), 'ir', sha(current/'best.py'), args.case_index):
        raise ValueError('Collect IR on the current winner first')
    if not args.candidate and point != 33:
        raise ValueError('Supply one Skill-generated --candidate for points 1..32')
    if args.candidate and sha(args.candidate) == sha(current/'best.py'):
        raise ValueError('Candidate unchanged')
    case = dest/'case'
    case.mkdir()
    shutil.copyfile(current/'best.py', case/'kernel.py')
    shutil.copyfile(current/'reference.py', case/'reference.py')
    save(case/'manifest.json', contract['manifest'])
    save(case/'matrix.json', contract['groups'])
    base = json.loads((current/'summary.json').read_text())
    output = dest/'result'
    evaluator = project/'.cannbot/plugins/triton-op-generator/workflows/evaluate_performance.py'
    rc = optimize(Namespace(case=case, output=output, target=base['target'], policy=base['policy'],
                            evaluator=evaluator if evaluator.exists() else None, timeout=args.timeout,
                            candidate=[args.candidate] if args.candidate else [], no_scale=point != 33,
                            device=contract['device']))
    if rc:
        raise ValueError(f'Baseline/recheck failed: {output}')
    result, new_contract, _ = evidence(output)
    if new_contract != contract or result['frozen'] != base['frozen']:
        raise ValueError('Contract changed during step')
    accepted = result['best'] != 'iter_00'
    record = dict(point=point, scan_from=state['cursor'], reason=args.reason,
                  cards=points[point]['cards'], accepted=accepted, result=str(output),
                  gain=result['speedup_vs_baseline'], sha256=result['sha256'])
    state['history'].append(record)
    if accepted:
        state['current'] = str(output)
    advance(state, point, accepted)
    return record


def loop(args):
    root = args.run.resolve()
    if (root/'loop_result.json').exists():
        finished = json.loads((root/'loop_result.json').read_text())
        report, _, _ = evidence(Path(finished['source']))
        if report['sha256'] != finished['sha256']:
            raise ValueError('Changed final winner')
        print('Already complete:', root/'loop_result.json')
        return
    if not args.platform or not 1 <= args.rounds <= 50:
        raise ValueError('Specify --platform and 1..50 rounds')
    proposal = args.proposal
    def invoke(action, **options):
        return execute(Namespace(**{**vars(args), 'action': action, **options}))
    while True:
        scan = invoke('scan')
        state = scan['state']
        current = Path(state['current'])
        report, _, _ = evidence(current)
        history = state['history']
        if report['target_reached'] or len(history) >= args.rounds:
            stop = 'target' if report['target_reached'] else 'budget'
            break
        if not scan['pending'] and not state.get('sim_review'):
            if not scan['sim']:
                invoke('sim')
            state.update(cursor=1, excluded=[], sim_review=True)
            save(root/'scan_state.json', state)
            continue
        if not scan['pending']:
            stop = 'exhausted'
            break
        request = root/'request.json'
        scan['source'] = str(current/'best.py')
        scan['round'] = len(history)
        scan['skill'] = str(args.project.resolve()/'.cannbot/flaggems-runtime'/LATENCY/'SKILL.md')
        save(request, scan)
        if args.proposer:
            proposal = Path(scan['directory'])/'proposal.json'
            collect([args.proposer.resolve(), request, proposal], proposal.parent, os.environ, args.timeout, 'proposer.log')
        if not proposal:
            print('Awaiting Skill proposal:', request)
            return
        decision = json.loads(proposal.read_text())
        proposal = None
        if decision['sha256'] != scan['sha256'] or decision['round'] != scan['round']:
            raise ValueError('Stale proposal')
        point = decision['point']
        reason = decision['reason']
        if not reason or (point is not None and (type(point) is not int or point not in scan['pending'])):
            raise ValueError('Invalid scan decision')
        if point is None or point >= 31:
            if not scan['ir']:
                invoke('ir')
                continue
        if point is None:
            if not scan['sim']:
                invoke('sim')
                state.update(cursor=1, excluded=[], sim_review=True)
                save(root/'scan_state.json', state)
                continue
            stop = 'exhausted: ' + reason
            break
        candidate = Path(decision['candidate']) if decision.get('candidate') else None
        invoke('step', point=point, reason=reason, candidate=candidate)
    result = invoke('archive', reason=stop)
    save(root/'loop_result.json', result)


def execute(args):
    project = args.project.resolve()
    assets = project/'.cannbot/flaggems-runtime'
    repo = Path(os.environ.get('CANNBOT_KNOWLEDGE_ROOT', project/'.cannbot/dependencies/triton-op-generator/cannbot-knowledge')).resolve()
    if repo.name == 'knowledge':
        repo = repo.parent
    if args.action == 'prepare':
        prepare(project, assets)
        print(len(catalog(assets, repo/'knowledge')), 'points ready:', assets)
        return
    if not args.run or args.timeout < 1:
        raise ValueError('Provide --run and positive timeout')
    if args.action == 'loop':
        return loop(args)
    root = args.run.resolve()
    state_file = root/'scan_state.json'
    state = (json.loads(state_file.read_text()) if state_file.exists() else
             dict(cursor=1, excluded=[], banned=[], failures={}, current=str(root), history=[]))
    run = Path(state['current'])
    report, contract, data = evidence(run)
    op = contract['manifest']['op']
    rows = data['per_shape_results']
    index = args.case_index if args.case_index is not None else min(rows, key=lambda r:r['speedup_vs_torch'])['case_idx']
    if not 0 <= index < len(rows):
        raise ValueError('Unknown case index')
    dest = Path(tempfile.mkdtemp(prefix=args.action+'-', dir=root))
    dest.chmod(0o755)
    print(dest, flush=True)
    record = dict(op=op, sha256=report['sha256'], case_idx=index, device=data['device'], directory=str(dest))
    drafts = project/'.cannbot/flaggems-experience'
    if args.action == 'step':
        if (root/'loop_result.json').exists():
            raise ValueError('Completed run; start a new run')
        args.case_index = index
        record.update(step(args, project, dest, state, run, contract, catalog(assets, repo/'knowledge')))
        if record['accepted']:
            state.pop('sim_review', None)
        save(state_file, state)
    elif args.action == 'scan':
        if not args.platform:
            raise ValueError('Specify --platform')
        points = catalog(assets, repo/'knowledge')
        query = repo/'.agents/skills/knowledge-query/scripts/knowledge_query.py'
        collect([sys.executable, query, 'search','--knowledge-root',repo,'--platform',args.platform,
                 '--technology','triton','--query',op+' Triton 性能优化 '+(points[args.point]['name'] if args.point else ''),
                 '-k','5','--text'],dest,os.environ,args.timeout)
        prior = []
        for path in drafts.glob('*.json'):
            item = json.loads(path.read_text())
            if item['op'] == op and item['device'] == data['device']:
                prior.append(str(path))
        record.update(points=points, slowest=rows[index], skills=list(SKILLS), state=state,
                      experience=prior, pending=[p for p in points if p >= state['cursor'] and p not in state['banned']],
                      ir=artifacts(root,'ir',report['sha256'],index),
                      sim=artifacts(root,'sim',report['sha256'],index))
    elif args.action == 'archive':
        from .optimize import score
        metrics = score(data, len(rows), report['policy'], report['target'])
        record.update(metrics=metrics, frozen=report['frozen'], source=str(run),
                      attempts=report['attempts'], per_case=rows)
        record.update(history=state['history'], conclusion=args.reason)
        drafts.mkdir(parents=True, exist_ok=True)
        save(drafts/(report['sha256']+'-'+dest.name+'.json'),record)
    else:
        record['artifacts'] = diagnostics(args,assets,run,contract,data,index,dest)
    save(dest/'evidence.json',record)
    return record
