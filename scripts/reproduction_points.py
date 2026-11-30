"""Manifest-selected, one-policy/one-coordinate regression against full freeze data."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
LONG_EXPERIMENTS = frozenset(('fig14', 'fig15_long', 'realtrace_D', 'realtrace_E'))

def _in_profile(case, profile):
    is_long = case['experiment'] in LONG_EXPERIMENTS
    return profile == 'all' or (profile == 'long' and is_long) or (profile == 'quick' and not is_long)

def assert_metrics(actual, expected, tol, label=''):
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('Tolerance must be finite and nonnegative')
    if not actual or set(actual) != set(expected):
        raise AssertionError(f'{label}: empty or different metric keys')
    for key in actual:
        a, b = np.asarray(actual[key], dtype=float), np.asarray(expected[key], dtype=float)
        if a.shape != b.shape:
            raise AssertionError(f'{label}/{key}: shape {a.shape} != {b.shape}')
        if np.isinf(a).any() or np.isinf(b).any():
            raise AssertionError(f'{label}/{key}: unexpected infinity')
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f'{label}/{key}: NaN mask differs')
        np.testing.assert_allclose(a, b, rtol=tol, atol=tol, equal_nan=True,
                                   err_msg=f'{label}/{key}')
    return len(actual)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify_manifest(root, manifest):
    root = Path(root).resolve()
    if not manifest.get('files'):
        raise ValueError('Empty freeze file manifest')
    referenced = [e[k] for e in manifest.get('experiments', {}).values() for k in ('data', 'meta')]
    referenced += [c['input_path'] for c in manifest.get('cases', []) if 'input_path' in c]
    if any(p not in manifest['files'] for p in referenced):
        raise ValueError('A referenced baseline or input is not protected by the checksum manifest')
    for name, expected in manifest['files'].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f'Path outside repository: {name}')
        if not p.is_file() or digest(p) != expected:
            raise AssertionError(f'Frozen artifact checksum mismatch: {name}')

def select_cases(manifest, experiments=None, policies=None, ids=None, profile='all'):
    if profile not in ('all', 'quick', 'long'):
        raise ValueError(f'Unknown computation profile: {profile}')
    cases = manifest['cases']
    for field, values in [('experiment', experiments), ('policy', policies), ('id', ids)]:
        if values is not None:
            unknown = set(values) - {c[field] for c in cases}
            if unknown:
                raise ValueError(f'Unknown {field}: {sorted(unknown)}')
            cases = [c for c in cases if c[field] in values]
    cases = [c for c in cases if _in_profile(c, profile)]
    if not cases:
        raise ValueError('Selection contains no cases')
    return cases

def execute_case(root, case, experiment, tol):
    from llm_in_queuing.config import load_config
    from llm_in_queuing import simulator
    from scripts.experiment import _common
    from scripts.repro import legacy_points, synthetic_points, realtrace_points
    root = Path(root)
    meta = json.loads((root / experiment['meta']).read_text(encoding='utf-8'))
    cfg = load_config(root / experiment['config'])
    cfg.update({k: v for k, v in meta.get('cfg_sim_snapshot', {}).items() if v is not None})
    cfg.update(meta.get('run_signature', {}).get('config', {}))
    case = dict(case)
    if 'input_path' in case:
        case['input_path'] = str(root / case['input_path'])
    module = realtrace_points if case['experiment'].startswith('realtrace_') else (
        legacy_points if case['experiment'] in legacy_points.CONFIGS else synthetic_points)
    with np.load(root / experiment['data'], allow_pickle=False) as z:
        frozen = {k: z[k] for k in z.files}
    count = 0
    original, original_common = simulator.run, _common.run
    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        if count > 1:
            raise AssertionError(f'{case["id"]}: more than one simulation requested')
        return original(*args, **kwargs)
    started = time.monotonic()
    simulator.run = _common.run = counted
    try:
        actual, expected = module.run_case(case, cfg, frozen)
        if count != 1:
            raise AssertionError(f'{case["id"]}: expected one simulation, got {count}')
        metrics = assert_metrics(actual, expected, tol, case['id'])
    finally:
        simulator.run, _common.run = original, original_common
    return dict(id=case['id'], experiment=case['experiment'], policy=case['policy'],
                metrics=metrics, simulations=count, seconds=round(time.monotonic()-started, 3))

def write_report(path, report):
    """Publish a complete JSON document atomically, retaining no partial file."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def _utc_now():
    return datetime.now(timezone.utc).isoformat()

def _record_failure(report, path, error, case_id=None):
    report.update(status='failed', completed_at_utc=_utc_now(),
                  error={'type': type(error).__name__, 'message': str(error)})
    if case_id is not None:
        report['failed_case'] = case_id
    write_report(path, report)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=('all', 'quick', 'long'), default='quick',
                   help='quick (default): omit full long streams; all: every fixed point; long: only full long streams')
    p.add_argument('--experiments', '--figs', help='Comma-separated manifest experiment names')
    p.add_argument('--policies', help='Comma-separated FCFS,PSF,AA,QBA (RR for legacy reference)')
    p.add_argument('--cases', help='Comma-separated fixed case IDs')
    p.add_argument('--jobs', type=int, default=1, help='Independent worker processes; no threads')
    p.add_argument('--tol', type=float, default=1e-8)
    p.add_argument('--list', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--report', type=Path)
    a = p.parse_args(argv)
    if a.jobs < 1 or not np.isfinite(a.tol) or a.tol < 0:
        p.error('--jobs must be positive and --tol finite/nonnegative')
    if a.report is not None:
        a.report = a.report.resolve()
        if a.report.is_relative_to((ROOT / 'freeze').resolve()):
            p.error('--report cannot overwrite files inside freeze/')
    report = dict(mode='points', profile=a.profile, status='running', started_at_utc=_utc_now(),
                  passed=0, simulations=0, compared_metrics=0,
                  tolerance=a.tol, plan=[], cases=[])
    # Replace an earlier successful report before attempting this run's checks.
    write_report(a.report, report)
    try:
        manifest = json.loads((ROOT / 'freeze/manifest.json').read_text(encoding='utf-8'))
        report['manifest_sha256'] = digest(ROOT / 'freeze/manifest.json')
        report['manifest_case_count'] = len(manifest['cases'])
        report['profile_case_count'] = sum(_in_profile(c, a.profile) for c in manifest['cases'])
        split = lambda x: [v.strip() for v in x.split(',') if v.strip()] if x is not None else None
        cases = select_cases(manifest, split(a.experiments), split(a.policies), split(a.cases),
                             profile=a.profile)
        report['plan'] = cases
        report['selected_case_count'] = len(cases)
        write_report(a.report, report)
        if a.list:
            for c in cases:
                print(json.dumps(c, ensure_ascii=False))
            report.update(status='listed', completed_at_utc=_utc_now())
            write_report(a.report, report)
            return
        verify_manifest(ROOT, manifest)
        print(f'ARTIFACTS OK: {len(manifest["files"])} immutable files', flush=True)
        print(f'PLAN: profile={a.profile} selected={len(cases)} '
              f'profile_total={report["profile_case_count"]} manifest_total={report["manifest_case_count"]}', flush=True)
        if a.verify_only:
            report.update(status='verified', completed_at_utc=_utc_now())
            write_report(a.report, report)
            return
        records = []
        pool = ProcessPoolExecutor(max_workers=min(a.jobs, len(cases)))
        futures = {}
        failed_case = None
        try:
            for c in cases:
                failed_case = c['id']
                futures[pool.submit(execute_case, ROOT, c,
                                    manifest['experiments'][c['experiment']], a.tol)] = c
            failed_case = None
            for future in as_completed(futures):
                failed_case = futures[future]['id']
                result = future.result()
                records.append(result)
                report.update(passed=len(records),
                              simulations=sum(x['simulations'] for x in records),
                              compared_metrics=sum(x['metrics'] for x in records),
                              cases=sorted(records, key=lambda x: x['id']))
                write_report(a.report, report)
                print('PASS ' + json.dumps(result), flush=True)
                failed_case = None
        except BaseException as exc:
            # Report the failure before shutdown waits for already running jobs.
            cancelled = sum(future.cancel() for future in futures)
            report.update(cancelled_pending_cases=cancelled,
                          shutdown_note='Pending work is cancelled; already running cases are allowed to finish.')
            try:
                _record_failure(report, a.report, exc, failed_case)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
        report.update(status='passed', completed_at_utc=_utc_now())
        write_report(a.report, report)
        print(f'POINT REPRODUCTION PASSED: {len(records)} cases / {report["simulations"]} simulations', flush=True)
    except BaseException as exc:
        if report['status'] != 'failed':
            _record_failure(report, a.report, exc)
        raise

if __name__ == '__main__':
    main()
