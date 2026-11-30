"""Cheap guards for point reproduction; no full simulation grids are run."""
from copy import deepcopy
from concurrent.futures import Future
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import reproduction_points as points
from scripts.repro import legacy_points as legacy


def test_metrics_accept_matching_nan_and_arrays():
    actual = {"wait": np.array([1.0, np.nan]), "count": np.array(12)}
    expected = {"wait": np.array([1.0 + 1e-10, np.nan]), "count": np.array(12)}
    assert points.assert_metrics(actual, expected, 1e-8, "sample") == 2


@pytest.mark.parametrize("tol", [float('inf'), float('nan'), -1.])
def test_metrics_reject_invalid_tolerance(tol):
    with pytest.raises(ValueError):
        points.assert_metrics({'x': 1.}, {'x': 1.}, tol)


@pytest.mark.parametrize("actual,expected", [
    ({}, {}),
    ({"x": np.array(1.)}, {"y": np.array(1.)}),
    ({"x": np.array([1., 1.])}, {"x": np.array(1.)}),  # no broadcasting
    ({"x": np.array([np.nan, 1.])}, {"x": np.array([1., np.nan])}),
    ({"x": np.array([np.inf])}, {"x": np.array([np.inf])}),
    ({"x": np.array([-np.inf])}, {"x": np.array([-np.inf])}),
    ({"x": np.array(2.)}, {"x": np.array(1.)}),
])
def test_metrics_reject_invalid_or_different_results(actual, expected):
    with pytest.raises((AssertionError, ValueError)):
        points.assert_metrics(actual, expected, 1e-8, "bad-point")


def test_manifest_rejects_changed_and_missing_files(tmp_path):
    artifact = tmp_path / "freeze/data.npz"
    artifact.parent.mkdir()
    artifact.write_bytes(b"frozen bytes")
    manifest = {"files": {"freeze/data.npz": hashlib.sha256(artifact.read_bytes()).hexdigest()}}
    points.verify_manifest(tmp_path, manifest)
    artifact.write_bytes(b"changed bytes")
    with pytest.raises((AssertionError, ValueError)):
        points.verify_manifest(tmp_path, manifest)
    artifact.unlink()
    with pytest.raises((AssertionError, ValueError, OSError)):
        points.verify_manifest(tmp_path, manifest)


def test_manifest_cannot_reference_files_outside_checkout(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.npz"
    outside.write_bytes(b"not a frozen artifact")
    manifest = {"files": {"../outside.npz": hashlib.sha256(outside.read_bytes()).hexdigest()}}
    with pytest.raises((AssertionError, ValueError)):
        points.verify_manifest(root, manifest)


@pytest.fixture
def case_manifest():
    return {"cases": [
        {"id": "fig2-fcfs", "experiment": "fig2", "policy": "FCFS"},
        {"id": "fig2-qba", "experiment": "fig2", "policy": "QBA"},
        {"id": "fig9-qba", "experiment": "fig9", "policy": "QBA"},
    ]}


def test_case_filters_select_only_requested_work(case_manifest):
    assert len(points.select_cases(case_manifest)) == 3
    selected = points.select_cases(case_manifest, experiments=["fig2"], policies=["QBA"])
    assert [x["id"] for x in selected] == ["fig2-qba"]
    assert [x["id"] for x in points.select_cases(case_manifest, ids=["fig9-qba"])] == ["fig9-qba"]


@pytest.mark.parametrize("filters", [
    {"experiments": ["fig999"]}, {"policies": ["unknown"]}, {"ids": ["missing"]},
    {"experiments": []}, {"policies": []}, {"ids": []},
    {"experiments": ["fig9"], "policies": ["FCFS"]},
])
def test_case_filters_cannot_silently_skip_everything(case_manifest, filters):
    with pytest.raises(ValueError):
        points.select_cases(case_manifest, **filters)


@pytest.mark.parametrize("indices,seed", [
    ({"sim_lambdas": -1}, 42), ({"sim_lambdas": 2}, 42),
    ({"sim_lambdas": True}, 42), ({"sim_lambdas": 0.5}, 42),
    ({"lambdas": 0}, 42), ({}, 42),
    ({"sim_lambdas": 0}, 99), ({"sim_lambdas": 0}, True),
])
def test_legacy_rejects_bad_coordinate_before_simulation(monkeypatch, indices, seed):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid coordinates must not start a simulation")
    monkeypatch.setattr(legacy._common, "run", forbidden)
    frozen = {"sim_lambdas": np.array([26., 32.]), "sim_mean_FCFS_runs": np.zeros((2, 2))}
    with pytest.raises(ValueError):
        legacy.run_case(dict(experiment="fig2", policy="FCFS", seed=seed, indices=indices), {}, frozen)


def test_fig9_rejects_policies_without_frozen_reference():
    with pytest.raises(ValueError, match="No frozen policy"):
        legacy.run_case(dict(experiment="fig9", policy="AA", seed=42, indices={}), {}, {})


CASES = [(fig, policy) for fig, policies in legacy.POLICIES.items() for policy in policies]
CASES.append(("fig7", "RR"))


@pytest.mark.parametrize("experiment,policy", CASES)
def test_legacy_case_runs_one_policy_one_point(monkeypatch, experiment, policy):
    """Exercise real adapters with tiny workloads and a stubbed engine.

    Seed 43 and nonzero final-axis indices detect accidental use of the first
    frozen seed/point. Full numerical regression belongs to reproduction.py.
    """
    from llm_in_queuing.config import load_config
    from llm_in_queuing import simulator
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "scripts/experiment/configs" / legacy.CONFIGS[experiment])
    cfg["admission_number"] = 20
    original_cfg = deepcopy(cfg)
    calls = []
    original_generate = simulator.generate_heapq

    def fake_run(local):
        calls.append(deepcopy(local))
        # Let actual fig8/10 adapters populate workload diagnostics.
        heap = simulator.generate_heapq(local)
        n_short = sum(req.true_label == "short" for _, _, req in heap)
        return {
            "waiting_time平均": 1., "waiting_time p95": 2., "waiting_time p99": 3.,
            "waiting_time_true_short_mean": 1., "waiting_time_true_short_p99": 2.,
            "waiting_time_true_long_mean": 2., "waiting_time_true_long_p99": 3.,
            "actual_epsilon_SL": 0., "actual_epsilon_LS": 0.,
            "n_true_short": n_short, "n_true_long": len(heap) - n_short,
            "PSFAQ_promoted_total": 0., "OOM概率": 0., "平均吞吐量": 1., "平均batch使用率": .5,
        }

    monkeypatch.setattr(legacy._common, "run", fake_run)
    with np.load(root / "freeze" / f"{experiment}_data.npz", allow_pickle=False) as frozen:
        axes = legacy.case_axes(experiment, policy)
        indices = {axis: len(frozen[axis]) - 1 for axis in axes}
        case = dict(experiment=experiment, policy=policy, seed=43, indices=indices)
        actual, expected = legacy.run_case(case, cfg, frozen)
        assert actual and actual.keys() == expected.keys()
        for key in expected:
            point = tuple(indices[axis] for axis in axes)
            if experiment == "fig9" and key == "pi_s_runs":
                point = (indices["percentiles"],)
            np.testing.assert_array_equal(expected[key], frozen[key][(1,) + point])

    assert len(calls) == 1
    assert calls[0]["schedule_method"] == policy
    assert calls[0]["seed"] == 43
    assert calls[0]["admission_number"] == 20
    assert calls[0]["steady_state"]["enabled"] is False
    assert cfg == original_cfg
    assert simulator.generate_heapq is original_generate


def test_report_publication_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / 'report.json'
    path.write_text('{"status": "old"}', encoding='utf-8')
    original_replace = points.os.replace
    observed = []

    def replace(source, destination):
        # The old report remains intact until a complete new JSON is ready.
        assert json.loads(path.read_text())['status'] == 'old'
        assert json.loads(Path(source).read_text())['status'] == 'running'
        assert Path(source).parent == path.parent
        observed.append(True)
        original_replace(source, destination)

    monkeypatch.setattr(points.os, 'replace', replace)
    points.write_report(path, {'status': 'running'})
    assert observed == [True]
    assert json.loads(path.read_text())['status'] == 'running'
    assert not list(tmp_path.glob('*.tmp'))


def test_report_publish_error_does_not_leave_truncated_json(tmp_path, monkeypatch):
    path = tmp_path / 'report.json'
    path.write_text('{"status": "old"}', encoding='utf-8')

    def fail_replace(*args):
        raise OSError('injected publication failure')

    monkeypatch.setattr(points.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='injected'):
        points.write_report(path, {'status': 'running'})
    assert json.loads(path.read_text())['status'] == 'old'
    assert not list(tmp_path.glob('*.tmp'))


def test_failed_rerun_replaces_old_success_and_preserves_completed_cases(tmp_path, monkeypatch):
    freeze = tmp_path / 'freeze'
    freeze.mkdir()
    manifest = {
        'files': {'freeze/irrelevant.npz': 'unused by this stub'},
        'experiments': {'fig2': {}},
        'cases': [dict(id=name, experiment='fig2', policy='FCFS')
                  for name in ('good', 'bad', 'pending')],
    }
    (freeze / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    report_path = tmp_path / 'report.json'
    report_path.write_text('{"status": "passed", "passed": 78}', encoding='utf-8')
    observed = []
    pending = Future()

    class StubPool:
        def __init__(self, **kwargs):
            assert json.loads(report_path.read_text())['status'] == 'running'

        def submit(self, fn, root, case, experiment, tol):
            if case['id'] == 'pending':
                return pending
            future = Future()
            if case['id'] == 'bad':
                future.set_exception(AssertionError('injected mismatch'))
            else:
                future.set_result(dict(id='good', experiment='fig2', policy='FCFS',
                                       simulations=1, metrics=3, seconds=.01))
            return future

        def shutdown(self, **kwargs):
            # Failure is visible even while real active workers finish shutdown.
            observed.append(json.loads(report_path.read_text()))

    monkeypatch.setattr(points, 'ROOT', tmp_path)
    monkeypatch.setattr(points, 'verify_manifest', lambda *args: None)
    monkeypatch.setattr(points, 'ProcessPoolExecutor', StubPool)
    monkeypatch.setattr(points, 'as_completed', lambda futures: list(futures))
    with pytest.raises(AssertionError, match='injected mismatch'):
        points.main(['--report', str(report_path)])
    report = json.loads(report_path.read_text())
    assert report['status'] == 'failed'
    assert report['failed_case'] == 'bad'
    assert report['passed'] == report['simulations'] == 1
    assert report['compared_metrics'] == 3
    assert [x['id'] for x in report['cases']] == ['good']
    assert len(report['plan']) == 3
    assert report['started_at_utc'].endswith('+00:00')
    assert report['completed_at_utc'].endswith('+00:00')
    assert report['error']['type'] == 'AssertionError'
    assert pending.cancelled()
    assert observed[0]['status'] == 'failed'


def test_report_cannot_overwrite_frozen_manifest(tmp_path, monkeypatch):
    freeze = tmp_path / 'freeze'
    freeze.mkdir()
    protected = freeze / 'manifest.json'
    protected.write_text('{"untouched": true}', encoding='utf-8')
    monkeypatch.setattr(points, 'ROOT', tmp_path)
    with pytest.raises(SystemExit):
        points.main(['--report', str(protected)])
    assert protected.read_text() == '{"untouched": true}'


@pytest.mark.parametrize('arguments,expected_mode,forwarded', [
    ([], 'points', []),
    (['--mode', 'points', '--list'], 'points', ['--list']),
    (['--mode', 'legacy', '--k', '2'], 'legacy', ['--k', '2']),
    (['--k', '1'], 'legacy', ['--k', '1']),
    (['--k=2'], 'legacy', ['--k=2']),
])
def test_cli_preserves_explicit_legacy_and_defaults_to_points(monkeypatch, arguments, expected_mode, forwarded):
    import reproduction
    import sys
    calls = []
    monkeypatch.setattr(sys, 'argv', ['reproduction.py', *arguments])
    monkeypatch.setattr(reproduction, 'main', lambda: calls.append(('legacy', sys.argv[1:])))
    monkeypatch.setattr(points, 'main', lambda argv: calls.append(('points', argv)))
    reproduction.cli()
    assert calls == [(expected_mode, forwarded)]


def test_imported_main_keeps_legacy_test_contract(monkeypatch):
    import reproduction
    import sys
    calls = []
    for figure in range(2, 11):
        monkeypatch.setattr(reproduction, f'_check_fig{figure}',
                            lambda tol, k, n=figure: calls.append((n, tol, k)))
    monkeypatch.setattr(sys, 'argv', ['reproduction.py', '--k', '2', '--tol', '1e-7'])
    reproduction.main()
    assert calls == [(figure, 1e-7, 2) for figure in range(2, 11)]


@pytest.fixture
def full_case_manifest():
    pairs = [(exp, policy) for exp, policies in legacy.POLICIES.items() for policy in policies]
    pairs.append(('fig7', 'RR'))
    for exp in ['fig11', 'fig12', 'fig13', 'fig14', 'fig15_short', 'fig15_long',
                'realtrace_A', 'realtrace_B', 'realtrace_C', 'realtrace_D', 'realtrace_E']:
        pairs.extend((exp, policy) for policy in ('FCFS', 'PSF', 'AA', 'QBA'))
    return {'cases': [dict(id=f'{exp}-{policy}', experiment=exp, policy=policy)
                      for exp, policy in pairs]}


def test_profiles_partition_all_cases_without_shortening_long_work(full_case_manifest):
    all_cases = points.select_cases(full_case_manifest)
    quick = points.select_cases(full_case_manifest, profile='quick')
    long = points.select_cases(full_case_manifest, profile='long')
    assert all_cases == points.select_cases(full_case_manifest, profile='all')
    assert len(all_cases) == 78
    assert len(quick) == 62
    assert len(long) == 16
    assert {c['experiment'] for c in long} == {'fig14', 'fig15_long', 'realtrace_D', 'realtrace_E'}
    quick_ids, long_ids = ({c['id'] for c in group} for group in (quick, long))
    assert not (quick_ids & long_ids)
    assert quick_ids | long_ids == {c['id'] for c in all_cases}
    # Profiles only select cases; they do not mutate coordinates, seed or length.
    assert all(c in full_case_manifest['cases'] for c in quick + long)


@pytest.mark.parametrize('profile,expected', [('quick', 'fig11-QBA'), ('long', 'fig14-QBA')])
def test_profiles_intersect_explicit_filters(full_case_manifest, profile, expected):
    selected = points.select_cases(full_case_manifest, experiments=['fig11', 'fig14'],
                                   policies=['QBA'], ids=['fig11-QBA', 'fig14-QBA'], profile=profile)
    assert [c['id'] for c in selected] == [expected]


@pytest.mark.parametrize('profile,experiment', [('quick', 'fig14'), ('long', 'fig11')])
def test_profile_empty_intersection_is_an_error(full_case_manifest, profile, experiment):
    with pytest.raises(ValueError, match='no cases'):
        points.select_cases(full_case_manifest, experiments=[experiment], profile=profile)


def test_unknown_profile_is_rejected(full_case_manifest):
    with pytest.raises(ValueError, match='Unknown computation profile'):
        points.select_cases(full_case_manifest, profile='typo')


def test_list_and_report_show_profile_scope(tmp_path, monkeypatch, capsys, full_case_manifest):
    freeze = tmp_path / 'freeze'
    freeze.mkdir()
    (freeze / 'manifest.json').write_text(json.dumps(full_case_manifest), encoding='utf-8')
    monkeypatch.setattr(points, 'ROOT', tmp_path)
    report_path = tmp_path / 'profile-report.json'
    points.main(['--profile', 'long', '--policies', 'QBA', '--list', '--report', str(report_path)])
    listed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(listed) == 4
    assert all(c['policy'] == 'QBA' for c in listed)
    report = json.loads(report_path.read_text())
    assert report['status'] == 'listed'
    assert report['profile'] == 'long'
    assert report['manifest_case_count'] == 78
    assert report['profile_case_count'] == 16
    assert report['selected_case_count'] == 4
    assert report['plan'] == listed
    assert report['simulations'] == 0


@pytest.mark.parametrize('arguments,profile,count', [
    ([], 'quick', 62),
    (['--profile', 'all'], 'all', 78),
    (['--profile', 'long'], 'long', 16),
])
def test_cli_defaults_to_quick_and_long_work_is_explicit(
        tmp_path, monkeypatch, capsys, full_case_manifest, arguments, profile, count):
    """No-argument CLI must not accidentally submit the expensive long cases."""
    manifest = deepcopy(full_case_manifest)
    manifest['files'] = {'freeze/example.npz': 'unused by stub'}
    manifest['experiments'] = {c['experiment']: {} for c in manifest['cases']}
    freeze = tmp_path / 'freeze'
    freeze.mkdir()
    (freeze / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    submitted = []

    class StubPool:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, root, case, experiment, tol):
            submitted.append(case)
            future = Future()
            future.set_result(dict(id=case['id'], experiment=case['experiment'],
                                   policy=case['policy'], simulations=1, metrics=1, seconds=.01))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(points, 'ROOT', tmp_path)
    monkeypatch.setattr(points, 'verify_manifest', lambda *args: None)
    monkeypatch.setattr(points, 'ProcessPoolExecutor', StubPool)
    monkeypatch.setattr(points, 'as_completed', lambda futures: list(futures))
    points.main(arguments)
    assert len(submitted) == count
    assert submitted == points.select_cases(manifest, profile=profile)
    output = capsys.readouterr().out
    assert f'PLAN: profile={profile} selected={count}' in output
    assert f'POINT REPRODUCTION PASSED: {count} cases / {count} simulations' in output
